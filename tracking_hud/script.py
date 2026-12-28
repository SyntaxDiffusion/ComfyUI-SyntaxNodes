"""Text and lyrics -> timed shots for the Tracking HUD.

A shot is {"kind", "text", "start", "end", "char_times"} in video seconds. kind is "typing",
"cursor" (blinking cursor, no line) or "blank" (no screen overlay). char_times holds the time each
character of a lyric line appears; it is None for plain text, which types on the original
ff-tracking schedule instead.
"""
import difflib
import math
import re

MAX_CURSOR_SHOT = 2.0
FALLBACK_WORD_S = 0.4


def _shot(kind, start, end, text="", char_times=None):
    return {"kind": kind, "text": text, "start": start, "end": end, "char_times": char_times}


def _paced(make, shot_seconds, duration):
    shots = []
    k = 0
    while k * shot_seconds < duration - 1e-9:
        shots.append(make(k, k * shot_seconds, min((k + 1) * shot_seconds, duration)))
        k += 1
    return shots


def text_shots(lines, shot_seconds, duration):
    """One shot per non-empty line, looping until the video ends."""
    lines = [l.strip() for l in lines if l.strip()]
    return _paced(lambda k, s, e: _shot("typing", s, e, lines[k % len(lines)]), shot_seconds, duration)


def blank_shots(shot_seconds, duration):
    return _paced(lambda k, s, e: _shot("blank", s, e), shot_seconds, duration)


def _norm(token):
    return re.sub(r"\W", "", token.lower())


def _spread(a, b, n):
    step = (b - a) / n
    return [(a + k * step, a + (k + 1) * step) for k in range(n)]


def align_lyrics(lines, words):
    """Time the user's lyric lines with whisper's word timestamps.

    Words are matched on normalized tokens; unmatched lyric words are spread between their matched
    neighbours, so misheard or missed words still land in order."""
    lines = [l.strip() for l in lines if l.strip()]
    tokens = [re.findall(r"\S+", l) for l in lines]
    flat = [_norm(t) for ts in tokens for t in ts]
    heard = [_norm(w["text"]) for w in words]
    times = [None] * len(flat)
    for a, b, size in difflib.SequenceMatcher(None, flat, heard, autojunk=False).get_matching_blocks():
        for k in range(size):
            times[a + k] = (words[b + k]["start"], words[b + k]["end"])

    if words:
        durs = sorted(w["end"] - w["start"] for w in words)
        word_s = max(durs[len(durs) // 2], 0.05)
    else:
        word_s = FALLBACK_WORD_S
    i = 0
    while i < len(times):
        if times[i] is not None:
            i += 1
            continue
        j = i
        while j < len(times) and times[j] is None:
            j += 1
        n = j - i
        left = times[i - 1][1] if i > 0 else None
        right = times[j][0] if j < len(times) else None
        if left is None and right is None:
            left, right = (words[0]["start"], words[-1]["end"]) if words else (0.0, n * word_s)
        elif left is None:
            left = right - n * word_s
        elif right is None:
            right = left + n * word_s
        times[i:j] = _spread(left, right, n)
        i = j

    out, k = [], 0
    for line, ts in zip(lines, tokens):
        out.append({"text": line, "times": times[k:k + len(ts)]})
        k += len(ts)
    return out


def segments_to_lines(segments):
    """Whisper segments -> timed lines, each segment's words as one line."""
    lines = []
    for seg in segments:
        ws = [w for w in seg["words"] if w["text"].strip()]
        if ws:
            lines.append({"text": " ".join(w["text"].strip() for w in ws),
                          "times": [(w["start"], w["end"]) for w in ws]})
    return lines


def _char_times(text, times):
    spans = [m.span() for m in re.finditer(r"\S+", text)]
    out = []
    for i in range(len(text)):
        k = next((k for k, (a, b) in enumerate(spans) if i < b), None)
        if k is None:
            out.append(times[-1][1])
        elif i < spans[k][0]:
            out.append(times[k][0])
        else:
            a, b = spans[k]
            s, e = times[k]
            out.append(s + (e - s) * (i - a) / (b - a))
    return out


def _cursor_shots(a, b):
    n = max(1, math.ceil((b - a) / MAX_CURSOR_SHOT - 1e-9))
    return [_shot("cursor", s, e) for s, e in _spread(a, b, n)]


def lyric_shots(lines, shot_seconds, duration):
    """Timed lines -> shots covering [0, duration). A line holds `shot_seconds` past its last word;
    longer silences become cursor shots."""
    lines = [l for l in lines if l["times"] and l["times"][-1][1] > 0 and l["times"][0][0] < duration]
    shots = []
    cur = 0.0
    for i, line in enumerate(lines):
        start = max(line["times"][0][0], 0.0)
        if start - cur > shot_seconds:
            shots += _cursor_shots(cur, start)
            cur = start
        hold = line["times"][-1][1] + shot_seconds
        nxt = lines[i + 1]["times"][0][0] if i + 1 < len(lines) else duration
        end = min(nxt, hold, duration)
        if i + 1 == len(lines) and duration - end <= shot_seconds:
            end = duration
        shots.append(_shot("typing", cur, end, line["text"], _char_times(line["text"], line["times"])))
        cur = end
    if duration - cur > 1e-9:
        shots += _cursor_shots(cur, duration)
    return shots


def transcript_text(shots):
    return "\n".join(f"[{s['start']:.2f}-{s['end']:.2f}] {s['text'] if s['kind'] == 'typing' else '(' + s['kind'] + ')'}"
                     for s in shots)


def transcribe(waveform, sample_rate, model_name, download_root, device, initial_prompt):
    """AUDIO waveform [B, C, S] -> whisper segments with word timestamps (audio seconds)."""
    import torchaudio
    from faster_whisper import WhisperModel

    mono = waveform[0].float().mean(0)
    audio = torchaudio.functional.resample(mono, sample_rate, 16000).cpu().numpy()
    model = WhisperModel(model_name, device=device, compute_type="float16" if device == "cuda" else "int8",
                         download_root=download_root)
    segments, _ = model.transcribe(audio, word_timestamps=True, initial_prompt=initial_prompt or None)
    out = [{"words": [{"text": w.word, "start": w.start, "end": w.end} for w in seg.words or []]}
           for seg in segments]
    del model
    return out
