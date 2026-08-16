"""Unit tests for build_shots_target (exact-count beat-aligned shots).
Run: & "G:\comfyui build\venv\Scripts\python.exe" tests\test_shotlist_target.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, r"G:\comfyui build\ComfyUI")

from minimax_h3_beat_timeline import build_shots_target


def _timeline(n_bars=12, bar_s=2.0, beats_per_bar=4):
    duration = n_bars * bar_s
    downbeats = [i * bar_s for i in range(n_bars + 1)]
    beats = [i * (bar_s / beats_per_bar) for i in range(n_bars * beats_per_bar + 1)]
    return {"duration": duration, "downbeats": downbeats, "beats": beats}


def _prompts(n):
    return [{"prompt": f"p{i}", "bars": None, "refs": ""} for i in range(n)]


def test_exact_count_and_coverage():
    tl = _timeline(12, 2.0)  # 24s, 12 bars
    shots = build_shots_target(tl, _prompts(7), 7, 24)
    assert len(shots) == 7                                  # EXACTLY target
    assert shots[0]["start"] == 0.0
    assert abs(shots[-1]["end"] - 24.0) < 1e-6             # covers to duration
    for k in range(1, 7):                                   # contiguous, monotonic
        assert shots[k]["start"] >= shots[k - 1]["start"]
        assert abs(shots[k]["start"] - shots[k - 1]["end"]) < 1e-6
    for s in shots[:-1]:                                    # interior boundaries snap to bars
        assert any(abs(s["end"] - d) < 1e-6 for d in tl["downbeats"])
    for s in shots:                                         # valid H3 frame counts
        assert s["gen_frames"] >= 5 and s["exact_frames"] >= 1


def test_more_shots_than_bars_uses_beats():
    tl = _timeline(6, 2.0)  # 12s, 6 bars, 24 beats
    shots = build_shots_target(tl, _prompts(10), 10, 24)
    assert len(shots) == 10                                 # still exactly target
    assert abs(shots[-1]["end"] - 12.0) < 1e-6


def test_prompts_cycle_when_fewer():
    tl = _timeline(12, 2.0)
    shots = build_shots_target(tl, _prompts(3), 6, 24)      # 3 prompts, 6 shots
    assert len(shots) == 6
    assert shots[0]["prompt"] == "p0" and shots[3]["prompt"] == "p0"   # cycled


def test_degenerate_guards():
    tl = _timeline(2, 2.0)  # 4s, tiny
    shots = build_shots_target(tl, _prompts(1), 1, 24)
    assert len(shots) == 1 and shots[0]["start"] == 0.0
    assert build_shots_target(tl, _prompts(3), 0, 24) == []           # target 0 -> empty
    assert build_shots_target(tl, [], 5, 24) == []                    # no prompts -> empty


if __name__ == "__main__":
    test_exact_count_and_coverage()
    test_more_shots_than_bars_uses_beats()
    test_prompts_cycle_when_fewer()
    test_degenerate_guards()
    print("test_shotlist_target: ALL PASS")
