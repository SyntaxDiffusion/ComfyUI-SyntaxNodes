"""Beat-timeline logic tests (no GPU, no librosa needed for the core math).
Run: & "G:\comfyui build\venv\Scripts\python.exe" tests\test_beat_timeline.py
"""
import os
import sys

_PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PACK)
sys.path.insert(0, r"G:\comfyui build\ComfyUI")

from minimax_h3_beat_timeline import parse_script, parse_script_full, build_shots


def test_parse_script():
    script = """
# a comment
the oni turns toward camera @bars 2
wide shot of the alley @refs 1,2

# another comment
final card @refs 3 @bars 1
"""
    shots = parse_script(script)
    assert len(shots) == 3
    assert shots[0] == {"prompt": "the oni turns toward camera", "bars": 2, "refs": ""}
    assert shots[1] == {"prompt": "wide shot of the alley", "bars": None, "refs": "1,2"}
    assert shots[2] == {"prompt": "final card", "bars": 1, "refs": "3"}


def test_build_shots():
    # 2s bars at 120bpm/4: downbeats every 2s over 10s
    downbeats = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    prompts = [{"prompt": "a", "bars": None, "refs": ""},
               {"prompt": "b", "bars": 2, "refs": "1"},
               {"prompt": "c", "bars": None, "refs": ""}]
    shots = build_shots(downbeats, 10.0, prompts, bars_per_shot=1, fps=24,
                        style_prefix="STYLE", style_suffix="TAIL")
    assert len(shots) == 3
    # windows: [0,2], [2,6], [6,8->extends? no: j=4 not last] -> [6,8]
    assert (shots[0]["start"], shots[0]["end"]) == (0.0, 2.0)
    assert (shots[1]["start"], shots[1]["end"]) == (2.0, 6.0)
    assert (shots[2]["start"], shots[2]["end"]) == (6.0, 8.0)
    assert shots[0]["prompt"] == "STYLE a TAIL"
    # 2s @ 24fps = 48 exact -> gen snaps up on the 17k+5 grid to 56
    assert shots[0]["exact_frames"] == 48 and shots[0]["gen_frames"] == 56
    assert shots[1]["exact_frames"] == 96 and shots[1]["gen_frames"] == 107
    assert shots[1]["refs"] == "1"


def test_build_shots_grid_end():
    # prompts exceeding the grid get dropped; final shot reaching the last
    # downbeat extends to the true duration
    downbeats = [0.0, 2.0, 4.0]
    prompts = [{"prompt": "a", "bars": None, "refs": ""},
               {"prompt": "b", "bars": None, "refs": ""},
               {"prompt": "c", "bars": None, "refs": ""}]
    shots = build_shots(downbeats, 4.5, prompts, bars_per_shot=1, fps=24)
    assert len(shots) == 2
    assert shots[1]["end"] == 4.5  # extended past the last downbeat to track end


def test_parse_directives():
    script = """
@style: Continuing directly from <Video 1>: hand-inked watercolor, muted teal palette
@constraints: exactly one dancer, no other people, no on-screen text
# a comment
she spins under the streetlight @bars 2
"""
    shots, style, constraints = parse_script_full(script)
    assert style == "Continuing directly from <Video 1>: hand-inked watercolor, muted teal palette"
    assert constraints == "exactly one dancer, no other people, no on-screen text"
    assert len(shots) == 1 and shots[0]["bars"] == 2
    # no directives -> None, widgets stay in charge
    _, style, constraints = parse_script_full("just a shot line")
    assert style is None and constraints is None


if __name__ == "__main__":
    test_parse_script()
    test_parse_directives()
    test_build_shots()
    test_build_shots_grid_end()
    print("test_beat_timeline: ALL PASS")
