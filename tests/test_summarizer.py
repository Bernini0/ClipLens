from pathlib import Path

import cv2
import numpy as np
import pytest

from cliplens.config import SummarizeOptions
from cliplens.llm import LlmError
from cliplens.models import DetectedFace, Frame
from cliplens.prompts import (
    captions_prompt,
    parse_captions,
    parse_tags,
    parse_title_and_summary,
    people_guidance,
)
from cliplens.summarizer import VideoSummarizer, build_timeline, smooth_identities


class FakeLlm:
    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def chat(self, prompt, *, images=(), **_):
        self.calls.append((prompt, len(images)))
        return self.answers.pop(0)


@pytest.fixture
def folder(tmp_path):
    for i in range(5):
        cv2.imwrite(str(tmp_path / f"{i}.png"), np.full((40, 40, 3), i * 20, np.uint8))
    return tmp_path


def frame(t, caption="Someone walks.", *names):
    return Frame(int(t), t, Path(), Path(), caption=caption, faces=[DetectedFace(n) for n in names])


def test_single_pass_uses_one_vision_call(folder):
    llm = FakeLlm("TITLE: Quiet Room.\nSUMMARY: A person waits.\nThey leave.", "person, leaving, zorbing")
    out = VideoSummarizer(llm, None, SummarizeOptions()).summarize(folder)
    assert (out.title, out.summary) == ("Quiet Room", "A person waits. They leave.")
    assert out.tags == ["person", "leaving", "zorbing"]
    assert [n for _, n in llm.calls] == [5, 0]


def test_two_stage_batches_frames_then_summarizes_text(folder):
    llm = FakeLlm(
        "Frame 1: A.\nFrame 2: B.\nFrame 3: C.\nFrame 4: D.", "Frame 1: E.", "TITLE: T\nSUMMARY: S."
    )
    options = SummarizeOptions(single_pass=False, generate_tags=False)
    stages = []
    out = VideoSummarizer(llm, None, options, stages.append).summarize(folder)
    assert stages == ["frames", "captions", "summary"]
    assert [n for _, n in llm.calls] == [4, 1, 0]
    assert [f.caption for f in out.frames] == ["A.", "B.", "C.", "D.", "E."]
    assert "Time 4.00s (static): E." in llm.calls[-1][0]


def test_empty_answer_is_an_error(folder):
    with pytest.raises(LlmError, match="no summary"):
        VideoSummarizer(FakeLlm(""), None, SummarizeOptions()).summarize(folder)


def test_smoothing_fills_short_gaps_only():
    frames = [frame(0, "x", "Ann"), frame(1), frame(2, "No people visible."), frame(9)]
    smooth_identities(frames, 2)
    assert [[f.name for f in fr.faces] for fr in frames] == [["Ann"], ["Ann"], [], []]


def test_smoothing_skips_ambiguous_gaps():
    frames = [frame(0, "x", "Ann"), frame(1), frame(2, "x", "Bob")]
    smooth_identities(frames, 2)
    assert frames[1].faces == []


def test_timeline_collapses_many_unknown_labels():
    few = build_timeline([frame(0, "x", "Unknown_1", "Unknown_2")])
    many = build_timeline([frame(0, "x", *[f"Unknown_{i}" for i in range(1, 7)])])
    assert "[Unknown_1, Unknown_2]" in few
    assert "[an unidentified person]" in many


def test_guidance_dedupes_and_ignores_strangers_alone():
    ann = DetectedFace("Ann", 0.5, position_tag="left-midground")
    assert people_guidance([ann, DetectedFace("Ann", 0.2), DetectedFace("Unknown_1")], "qualitative") == (
        "Ann (left-midground), plus 1 unidentified"
    )
    assert people_guidance([DetectedFace("Unknown_1")], "qualitative") == ""
    assert "Frame 2: Ann" in captions_prompt(2, ["", "Ann"])


def test_parsers_tolerate_sloppy_output():
    assert parse_title_and_summary("**TITLE:** A B\n**SUMMARY:** C.") == ("A B", "C.")
    assert parse_title_and_summary("Just text. More.") == ("Just text", "Just text. More.")
    assert parse_captions("- **Frame 1:** a\nwrapped\nFrame 9: z\nFrame 3) c", 3) == ["a wrapped", "", "c"]
    assert parse_tags('Tags: "Dog", 1. cat; dog\n- night.', 8) == ["dog", "cat", "night"]
