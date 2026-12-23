import pytest

from cliplens.llm import LlmError, clean_output, context_size


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("<think>hmm</think>\nTITLE: A", "TITLE: A"),
        ("reasoning</think>answer", "answer"),
        ("<think>ran out of tokens", ""),
        ("Assistant: hi<|im_end|>junk", "hi"),
        ("plain", "plain"),
    ],
)
def test_clean_output(raw, expected):
    assert clean_output(raw) == expected


def test_context_grows_with_images_and_has_a_ceiling():
    assert context_size("hi", 0, 100) == 8192
    assert context_size("hi", 32, 256) == 16384
    with pytest.raises(LlmError):
        context_size("hi", 500, 256)
