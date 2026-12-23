import pytest

from cliplens.config import ModelOptions
from cliplens.llm import LlmError, OllamaClient, clean_output, context_size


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


@pytest.mark.parametrize("tokens, ok", [(500 + 8 * 340, True), (500, False)])
def test_dropped_images_are_an_error(tokens, ok, tmp_path, monkeypatch):
    image = tmp_path / "a.jpg"
    image.write_bytes(b"x")
    client = OllamaClient(ModelOptions())
    reply = {"message": {"content": "A scene"}, "prompt_eval_count": tokens}
    monkeypatch.setattr(client, "_post", lambda path, body: reply)
    if ok:
        assert client.chat("p" * 2200, images=[image] * 8) == "A scene"
    else:
        with pytest.raises(LlmError, match="ignored the images"):
            client.chat("p" * 2200, images=[image] * 8)
