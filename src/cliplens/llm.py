"""Ollama client and model-output cleanup."""

from __future__ import annotations

import base64
import logging
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np

from .config import ModelOptions

log = logging.getLogger(__name__)

STOP_SEQUENCES = ["User:", "USER:", "<|user|>", "<|im_end|>", "<|eot_id|>"]

# Upper estimate for Qwen at the default 672 px: one token per 32x32 block, 441 for a square.
TOKENS_PER_IMAGE = 450
# Fewer prompt tokens than this per image means the images never reached the model.
MIN_TOKENS_PER_IMAGE = 32
MIN_CONTEXT = 8192
MAX_CONTEXT = 32768


class LlmError(RuntimeError):
    pass


class ChatModel(Protocol):
    def chat(
        self,
        prompt: str,
        *,
        images: Sequence[Path] = (),
        max_tokens: int = 256,
        temperature: float = 0.1,
        json_output: bool = False,
    ) -> str: ...


class Embedder(Protocol):
    @property
    def embedding_model(self) -> str: ...

    def embed(self, texts: Sequence[str], *, kind: str = "document") -> np.ndarray: ...


class OllamaClient:
    """Every call is stateless, so no context leaks between frames, summaries and queries."""

    def __init__(self, options: ModelOptions):
        self._options = options
        self._http = httpx.Client(base_url=options.ollama_url, timeout=options.timeout_seconds)
        self._context = MIN_CONTEXT

    @property
    def embedding_model(self) -> str:
        return self._options.embedding_model

    def problems(self) -> list[str]:
        """What would stop requests from working, in words for the user."""
        try:
            response = self._http.get("/api/tags", timeout=5)
            response.raise_for_status()
        except httpx.HTTPError:
            return [f"Cannot reach Ollama at {self._options.ollama_url}. Start it with `ollama serve`."]
        installed = {m["name"] for m in response.json()["models"]}
        o = self._options
        needed = dict.fromkeys([o.vision_model, o.text_model, o.embedding_model])
        return [
            f"Model missing. Run `ollama pull {name}`."
            for name in needed
            if name not in installed and f"{name}:latest" not in installed
        ]

    def chat(
        self,
        prompt: str,
        *,
        images: Sequence[Path] = (),
        max_tokens: int = 256,
        temperature: float = 0.1,
        json_output: bool = False,
    ) -> str:
        # Ollama reloads the model whenever num_ctx changes, so only ever grow it.
        self._context = max(self._context, context_size(prompt, len(images), max_tokens))
        message: dict = {"role": "user", "content": prompt}
        if images:
            message["images"] = [base64.b64encode(Path(p).read_bytes()).decode() for p in images]
        body: dict = {
            "model": self._options.vision_model if images else self._options.text_model,
            "messages": [message],
            "stream": False,
            "think": self._options.enable_thinking,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": self._context,
                "stop": STOP_SEQUENCES,
            },
        }
        if json_output:
            body["format"] = "json"
        started = time.perf_counter()
        reply = self._post("/api/chat", body)
        log.info(
            "%s answered in %.1fs (%d images, %s prompt tokens, %s answer tokens)",
            body["model"], time.perf_counter() - started, len(images),
            reply.get("prompt_eval_count", "?"), reply.get("eval_count", "?"),
        )  # fmt: skip
        log.debug("Prompt:\n%s", prompt)
        log.debug("Answer:\n%s", reply["message"]["content"])
        if images:
            _check_images_were_read(reply, prompt, len(images), body["model"])
        return clean_output(reply["message"]["content"])

    def embed(self, texts: Sequence[str], *, kind: str = "document") -> np.ndarray:
        """Embed texts; ``kind`` is "document", "query", or "label" for bare words."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._options.embedding_model
        # Nomic models expect task prefixes for retrieval. On one-word labels the shared prefix
        # dominates and makes everything look alike.
        prefix = f"search_{kind}: " if "nomic" in model and kind != "label" else ""
        body = {"model": model, "input": [prefix + t for t in texts]}
        return np.asarray(self._post("/api/embed", body)["embeddings"], dtype=np.float32)

    def _post(self, path: str, body: dict) -> dict:
        try:
            response = self._http.post(path, json=body)
        except httpx.ConnectError as e:
            raise LlmError(
                f"Cannot reach Ollama at {self._options.ollama_url}. Start it with `ollama serve`."
            ) from e
        except httpx.TimeoutException as e:
            raise LlmError(f"Ollama timed out after {self._options.timeout_seconds:.0f}s.") from e
        if response.status_code == 404:
            raise LlmError(f"Model missing. Run `ollama pull {body['model']}`.")
        if response.is_error:
            raise LlmError(f"Ollama returned {response.status_code}: {response.text[:300]}")
        return response.json()


def _check_images_were_read(reply: dict, prompt: str, image_count: int, model: str) -> None:
    """Ollama versions too old for a model can drop its images without an error.

    The model then invents a plausible scene, so fail instead of storing it.
    """
    used = reply.get("prompt_eval_count")
    # Prompts run at 4 to 5 characters per token; 6 keeps the text estimate low.
    if used is not None and used < len(prompt) // 6 + image_count * MIN_TOKENS_PER_IMAGE:
        raise LlmError(
            f"{model} ignored the images ({used} prompt tokens for {image_count} images). "
            "Upgrade Ollama, or choose another model with --vision-model."
        )


def context_size(prompt: str, image_count: int, max_tokens: int) -> int:
    """Smallest standard context that fits the request.

    Ollama silently truncates prompts that do not fit, which would drop frames unnoticed.
    """
    needed = len(prompt) // 3 + image_count * TOKENS_PER_IMAGE + max_tokens + 256
    size = MIN_CONTEXT
    while size < needed:
        size *= 2
    if size > MAX_CONTEXT:
        raise LlmError(f"Request needs about {needed} tokens; the limit is {MAX_CONTEXT}. Use fewer frames.")
    return size


def clean_output(raw: str) -> str:
    """Drop reasoning blocks and chat-template leftovers."""
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE)
    # Some templates open the block in the prompt, so only the closing tag shows up here.
    text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1]
    # An unclosed block means the token budget ran out while reasoning: there is no answer.
    text = re.split(r"<think>", text, flags=re.IGNORECASE)[0]
    text = re.sub(r"^\s*assistant:\s*", "", text, flags=re.IGNORECASE)
    for stop in STOP_SEQUENCES:
        text = text.split(stop, 1)[0]
    return text.strip()
