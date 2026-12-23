"""Query expansion and cited answers."""

from __future__ import annotations

import re

from ..llm import ChatModel
from ..models import Clip
from .filters import has_time_signal

NO_RESULTS = "No relevant clips found for your query."

_OVERVIEW_STARTS = ("what happened", "summarize", "summary", "overview", "give me", "tell me what happened")


def rewrite_query(query: str, llm: ChatModel, max_tokens: int, temperature: float) -> str:
    """The query plus synonyms, to improve recall."""
    prompt = f"""\
You expand search queries for a security camera system whose clips are described by short summaries.
Add synonyms, related terms and alternate phrasings that such summaries might use. Keep the meaning.
Examples: "bag" adds backpack, suitcase, purse, luggage; "car" adds vehicle, van, truck; "fight" adds \
altercation, assault.
Return ONLY the expansion terms on a single line, nothing else.

User query: {query}
Expansion:"""
    lines = llm.chat(prompt, max_tokens=max_tokens, temperature=temperature).splitlines()
    return f"{query} {lines[0].strip()}" if lines else query


def compose_answer(
    query: str, clips: list[Clip], llm: ChatModel, max_tokens: int, temperature: float
) -> str:
    if not clips:
        return NO_RESULTS
    context = "\n\n".join(_describe(c) for c in clips)
    prompt = f"""\
You are a surveillance QA assistant. Answer the question using ONLY the clip summaries below.

Question: {query}

{len(clips)} retrieved clips:
{context}

Rules:
{_scope_rules(query)}
- State only what the summaries say. Do not speculate, and do not treat similar events as the same event.
- People listed for a clip were identified by face recognition; "an unidentified person" in that clip's \
summary may refer to them.
- End every factual sentence with the id of its clip in square brackets, copied exactly, for example \
[{clips[0].clip_id}].
- Write exactly one paragraph, with no list and no sources section.

Answer:"""
    return llm.chat(prompt, max_tokens=max_tokens, temperature=temperature) or NO_RESULTS


def cited_clips(answer: str, clips: list[Clip]) -> list[str]:
    """Ids cited in the answer that were really retrieved, in order of mention."""
    valid = {c.clip_id for c in clips}
    groups = re.findall(r"\[([^\]]+)\]", answer)
    mentioned = (id.strip() for group in groups for id in group.split(","))
    return list(dict.fromkeys(id for id in mentioned if id in valid))


def _scope_rules(query: str) -> str:
    if query.strip().lower().startswith(_OVERVIEW_STARTS) and has_time_signal(query):
        # The time filter already chose the clips, so all of them belong in the answer.
        return "- Every clip below is in scope. Give one factual statement for EVERY clip; do not omit any."
    return f"""\
- Consider each clip in turn. Report EVERY clip that matches the question, and leave the others out \
without mentioning them.
- A clip matches when any part of its summary or tags fits the question, even if that is not the main \
subject. Synonyms and more specific terms count: a backpack is a bag, a van is a vehicle, a dog or a \
bird is an animal.
- Only if no clip matches at all, reply with exactly: {NO_RESULTS}"""


def _describe(clip: Clip) -> str:
    lines = [f"[{clip.clip_id}]", f"Time: {clip.timestamp_start or '?'} to {clip.timestamp_end or '?'}"]
    if clip.room_id or clip.camera_id:
        lines.append(f"Location: {', '.join(filter(None, [clip.room_id, clip.camera_id]))}")
    if clip.known_persons:
        lines.append(f"People: {', '.join(clip.known_persons)}")
    if clip.tags:
        lines.append(f"Tags: {', '.join(clip.tags)}")
    lines.append(f"Summary: {clip.summary}")
    return "\n  ".join(lines)
