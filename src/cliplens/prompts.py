"""Summarization prompts and the parsers for their answers."""

from __future__ import annotations

import re

from .models import DetectedFace
from .tags.taxonomy import TagTaxonomy

_FORMAT = """\
TITLE: <three to six word noun phrase naming the main action, Title Case, no trailing period>
SUMMARY: <two to three sentence summary describing the MAIN ACTIONS>"""

_PEOPLE_RULES = """\
- When a person is named, USE THAT NAME instead of "a person", "an individual" or "someone".
- Tokens like "Unknown_1" are INTERNAL TRACKING LABELS and must NEVER appear in your output. Call \
unrecognized people "an unidentified person", or "one unidentified person" and "another unidentified \
person" when you must tell them apart.
- Assume the same individual persists over time. Treat two appearances as DIFFERENT people only when \
both are visible at the SAME moment. Differences in clothing color, posture or position usually come \
from lighting or camera angle.
- Count people as the maximum visible at any single moment, never the sum across moments. When unsure, \
prefer fewer people.
- Do not describe the room, furniture, lighting or surroundings unless they are part of the action.
- Write in a neutral security-camera style."""


def single_pass_prompt(
    frame_count: int, duration: float, known: list[str], unknown: list[str], guidance: list[str]
) -> str:
    return f"""\
You are given {frame_count} frames from a security camera, in chronological order, spanning a \
{duration:.1f}-second video. The first image is Frame 1, the second is Frame 2, and so on.
Read the frames IN ORDER and describe how the activity PROGRESSES: what happens at the start, how it \
changes, and how it ends. Do NOT summarize only the first or last few frames.

{_roster(known, unknown)}{_guidance_block(guidance)}Answer in EXACTLY this format and output nothing else:
{_FORMAT}

Rules:
- Describe ONLY what people or moving objects are DOING.
{_PEOPLE_RULES}

Example of a correctly formatted answer (format only; describe YOUR frames, not this scene):
TITLE: Package Delivery At Front Door
SUMMARY: A delivery courier walks up to the front door carrying a parcel and sets it on the step. They \
press the doorbell, wait briefly, then turn and walk away."""


def captions_prompt(frame_count: int, guidance: list[str]) -> str:
    lines = "\n".join(f"Frame {k}: <one sentence describing that frame>" for k in range(1, frame_count + 1))
    return f"""\
You are given {frame_count} frames from a security camera, in chronological order. The first image is \
Frame 1, the second is Frame 2, and so on.
For EACH frame write ONE short factual sentence, like a security camera log, saying ONLY what people or \
moving objects are DOING in that frame. Ignore room layout, furniture and lighting unless they are part \
of the action. Neighbouring frames may help you understand motion, but each line describes only its own \
frame. If nobody is visible, write "No people visible."

{_guidance_block(guidance)}Output EXACTLY {frame_count} lines in this format and nothing else:
{lines}

Examples of acceptable sentences:
- "Alice sits at a desk and types on a laptop."
- "An unidentified person walks in through the door and sits on the sofa.\""""


def timeline_summary_prompt(duration: float, timeline: str, known: list[str], unknown: list[str]) -> str:
    return f"""\
Summarize this {duration:.1f}-second security camera video from its timeline.

{_roster(known, unknown)}Video timeline:
{timeline}

Answer in EXACTLY this format and output nothing else:
{_FORMAT}

Rules:
- Focus on what each person or subject is doing and how the activity changes over time.
{_PEOPLE_RULES}
- When exactly one named person was observed, presume that a brief or vague appearance ("a person", \
"someone walking past") is that same person, unless two people are visible at the SAME moment."""


def tags_prompt(title: str, summary: str, max_tags: int, taxonomy: TagTaxonomy, known: list[str]) -> str:
    names = f"Named people, also allowed as tags: {', '.join(known)}\n" if known else ""
    return f"""\
You label security-camera videos with search tags.

Video title: {title}
Video summary: {summary}

Allowed tags, by category:
{taxonomy.prompt_vocabulary()}
{names}
Output a SINGLE line with up to {max_tags} tags from the list above, separated by commas, and nothing else.
Rules:
- Choose only tags the title or summary clearly supports. Fewer correct tags beat more doubtful ones.
- Output the tags only, never the category names.
- No numbering, no quotes, no sentences."""


def people_guidance(faces: list[DetectedFace], style: str) -> str:
    """Who is visible in one frame. Empty when nobody is recognized: "a person" is right then."""
    if style == "none":
        return ""
    # The detector can return two boxes for one face, which would read as two people.
    best: dict[str, DetectedFace] = {}
    for face in faces:
        if face.name not in best or face.similarity > best[face.name].similarity:
            best[face.name] = face
    known = [_format_face(f, style) for f in best.values() if f.is_known]
    if not known:
        return ""
    text = ", ".join(known)
    if others := len(best) - len(known):
        text += f", plus {others} unidentified"
    return text


def _format_face(face: DetectedFace, style: str) -> str:
    details = []
    if style in ("qualitative", "both") and face.position_tag:
        details.append(face.position_tag)
    if style in ("normalized", "both") and face.bbox:
        details.append(f"x={face.center_x:.2f}, y={face.center_y:.2f}")
    return f"{face.name} ({'; '.join(details)})" if details else face.name


def _guidance_block(guidance: list[str]) -> str:
    lines = [f"Frame {k}: {text}" for k, text in enumerate(guidance, 1) if text]
    if not lines:
        return ""
    return (
        "Face recognition identified these people. Use their names, but do not copy these lines:\n"
        + "\n".join(lines)
        + "\n\n"
    )


def _roster(known: list[str], unknown: list[str]) -> str:
    text = ""
    if known:
        text += f"People observed in this video (use these exact names): {', '.join(known)}.\n"
    if unknown:
        text += (
            f"Unrecognized-person labels (INTERNAL, not a head count): {', '.join(unknown)}. "
            "One person may have several labels.\n"
        )
    return text + "\n" if text else ""


def parse_title_and_summary(text: str) -> tuple[str, str]:
    text = text.replace("**", "").strip()
    title = re.search(r"^\s*TITLE:\s*(.+)$", text, re.IGNORECASE | re.MULTILINE)
    summary = re.search(r"^\s*SUMMARY:\s*(.+)", text, re.IGNORECASE | re.MULTILINE | re.DOTALL)
    if not title and not summary:
        return re.split(r"[.\n]", text, maxsplit=1)[0].strip(), text
    return (
        title.group(1).strip().rstrip(".") if title else "",
        " ".join(summary.group(1).split()) if summary else "",
    )


_FRAME_LABEL = re.compile(r"^\W*frame\s*(\d+)\s*[:.)\-]\s*(.*)$", re.IGNORECASE)


def parse_captions(text: str, count: int) -> list[str]:
    """One caption per frame; frames the model skipped come back empty."""
    captions = [""] * count
    current: int | None = None
    for line in filter(None, (raw.strip() for raw in text.replace("**", "").splitlines())):
        if match := _FRAME_LABEL.match(line):
            number = int(match.group(1))
            current = number - 1 if 1 <= number <= count else None
            line = match.group(2)
        if current is not None:
            captions[current] = f"{captions[current]} {line}".strip()
    return captions


def parse_tags(text: str, max_tags: int) -> list[str]:
    tags: list[str] = []
    for part in re.split(r"[,;\n]", text):
        tag = re.sub(r"^\s*tags\s*:", "", part, flags=re.IGNORECASE)
        tag = re.sub(r"^[\s\d.)*•\"'-]+", "", tag).strip(" \t\"'.*").lower()
        if tag and len(tag) <= 40 and tag not in tags:
            tags.append(tag)
    return tags[:max_tags]
