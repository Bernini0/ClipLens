"""Camera, room and time constraints taken from a query.

Camera and room ids are matched in code against the ids that exist. The model is only asked
to turn a time phrase into a range, and only when the query contains one.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta

from ..llm import ChatModel
from ..models import Clip
from .indexer import parse_time

log = logging.getLogger(__name__)

_MONTH = r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
_UNIT = r"(?:minute|hour|day|week|month|year)s?"
_TIME_SIGNAL = re.compile(
    rf"""\b(?:
        today | yesterday | tonight
      | (?:this|last|past|previous)\s+(?:\w+\s+)?(?:morning|afternoon|evening|night|weekend|{_UNIT})
      | (?:\d+|an?|one|two|three|few)\s+{_UNIT}\s+ago
      | monday | tuesday | wednesday | thursday | friday | saturday | sunday
      | {_MONTH}\s+\d{{1,4}} | \d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH}
      | (?:in|during|since|last)\s+{_MONTH}
      | \d{{4}}[-/_]\d{{1,2}}[-/_]\d{{1,2}} | \d{{1,2}}[-/]\d{{1,2}}(?:[-/]\d{{2,4}})?
      | \d{{1,2}}:\d{{2}} | \d{{1,2}}\s*[ap]\.?m
      | (?:before|after|since|until|by|at)\s+(?:noon|midnight)
    )\b""",
    re.IGNORECASE | re.VERBOSE,
)


@dataclass
class Filters:
    cameras: list[str] = field(default_factory=list)
    rooms: list[str] = field(default_factory=list)
    after: datetime | None = None
    before: datetime | None = None

    def __bool__(self) -> bool:
        return bool(self.cameras or self.rooms or self.after or self.before)

    def matches(self, clip: Clip) -> bool:
        if self.cameras and clip.camera_id not in self.cameras:
            return False
        if self.rooms and not {clip.room_id, *clip.room_tags} & set(self.rooms):
            return False
        if self.after or self.before:
            start = parse_time(clip.timestamp_start)
            if start is None:
                return False
            end = parse_time(clip.timestamp_end) or start
            # A clip counts when any part of it falls inside the range.
            return not ((self.after and end < self.after) or (self.before and start > self.before))
        return True

    def describe(self) -> dict[str, str]:
        items = {
            "camera": ", ".join(self.cameras),
            "room": ", ".join(self.rooms),
            "after": self.after.isoformat(timespec="seconds") if self.after else "",
            "before": self.before.isoformat(timespec="seconds") if self.before else "",
        }
        return {k: v for k, v in items.items() if v}


def extract_filters(
    query: str, clips: Iterable[Clip], llm: ChatModel, max_tokens: int, now: datetime | None = None
) -> Filters:
    clips = list(clips)
    filters = Filters(
        cameras=ids_in_query(query, {c.camera_id for c in clips}),
        rooms=ids_in_query(query, {r for c in clips for r in (c.room_id, *c.room_tags)}),
    )
    if has_time_signal(query):
        filters.after, filters.before = _extract_range(
            query, llm, max_tokens, now or datetime.now().astimezone()
        )
    return filters


def has_time_signal(query: str) -> bool:
    return bool(_TIME_SIGNAL.search(query))


def ids_in_query(query: str, known: Iterable[str]) -> list[str]:
    """Known ids the query mentions, ignoring spacing: "cam 1" and "cam_1" both mean "cam1"."""
    found = []
    for id in sorted(filter(None, known)):
        tokens = re.findall(r"[^\W\d_]+|\d+", id.lower())
        pattern = r"(?<![^\W_])" + r"[\s_-]*".join(map(re.escape, tokens)) + r"(?![^\W_])"
        if tokens and re.search(pattern, query.lower()):
            found.append(id)
    return found


def _extract_range(
    query: str, llm: ChatModel, max_tokens: int, now: datetime
) -> tuple[datetime | None, datetime | None]:
    # Small models are poor at date arithmetic, so hand them a calendar.
    days = [now.date() - timedelta(days=n) for n in range(8)]
    calendar = "\n".join(
        f"{d:%A} {d.isoformat()}" + (" (today)" if n == 0 else " (yesterday)" if n == 1 else "")
        for n, d in enumerate(days)
    )
    prompt = f"""\
Convert the time phrase in a security camera search query into a time range.
Current local time: {now:%Y-%m-%dT%H:%M:%S}
Recent days:
{calendar}

Return ONLY a JSON object with these keys, using local time formatted YYYY-MM-DDTHH:MM:SS, or null when \
that side is open:
{{"time_after": ..., "time_before": ...}}

Rules:
- A whole day runs from 00:00:00 to 23:59:59.
- Morning is 05:00-12:00, afternoon 12:00-17:00, evening 17:00-21:00, night 21:00-05:00 the next day.
- "after X" sets only time_after. "before X" sets only time_before. If a day is also given or implied, \
use the end or start of that day for the other side.
- Recorded events are in the past, so a weekday means its most recent occurrence.

Query: {query}
JSON:"""
    raw = llm.chat(prompt, max_tokens=max_tokens, temperature=0.0, json_output=True)
    try:
        data = json.loads(raw)
    except ValueError:
        data = None
    if not isinstance(data, dict):
        log.warning("Ignoring unreadable time filter: %r", raw)
        return None, None
    after = _parse_bound(data.get("time_after"), time.min)
    before = _parse_bound(data.get("time_before"), time(23, 59, 59))
    if after and before and after > before:
        log.warning("Ignoring reversed time range %s to %s", after, before)
        return None, None
    return after, before


def _parse_bound(value: object, default_time: time) -> datetime | None:
    if not isinstance(value, str) or (parsed := parse_time(value)) is None:
        return None
    if len(value.strip()) == 10:  # date only
        return datetime.combine(parsed.date(), default_time).astimezone()
    return parsed
