"""Audio-Visual Evidence Trace (AVET) format and parser."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import torch


TOKEN_KEYS = ("time", "vis", "aud", "rel", "think", "ans")
RELATIONS = (
    "visual_only",
    "audio_only",
    "same_event",
    "parallel",
    "audio_disambiguates_visual",
    "visual_disambiguates_audio",
    "before",
    "after",
    "offscreen_audio",
    "AV",
)
_ATTR = re.compile(r"([A-Za-z_][\w:-]*)\s*=\s*([\"'])(.*?)\2")
_TIME = re.compile(r"^\s*(\d+(?::\d+){0,2}(?:\.\d+)?)\s*-\s*(\d+(?::\d+){0,2}(?:\.\d+)?)\s*$")
_ANSWER_PREFIX = re.compile(r"^(?:the\s+answer\s+is|answer)\s*[:\-]\s*")
_BLOCK = re.compile(r"<(event|think|answer)\b([^>]*)>(.*?)</\1>", re.IGNORECASE | re.DOTALL)
_FIELD = re.compile(r"<(time|visual|audio|bind)\b[^>]*>(.*?)</\1>", re.IGNORECASE | re.DOTALL)
_STEP = re.compile(r"<step\b([^>]*)>(.*?)</step>", re.IGNORECASE | re.DOTALL)
_ROUTES = {"time": "time", "visual": "vis", "audio": "aud", "relation": "rel"}
_ORDER = {"event": 0, "think": 1, "answer": 2}


@dataclass(frozen=True)
class Span:
    start: int
    end: int


@dataclass(frozen=True)
class Event:
    event_id: str
    time_text: str
    visual_text: str
    audio_text: str
    relation_text: str
    token_spans: dict[str, tuple[Span, ...]]


@dataclass(frozen=True)
class Step:
    step_id: str
    cites: tuple[str, ...]
    text: str
    token_spans: tuple[Span, ...]


@dataclass(frozen=True)
class Trace:
    events: tuple[Event, ...]
    reasoning_steps: tuple[Step, ...]
    answer_text: str
    token_spans: dict[str, tuple[Span, ...]]
    malformed_fields: tuple[str, ...]

    @property
    def valid_structure(self) -> bool:
        return not self.malformed_fields


Project = Callable[[Span], Span]


def _seconds(text: str) -> float:
    total = 0.0
    for piece in text.split(":"):
        total = total * 60 + float(piece)
    return total


def parse_time_span_seconds(value: Any) -> tuple[float, float] | None:
    """Read `MM:SS-MM:SS`, `HH:MM:SS-HH:MM:SS`, seconds or a pair of numbers. Invalid spans return `None`."""
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            start, end = float(value[0]), float(value[1])
        except (TypeError, ValueError):
            return None
    elif match := _TIME.match(str(value or "")):
        start, end = _seconds(match[1]), _seconds(match[2])
    else:
        return None
    return (start, end) if start < end else None


def temporal_iou_seconds(predicted: Any, reference: Any) -> float:
    a, b = parse_time_span_seconds(predicted), parse_time_span_seconds(reference)
    if a is None or b is None:
        return 0.0
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0])) / (max(a[1], b[1]) - min(a[0], b[0]))


def _words(text: Any) -> list[str]:
    value = _ANSWER_PREFIX.sub("", str(text or "").lower())
    return re.findall(r"[a-z0-9]+", value)


def token_f1(predicted: Any, reference: Any) -> float:
    candidate, target = _words(predicted), _words(reference)
    overlap = sum((Counter(candidate) & Counter(target)).values())
    if not overlap:
        return 0.0
    precision, recall = overlap / len(candidate), overlap / len(target)
    return 2.0 * precision * recall / (precision + recall)


def _attrs(text: str) -> dict[str, str]:
    return {match[1].lower(): match[3].strip() for match in _ATTR.finditer(text)}


def normalize_relation(value: str) -> str:
    key = re.sub(r"[ -]+", "_", value.strip().lower())
    return "AV" if key == "av" else key


def _field_name(tag: str) -> str:
    return "relation" if tag.lower() == "bind" else tag.lower()


def _parse_event(block: re.Match[str], duplicate: bool, project: Project, errors: list[str]) -> Event:
    attrs = _attrs(block[2])
    event_id = attrs.get("id", "")
    fields = list(_FIELD.finditer(block[3]))
    names = [_field_name(field[1]) for field in fields]
    values = dict.fromkeys(_ROUTES, "")
    tokens: dict[str, tuple[Span, ...]] = dict.fromkeys(_ROUTES.values(), ())
    if not event_id or duplicate:
        errors.append("event.id.invalid")
    for name, route in _ROUTES.items():
        if names.count(name) != 1:
            errors.append(f"event.{event_id}.{name}.count")
            continue
        field = fields[names.index(name)]
        value = field[2].strip()
        if name == "relation":
            value = normalize_relation(value)
            if value not in RELATIONS:
                value = ""
        if name == "time" and parse_time_span_seconds(value) is None:
            value = ""
        if not value or not event_id or duplicate:
            errors.append(f"event.{event_id}.{name}.invalid")
            continue
        values[name] = value
        offset = block.start(3)
        span = Span(offset + field.start(), offset + field.end())
        tokens[route] = (project(span),)
    return Event(
        event_id,
        values["time"],
        values["visual"],
        values["audio"],
        values["relation"],
        tokens,
    )


def _parse_steps(block: re.Match[str], event_ids: set[str], project: Project, errors: list[str]) -> tuple[Step, ...]:
    steps = []
    for index, match in enumerate(_STEP.finditer(block[3]), 1):
        attrs = _attrs(match[1])
        step_id = attrs.get("id", f"R{index}")
        cites = tuple(filter(None, re.split(r"[,;\s]+", attrs.get("cite", ""))))
        span = Span(block.start(3) + match.start(), block.start(3) + match.end())
        text = match[2].strip()
        valid = bool(text and cites and set(cites) <= event_ids)
        if not valid:
            errors.append(f"step.{step_id}.invalid")
        steps.append(
            Step(
                step_id,
                cites,
                text,
                (project(span),) if valid else (),
            )
        )
    if not steps:
        errors.append("think.step.missing")
    return tuple(steps)


def _projector(offsets: list[tuple[int, int]]) -> Project:
    starts = [start for start, _ in offsets]
    ends = [end for _, end in offsets]

    def project(span: Span) -> Span:
        return Span(bisect_right(ends, span.start), bisect_left(starts, span.end))

    return project


def _parse(text: str, project: Project) -> Trace:
    blocks = list(_BLOCK.finditer(text))
    names = [block[1].lower() for block in blocks]
    errors: list[str] = []
    if names != sorted(names, key=_ORDER.get) or _BLOCK.sub("", text).strip():
        errors.append("trace.order_or_text")
    boundary = re.search(r"<(?:think|answer)\b", text, re.IGNORECASE)
    support_end = boundary.start() if boundary else len(text)
    event_blocks = [b for b in blocks if b[1].lower() == "event" and b.end() <= support_end]
    counts = Counter(_attrs(b[2]).get("id", "") for b in event_blocks)
    events = tuple(_parse_event(b, counts[_attrs(b[2]).get("id", "")] > 1, project, errors) for b in event_blocks)
    if not events:
        errors.append("events.missing")
    spans: dict[str, list[Span]] = {k: [] for k in TOKEN_KEYS}
    for event in events:
        for key, items in event.token_spans.items():
            spans[key].extend(items)
    steps = ()
    if names.count("think") == 1:
        ids = {key for key, count in counts.items() if key and count == 1}
        steps = _parse_steps(blocks[names.index("think")], ids, project, errors)
        spans["think"] = [s for step in steps for s in step.token_spans]
    else:
        errors.append("think.count")
    answer = ""
    if names.count("answer") == 1 and names[-1] == "answer":
        answer = blocks[-1][3].strip()
        if answer:
            spans["ans"].append(project(Span(*blocks[-1].span())))
    if not answer:
        errors.append("answer.missing")
    return Trace(
        events,
        steps,
        answer,
        {key: tuple(value) for key, value in spans.items()},
        tuple(errors),
    )


def _decode(tokenizer: Any, ids: list[int]) -> str:
    return tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def _offsets(text: str, ids: list[int], tokenizer: Any) -> list[tuple[int, int]]:
    if getattr(tokenizer, "is_fast", False):
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if list(encoded["input_ids"]) == ids:
            return list(encoded["offset_mapping"])
    pieces = [_decode(tokenizer, [i]) for i in ids]
    if "".join(pieces) == text:
        ends = [0]
        for piece in pieces:
            ends.append(ends[-1] + len(piece))
        return list(pairwise(ends))
    boundaries = [len(_decode(tokenizer, ids[:i]).rstrip("\ufffd")) for i in range(len(ids))]
    boundaries.append(len(text))
    return list(pairwise(boundaries))


def parse_trace(text: str, tokenizer: Any = None) -> Trace:
    """Parse a completion. Spans are characters, or tokens if a tokenizer is given."""
    if tokenizer is None:
        return _parse(text, lambda span: span)
    ids = tokenizer.encode(text, add_special_tokens=False)
    return _parse(text, _projector(_offsets(text, ids, tokenizer)))


def trace_masks(token_ids: list[int], tokenizer: Any) -> dict[str, torch.Tensor]:
    """Assign each token to at most one reward facet. Malformed fields get no tokens."""
    special = set(getattr(tokenizer, "all_special_ids", ()))
    positions = [i for i, token in enumerate(token_ids) if token not in special]
    ids = [token_ids[i] for i in positions]
    text = _decode(tokenizer, ids)
    offsets = _offsets(text, ids, tokenizer)
    parsed = parse_trace(text)
    masks = {k: torch.zeros(len(token_ids), dtype=torch.float32) for k in TOKEN_KEYS}
    intervals = sorted((span.start, span.end, key) for key, spans in parsed.token_spans.items() for span in spans)
    cursor = 0
    for pos, (start, end) in zip(positions, offsets, strict=True):
        while cursor < len(intervals) and intervals[cursor][1] <= start:
            cursor += 1
        best, size = "", 0
        for index in range(cursor, len(intervals)):
            left, right, key = intervals[index]
            if left >= end:
                break
            overlap = min(right, end) - max(left, start)
            if overlap > size:
                best, size = key, overlap
        if best:
            masks[best][pos] = 1
    return masks
