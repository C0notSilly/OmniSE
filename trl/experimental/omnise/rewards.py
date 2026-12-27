"""Support, process and answer rewards."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from .judges import Judge
from .trace import Event, Trace, parse_time_span_seconds, temporal_iou_seconds, token_f1


Record = dict[str, Any]
Match = tuple[Event, Record]
Span = tuple[float, float]
EMPTY_CUES = {"<none>", "none", "n/a", "null"}
OPTION = re.compile(r"^\s*\(?([A-Z])[.)]\s+(.+)$", re.MULTILINE)
LETTER = re.compile(
    r"^(?:(?:the\s+)?(?:answer|option|choice)(?:\s+is)?\s*[:\-]?\s*)?"
    r"[\[(]?([A-Z])(?:[\])\.:,\-]|\s*$)",
    re.IGNORECASE,
)


def _chronology(time: Any) -> Span:
    return parse_time_span_seconds(time) or (float("inf"), float("inf"))


def align_events(events: tuple[Event, ...], references: list[Record]) -> list[Match]:
    """Pair the j-th predicted event with the j-th reference event in time order."""
    predicted = sorted(events, key=lambda event: _chronology(event.time_text))
    gold = sorted(references, key=lambda event: _chronology(event.get("time_span")))
    return list(zip(predicted, gold, strict=False))


def overlap_events(events: tuple[Event, ...], references: list[Record]) -> list[Match]:
    """Pair events by maximum total overlap, to look up reference audio text for the process judge."""
    predicted = sorted(events, key=lambda event: _chronology(event.time_text))
    gold = sorted(references, key=lambda event: _chronology(event.get("time_span")))
    n, m = len(predicted), len(gold)
    previous = [(0.0, 0)] * (m + 1)
    path = [bytearray(m + 1) for _ in range(n + 1)]
    for i, event in enumerate(predicted, 1):
        current = [(0.0, 0)]
        for j, ref in enumerate(gold, 1):
            overlap = temporal_iou_seconds(event.time_text, ref.get("time_span"))
            total, count = previous[j - 1]
            options = [previous[j], current[j - 1], (total + overlap, count + 1)]
            choice = max(range(3), key=options.__getitem__)
            current.append(options[choice])
            path[i][j] = choice
        previous = current
    pairs: list[Match] = []
    while n and m:
        direction = path[n][m]
        if direction == 2:
            pairs.append((predicted[n - 1], gold[m - 1]))
        n -= int(direction != 1)
        m -= int(direction != 0)
    return pairs[::-1]


def _cue(candidate: str, reference: str, question: str, judge: Judge) -> float:
    if not candidate or not reference:
        return 0.0
    if candidate.casefold() in EMPTY_CUES or reference.casefold() in EMPTY_CUES:
        return float(candidate.casefold() in EMPTY_CUES and reference.casefold() in EMPTY_CUES)
    return judge.similarity(candidate, reference, question)


def score_support(parsed: Trace, record: Record, judge: Judge) -> tuple[float, float, float, float]:
    """Return the time, visual, audio and binding rewards of a support branch."""
    references = record.get("events") or []
    question = record.get("question", "")
    time = visual = audio = binding = 0.0
    for event, ref in align_events(parsed.events, references):
        time += temporal_iou_seconds(event.time_text, ref.get("time_span"))
        visual += _cue(event.visual_text, ref.get("visual_cue"), question, judge)
        audio += _cue(event.audio_text, ref.get("audio_cue"), question, judge)
        relation = str(ref.get("relation") or ref.get("bind") or "").strip()
        binding += float(bool(relation) and event.relation_text.casefold() == relation.casefold())
    n = max(1, len(references))
    return time / n, visual / n, audio / n, binding / n


def _choice(record: Record) -> str:
    return str(record.get("answer_letter") or record.get("reference_answer_letter") or "").strip().upper()


def _answer(record: Record) -> str:
    return str(record.get("answer") or record.get("reference_answer") or "").strip()


def answer_score(parsed: Trace, record: Record) -> float:
    candidate = parsed.answer_text.strip()
    if letter := _choice(record):
        match = LETTER.match(candidate)
        return float(bool(match) and match.group(1).upper() == letter)
    return token_f1(candidate, _answer(record))


def _evidence(parsed: Trace, cited: set[str], record: Record) -> list[Record]:
    refs = {
        event.event_id: ref
        for event, ref in overlap_events(parsed.events, record.get("events") or [])
        if temporal_iou_seconds(event.time_text, ref.get("time_span")) > 0
    }
    seen = Counter(e.event_id for e in parsed.events)
    evidence = []
    for event in parsed.events:
        if event.event_id not in cited or seen[event.event_id] != 1:
            continue
        span = parse_time_span_seconds(event.time_text)
        if span is None or not event.visual_text or not event.audio_text or not event.relation_text:
            continue
        evidence.append(
            {
                "id": event.event_id,
                "time": span,
                "visual": event.visual_text,
                "audio": event.audio_text,
                "relation": event.relation_text,
                "audio_text": refs.get(event.event_id, {}).get("audio_cue", ""),
            }
        )
    return evidence


def _process_score(parsed: Trace, record: Record, judge: Judge) -> float:
    steps = parsed.reasoning_steps
    if not steps or any(not step.text or not step.cites for step in steps):
        return 0.0
    cited = {name for step in steps for name in step.cites}
    evidence = _evidence(parsed, cited, record)
    if len(evidence) != len(cited):
        return 0.0
    question = record.get("question", "")
    context = {
        "question": OPTION.sub("", question).strip(),
        "options": "\n".join(match[0].strip() for match in OPTION.finditer(question)),
        "evidence": evidence,
        "steps": [{"text": s.text, "cites": s.cites} for s in steps],
        "answer": parsed.answer_text,
    }
    return judge.process(context, str(record.get("video") or record.get("video_path") or ""))


def score_answer(parsed: Trace, record: Record, judge: Judge) -> float:
    if _choice(record) or judge.answer_metric == "f1":
        return answer_score(parsed, record)
    reference = _answer(record)
    if not parsed.answer_text or not reference:
        return 0.0
    return judge.similarity(parsed.answer_text, reference, record.get("question", ""))


def score_leaf(parsed: Trace, record: Record, judge: Judge) -> tuple[float, float]:
    """Return the process and answer rewards of a continuation."""
    return _process_score(parsed, record, judge), score_answer(parsed, record, judge)
