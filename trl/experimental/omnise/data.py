"""Validation of annotations and rendering of the target completions."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from .trace import normalize_relation, parse_time_span_seconds, parse_trace


Record = dict[str, Any]


def read_rows(path: str | Path) -> Iterator[Record]:
    """Read a JSONL file, skipping empty lines."""
    with open(path, encoding="utf-8") as source:
        for row in source:
            if row.strip():
                yield json.loads(row)


def render_trace(events: list[Record], steps: list[Record], answer: str) -> str:
    """Write an annotation as the completion the policy should produce."""
    support = [
        f'<event id="{e["event_id"]}"><time>{e["time_span"]}</time>'
        f"<visual>{e['visual_cue']}</visual><audio>{e['audio_cue']}</audio>"
        f"<bind>{e['relation']}</bind></event>"
        for e in events
    ]
    reasoning = [f'<step id="{s["step_id"]}" cite="{",".join(s["cites"])}">{s["text"]}</step>' for s in steps]
    return "\n".join([*support, "<think>", *reasoning, "</think>", f"<answer>{answer}</answer>"])


def convert_record(row: Record) -> Record:
    """Validate one annotation and render its target completion.

    Raises:
        ValueError: If a field is missing or invalid. The message names the field.
    """
    fields = {key: str(row.get(key) or "").strip() for key in ("sample_id", "question", "video", "answer")}
    for key in (*fields, "events", "reasoning_steps"):
        if not row.get(key):
            raise ValueError(f"missing_{key}")
    video = Path(fields["video"])
    if video.is_absolute() or ".." in video.parts:
        raise ValueError("video")
    signals = str(row.get("required_signals") or "AV").upper()
    if signals not in {"AV", "A", "V"}:
        raise ValueError("required_signals")
    letter = str(row.get("answer_letter") or "").strip().upper()
    if letter and not re.fullmatch("[A-Z]", letter):
        raise ValueError("answer_letter")
    answer = fields["answer"]
    if letter and not re.match(rf"^{letter}(?:[.)]|$)", answer):
        answer = f"{letter}. {answer}"

    events = [
        {
            "event_id": event.get("event_id", ""),
            "time_span": str(event.get("time_span", "")).strip(),
            "visual_cue": event.get("visual_cue") or "<none>",
            "audio_cue": event.get("audio_cue") or "<none>",
            "relation": normalize_relation(event.get("relation", "")),
        }
        for event in row["events"]
    ]
    events.sort(key=lambda e: parse_time_span_seconds(e["time_span"]) or (float("inf"), 0.0))
    steps = [
        {"step_id": step.get("step_id") or f"R{i}", "text": step.get("text", ""), "cites": step.get("cites") or []}
        for i, step in enumerate(row["reasoning_steps"], 1)
    ]
    completion = render_trace(events, steps, answer)
    parsed = parse_trace(completion)
    if not parsed.valid_structure:
        raise ValueError(re.sub(r"\.[ER]\d+\.", ".", parsed.malformed_fields[0]))
    return {
        **fields,
        "answer": answer,
        "answer_letter": letter,
        "required_signals": signals,
        "events": events,
        "reasoning_steps": steps,
        "completion": completion,
    }


def convert_records(rows: Iterable[Record], stats: Counter[str] | None = None) -> Iterator[Record]:
    """Convert annotations, skipping invalid and repeated ones. `stats` receives the count of each outcome."""
    seen: set[str] = set()
    counts = stats if stats is not None else Counter()
    for row in rows:
        counts["total"] += 1
        try:
            record = convert_record(row)
        except ValueError as exc:
            counts[f"excluded.{exc}"] += 1
            continue
        if record["sample_id"] in seen:
            counts["excluded.duplicate_id"] += 1
            continue
        seen.add(record["sample_id"])
        counts["accepted"] += 1
        yield record
