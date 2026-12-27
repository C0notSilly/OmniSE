"""Reward judges."""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import re
import subprocess
import time
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .prompts import PROCESS_PROMPT, SEMANTIC_PROMPT
from .trace import token_f1


LOGGER = logging.getLogger(__name__)
SEMANTIC_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PROCESS_MODEL = "Qwen/Qwen3-VL-235B-A22B-Instruct-FP8"
RUBRIC = ("qcite", "qlocal", "qnonew", "qchain")
PROCESS_FPS = 2.0
PROCESS_MAX_FRAMES = 32
Metric = Literal["f1", "semantic"]
ProcessMetric = Literal["llm", "f1"]


class Judge(Protocol):
    """Scores cue similarity in [0, 1] and cited reasoning in [0, 4]."""

    answer_metric: Metric

    def similarity(self, candidate: str, reference: str, question: str = "") -> float: ...

    def process(self, context: dict[str, Any], video: str) -> float: ...

    @property
    def stats(self) -> dict[str, Any]: ...


@dataclass
class LexicalJudge:
    """Token F1 for every score. Needs no judge service."""

    answer_metric: Metric = "f1"
    counts: Counter[str] = field(default_factory=Counter)

    @property
    def stats(self) -> dict[str, Any]:
        return {"backend": "lexical", "failures": 0, **self.counts}

    def similarity(self, candidate: str, reference: str, question: str = "") -> float:
        self.counts["semantic_calls"] += 1
        return token_f1(candidate, reference)

    def process(self, context: dict[str, Any], video: str) -> float:
        self.counts["process_calls"] += 1
        return lexical_process(context)


@dataclass(frozen=True)
class Endpoint:
    url: str
    model: str
    api_key: str = field(repr=False)


@lru_cache(maxsize=128)
def _frames(path: str, start: float, end: float, count: int) -> tuple[str, ...]:
    video = Path(path).resolve(strict=True)
    stream = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "file",
            "-ss",
            str(start),
            "-t",
            str(end - start),
            "-i",
            str(video),
            "-frames:v",
            str(count),
            "-vf",
            f"fps={count / (end - start)},scale=512:-2",
            "-pix_fmt",
            "yuvj420p",
            "-c:v",
            "mjpeg",
            "-f",
            "image2pipe",
            "pipe:1",
        ],
        check=True,
        capture_output=True,
        timeout=60,
    ).stdout
    images = stream.replace(b"\xff\xd9\xff\xd8", b"\xff\xd9\x00SPLIT\x00\xff\xd8").split(b"\x00SPLIT\x00")
    return tuple("data:image/jpeg;base64," + base64.b64encode(x).decode("ascii") for x in images if x)


def _video_content(evidence: list[dict[str, Any]], video: str) -> list[dict[str, Any]] | None:
    """Sample each cited interval at 2 FPS, sharing at most 32 frames between intervals."""
    content: list[dict[str, Any]] = []
    budget = max(1, PROCESS_MAX_FRAMES // len(evidence))
    for unit in evidence:
        start, end = unit["time"]
        count = min(budget, max(1, math.ceil((end - start) * PROCESS_FPS)))
        frames = _frames(video, start, end, count)
        if not frames:
            return None
        for i, frame in enumerate(frames):
            timestamp = start + i * (end - start) / count
            content.append({"type": "text", "text": f"{unit['id']} at {timestamp:.3f}s"})
            content.append({"type": "image_url", "image_url": {"url": frame}})
    return content


def _process_content(context: dict[str, Any], video: str, video_frames: bool) -> str | list[dict[str, Any]] | None:
    evidence = context["evidence"]
    units = [{k: v for k, v in unit.items() if k != "audio_text"} for unit in evidence]
    values = {
        "audio_text": "\n".join(f"{u['id']}: {u['audio_text'] or '<none>'}" for u in evidence),
        "question": context["question"],
        "options": context["options"] or "None",
        "support_units": json.dumps(units, ensure_ascii=False),
        "reasoning_trace": json.dumps(context["steps"], ensure_ascii=False),
        "final_answer": context["answer"],
    }
    head, tail = PROCESS_PROMPT.split("{video}")
    tail = re.sub(r"\{(" + "|".join(values) + r")\}", lambda match: str(values[match[1]]), tail)
    if not video_frames:
        return f"{head}not provided{tail}"
    frames = _video_content(evidence, video)
    if frames is None:
        return None
    return [{"type": "text", "text": head}, *frames, {"type": "text", "text": tail}]


def lexical_process(context: dict[str, Any]) -> float:
    """Token F1 of each step against its cited captions, on the 0-4 scale of the process judge."""
    units = {item["id"]: item for item in context["evidence"]}
    scores = []
    for step in context["steps"]:
        text = " ".join(units[eid][key] for eid in step["cites"] for key in ("visual", "audio"))
        scores.append(token_f1(step["text"], text))
    return 4.0 * sum(scores) / len(scores)


def _read_scores(payload: bytes, keys: tuple[str, ...]) -> float:
    content = json.loads(payload)["choices"][0]["message"]["content"]
    scores = json.loads(content)
    total = 0.0
    for key in keys:
        value = scores[key]
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"Expected {key} in [0,1]")
        total += value
    return total


@dataclass
class OpenAIJudge:
    """Queries OpenAI-compatible chat endpoints."""

    semantic_endpoint: Endpoint
    process_endpoint: Endpoint | None
    timeout: float
    retries: int
    video_frames: bool
    answer_metric: Metric
    process_metric: ProcessMetric = "llm"
    counts: Counter[str] = field(default_factory=Counter)

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "backend": "openai",
            "semantic_model": self.semantic_endpoint.model,
            "process_model": self.process_endpoint.model if self.process_endpoint else None,
            "process_metric": self.process_metric,
            "video_frames": self.video_frames,
            "answer_metric": self.answer_metric,
            "failures": self.counts["failures"],
            **self.counts,
        }

    def _score(self, endpoint: Endpoint, prompt: str | None, content: Any, keys: tuple[str, ...]) -> float:
        headers = {"Content-Type": "application/json"}
        if endpoint.api_key:
            headers["Authorization"] = f"Bearer {endpoint.api_key}"
        messages = [{"role": "system", "content": prompt}] if prompt else []
        request = Request(
            endpoint.url.rstrip("/") + "/chat/completions",
            headers=headers,
            data=json.dumps(
                {
                    "model": endpoint.model,
                    "temperature": 0,
                    "max_tokens": 192,
                    "messages": [*messages, {"role": "user", "content": content}],
                }
            ).encode(),
        )
        for attempt in range(self.retries + 1):
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    return _read_scores(response.read(), keys)
            except (URLError, OSError, KeyError, ValueError, TypeError, IndexError) as exc:
                permanent = isinstance(exc, HTTPError) and 400 <= exc.code < 500 and exc.code not in (408, 429)
                self.counts["failed_attempts"] += 1
                if permanent or attempt == self.retries:
                    self.counts["failures"] += 1
                    LOGGER.error("Judge %s failed after %d attempts", endpoint.model, attempt + 1)
                    raise RuntimeError(f"Judge {endpoint.model} failed") from exc
                LOGGER.warning("Retrying judge %s after %s", endpoint.model, type(exc).__name__)
                time.sleep(min(0.25 * 2**attempt, 4.0))
        raise RuntimeError("Invalid retry count")

    def similarity(self, candidate: str, reference: str, question: str = "") -> float:
        self.counts["semantic_calls"] += 1
        content = json.dumps(
            {"question": question, "reference_answer": reference, "predicted_answer": candidate}, ensure_ascii=False
        )
        return self._score(self.semantic_endpoint, SEMANTIC_PROMPT, content, ("score",))

    def process(self, context: dict[str, Any], video: str) -> float:
        if self.process_endpoint is None:
            self.counts["process_calls"] += 1
            return lexical_process(context)
        content = _process_content(context, video, self.video_frames)
        if content is None:
            self.counts["frames_out_of_range"] += 1
            return 0.0
        self.counts["process_calls"] += 1
        return self._score(self.process_endpoint, None, content, RUBRIC)


def _endpoint(name: str, url: str | None, model: str) -> Endpoint:
    prefix = f"OMNISE_{name.upper()}"
    base_url = url or os.getenv(f"{prefix}_URL")
    if not base_url:
        raise ValueError(f"Set {prefix}_URL to an OpenAI-compatible base URL")
    key = os.getenv(f"{prefix}_API_KEY") or os.getenv("OPENAI_API_KEY", "")
    return Endpoint(base_url, model, key)


def build_judge(
    backend: str = "openai",
    *,
    semantic_url: str | None = None,
    process_url: str | None = None,
    semantic_model: str = SEMANTIC_MODEL,
    process_model: str = PROCESS_MODEL,
    timeout: float = 60.0,
    retries: int = 2,
    video_frames: bool = True,
    answer_metric: Metric = "f1",
    process_metric: ProcessMetric = "llm",
) -> Judge:
    """Create a judge. The `openai` backend reads the service URLs from `OMNISE_SEMANTIC_URL` and `OMNISE_PROCESS_URL`."""
    if answer_metric not in ("f1", "semantic"):
        raise ValueError("answer_metric must be f1 or semantic")
    if process_metric not in ("llm", "f1"):
        raise ValueError("process_metric must be llm or f1")
    if backend == "lexical":
        return LexicalJudge(answer_metric)
    if backend != "openai":
        raise ValueError("backend must be openai or lexical")
    if retries < 0 or timeout <= 0 or not math.isfinite(timeout):
        raise ValueError("Expected nonnegative retries and a positive finite timeout")
    return OpenAIJudge(
        _endpoint("semantic", semantic_url, semantic_model),
        _endpoint("process", process_url, process_model) if process_metric == "llm" else None,
        timeout,
        retries,
        video_frames,
        answer_metric,
        process_metric,
    )


@dataclass
class JudgeArguments:
    """Command-line arguments of the judges."""

    judge: Literal["openai", "lexical"] = field(
        default="openai", metadata={"help": "Judge backend. `lexical` scores everything with token F1."}
    )
    semantic_model: str = field(default=SEMANTIC_MODEL, metadata={"help": "Model that scores cue similarity."})
    process_model: str = field(default=PROCESS_MODEL, metadata={"help": "Model that scores cited reasoning."})
    answer_metric: Metric = field(default="f1", metadata={"help": "Metric of open-ended answers."})
    process_metric: ProcessMetric = field(default="llm", metadata={"help": "Metric of cited reasoning."})
    video_frames: bool = field(default=True, metadata={"help": "Whether the process judge sees video frames."})

    def build_judge(self) -> Judge:
        return build_judge(
            self.judge,
            semantic_model=self.semantic_model,
            process_model=self.process_model,
            video_frames=self.video_frames,
            answer_metric=self.answer_metric,
            process_metric=self.process_metric,
        )
