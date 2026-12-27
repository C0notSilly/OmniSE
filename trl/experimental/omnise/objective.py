"""Group-relative utilities, routed credit and reward-gated anchor consistency (RAC)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor


FACETS = ("time", "vis", "aud", "rel")
Support = tuple[float, float, float, float]
Encoder = Callable[[list[str]], Tensor]


@dataclass(frozen=True)
class Objective:
    """Settings of the credit assignment and the RAC regularizer."""

    temperature: float = 0.5
    clip: float = 0.2
    support_threshold: float = 2.0
    continuation_threshold: float = 0.0
    answer_weight: float = 1.0
    open_threshold: float = 0.4
    rac_weight: float = 0.05
    gate_answer: bool = False
    routed: bool = True
    factorized: bool = True
    plain_grpo: bool = False


@dataclass(frozen=True)
class Score:
    """Rewards of one leaf of the support tree."""

    sample_id: str
    branch: int
    continuation: int
    support: Support
    process: float
    answer: float
    signals: str
    multiple_choice: bool
    text: str


@dataclass(frozen=True)
class Credit:
    """Advantages of one leaf, with its distance to the RAC anchor."""

    facets: Tensor
    process: float
    answer: float
    distance: float = 0.0
    anchor: int | None = None


def support_total(scores: Support, signals: str) -> float:
    """Mean of the facets the question requires, scaled to [0, 4]."""
    active = {"V": (0, 1), "A": (0, 2), "AV": (0, 1, 2, 3)}
    indices = active[signals]
    return 4.0 * sum(scores[i] for i in indices) / len(indices)


def relative(scores: Tensor, temperature: float) -> Tensor:
    """Pairwise utility within a group, centered on the group mean."""
    if temperature <= 0:
        raise ValueError("Utility temperature must be positive")
    differences = scores[:, None] - scores[None, :]
    utility = torch.tanh(differences / (2 * temperature)).sum(1) / max(len(scores) - 1, 1)
    return utility - utility.mean(0, keepdim=True)


def anchor_distances(siblings: list[Score], cfg: Objective, encoder: Encoder | None) -> tuple[int | None, list[float]]:
    """Select the best sibling as anchor and measure the others against it.

    A branch is inactive if its support is below the threshold or if the anchor's answer is not good enough.
    """
    first = siblings[0]
    zero = [0.0] * len(siblings)
    if not cfg.rac_weight or len(siblings) < 2:
        return None, zero
    if support_total(first.support, first.signals) <= cfg.support_threshold:
        return None, zero
    quality = [x.process + cfg.answer_weight * x.answer for x in siblings]
    anchor = max(range(len(siblings)), key=quality.__getitem__)
    best = siblings[anchor]
    if (
        quality[anchor] <= cfg.continuation_threshold
        or best.answer < (1.0 if best.multiple_choice else cfg.open_threshold)
        or not best.text.strip()
    ):
        return None, zero
    if encoder is None:
        raise ValueError("Active RAC requires a sentence encoder")
    with torch.no_grad():
        vectors = encoder([x.text for x in siblings]).float().detach()
        distances = 1.0 - F.cosine_similarity(vectors, vectors[anchor].unsqueeze(0))
        distances[anchor] = 0.0
    return siblings[anchor].continuation, distances.clamp(0, 2).tolist()


def _branch_credit(siblings: list[Score], facet_adv: Tensor, cfg: Objective, encoder: Encoder | None) -> list[Credit]:
    first = siblings[0]
    if any(x.support != first.support for x in siblings):
        raise ValueError("Siblings must share support scores")
    multiplier = support_total(first.support, first.signals) / 4 if cfg.gate_answer else 1.0
    scores = torch.tensor([[s.process, s.answer * multiplier] for s in siblings], dtype=torch.float32)
    leaf_adv = relative(scores, cfg.temperature)
    anchor, distances = anchor_distances(siblings, cfg, encoder)
    return [
        Credit(facet_adv, float(proc), float(ans), distance, anchor)
        for (proc, ans), distance in zip(leaf_adv, distances, strict=True)
    ]


def assign_credit(rows: Sequence[Score], cfg: Objective, encoder: Encoder | None = None) -> list[Credit]:
    groups: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(rows):
        groups[row.sample_id][row.branch].append(i)
    credits: dict[int, Credit] = {}
    for branches in groups.values():
        ids = sorted(branches)
        support = torch.tensor([rows[branches[b][0]].support for b in ids], dtype=torch.float32)
        facets = relative(support, cfg.temperature)
        for branch, values in zip(ids, facets, strict=True):
            indices = sorted(branches[branch], key=lambda i: rows[i].continuation)
            siblings = [rows[i] for i in indices]
            if len({x.continuation for x in siblings}) != len(indices):
                raise ValueError("Repeated continuation ID within a branch")
            output = _branch_credit(siblings, values, cfg, encoder)
            credits.update(zip(indices, output, strict=True))
        if not cfg.factorized:
            idx = [i for b in ids for i in branches[b]]
            answers = torch.tensor([rows[i].answer for i in idx], dtype=torch.float32)
            for i, a in zip(idx, relative(answers, cfg.temperature), strict=True):
                credits[i] = Credit(torch.zeros(4), 0.0, float(a), credits[i].distance, credits[i].anchor)
    return [credits[i] for i in range(len(rows))]


def plain_credit(answers: Sequence[float]) -> list[Credit]:
    """GRPO baseline: one mean-centered answer reward for the whole completion."""
    mean = sum(answers) / len(answers)
    return [Credit(torch.zeros(4), 0.0, answer - mean) for answer in answers]


def route(credit: Credit, masks: dict[str, Tensor], valid: Tensor, cfg: Objective) -> Tensor:
    """Build token advantages: the answer applies to every token, the other facets to their own spans."""
    result = torch.full_like(valid, credit.answer, dtype=torch.float32)
    if not cfg.routed:
        return (result + credit.facets.sum().item() + credit.process) * valid
    for key, advantage in zip(FACETS, credit.facets.tolist(), strict=True):
        result = result + masks[key].to(result) * advantage
    return (result + masks["think"].to(result) * credit.process) * valid


def clipped_loss(logps: Tensor, old_logps: Tensor, advantages: Tensor, clip: float) -> Tensor:
    ratio = (logps.float() - old_logps.detach().float()).exp()
    adv = advantages.detach().to(ratio)
    return -torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).sum()


def rac_loss(logps: Tensor, old_logps: Tensor, prefix_length: int, distance: float) -> Tensor:
    """Policy-gradient surrogate of the embedding distance, which is not differentiable in the sampled text."""
    delta = logps[prefix_length:].float() - old_logps[prefix_length:].detach().float()
    return distance * delta.sum().clamp(-10, 10).exp()


def leaf_loss(
    logps: Tensor,
    old_logps: Tensor,
    advantages: Tensor,
    distance: float,
    prefix_length: int,
    siblings: int,
    cfg: Objective,
    branches: int = 1,
) -> Tensor:
    """Clipped policy loss of one leaf plus its share of RAC."""
    pg = clipped_loss(logps, old_logps, advantages, cfg.clip)
    if not cfg.rac_weight or not distance:
        return pg
    rac = rac_loss(logps, old_logps, prefix_length, distance)
    return pg + cfg.rac_weight * rac / (branches * (siblings - 1))
