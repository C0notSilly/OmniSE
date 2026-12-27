from __future__ import annotations

from pathlib import Path
from statistics import fmean
from typing import Any

import torch
from accelerate.utils import gather_object
from datasets import Dataset
from torch import nn
from transformers import ProcessorMixin, TrainerCallback

from ...extras.profiling import profiling_context, profiling_decorator
from ...models import unwrap_model_for_generation
from ...trainer.grpo_trainer import GRPOTrainer
from .judges import Judge
from .modeling import build_inputs, leave_loss_scaling_to_trainer, move_inputs, token_logps
from .objective import Credit, Encoder, Score, Support, assign_credit, leaf_loss, plain_credit, route
from .omnise_config import OmniSEConfig
from .prompts import SYSTEM_PROMPT
from .rewards import score_answer, score_leaf, score_support
from .rollout import Leaf, generate_flat, generate_tree
from .trace import parse_trace, trace_masks


def sentence_encoder(name: str, device: str = "cpu") -> Encoder:
    """Load a frozen Sentence-BERT model as a function from texts to embeddings."""
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(name, device=device).eval().requires_grad_(False)

    def encode(texts: list[str]) -> torch.Tensor:
        return encoder.encode(texts, convert_to_tensor=True, show_progress_bar=False)

    return encode


def score_tree(leaves: list[Leaf], tokenizer: Any, record: dict[str, Any], judge: Judge) -> list[Score]:
    """Score each support branch once, then every continuation."""
    supports: dict[int, Support] = {}
    scores = []
    for leaf in leaves:
        if leaf.branch not in supports:
            evidence = tokenizer.decode(leaf.ids[: leaf.prefix_length], skip_special_tokens=True)
            supports[leaf.branch] = score_support(parse_trace(evidence), record, judge)
        process, answer, text = 0.0, 0.0, ""
        if leaf.prefix_length < len(leaf.ids):
            parsed = parse_trace(tokenizer.decode(leaf.ids, skip_special_tokens=True))
            process, answer = score_leaf(parsed, record, judge)
            text = " ".join([step.text for step in parsed.reasoning_steps] + [parsed.answer_text])
        scores.append(
            Score(
                record["sample_id"],
                leaf.branch,
                leaf.continuation,
                supports[leaf.branch],
                process,
                answer,
                record["required_signals"],
                bool(record.get("answer_letter")),
                text,
            )
        )
    return scores


class OmniSETrainer(GRPOTrainer):
    """
    Trainer for OmniSE, support-faithful optimization of audio-video reasoning.

    It keeps the sampling, batching and optimization of [`GRPOTrainer`] and replaces three steps:

    - rollout: a support tree per question instead of independent completions;
    - advantages: one per reward facet, routed to the tokens of that facet;
    - loss: the clipped objective summed over tokens, plus reward-gated anchor consistency.

    Args:
        model (`PreTrainedModel`):
            Qwen2.5-Omni thinker, see [`load_model`].
        judge ([`Judge`]):
            Scorer of evidence cues, reasoning and open-ended answers.
        args ([`OmniSEConfig`]):
            Training configuration.
        train_dataset ([`~datasets.Dataset`]):
            Records produced by `examples/scripts/omnise/prepare_data.py`.
        processing_class ([`~transformers.ProcessorMixin`]):
            Processor of the model.
        encoder (`Callable`, *optional*):
            Function from texts to embeddings, used by RAC. Defaults to `args.sentence_model`.
        callbacks (`list[TrainerCallback]`, *optional*):
            Additional callbacks.
        optimizers (`tuple`, *optional*):
            Optimizer and scheduler. Created from `args` by default.
    """

    _tag_names = ["trl", "omnise"]
    _name = "OmniSE"
    _paper = {"title": "OmniSE: Support-Faithful Optimization for Evidence-Centric Audio-Video Reasoning"}

    def __init__(
        self,
        model: nn.Module,
        judge: Judge,
        args: OmniSEConfig,
        train_dataset: Dataset,
        processing_class: ProcessorMixin,
        encoder: Encoder | None = None,
        callbacks: list[TrainerCallback] | None = None,
        optimizers: tuple[torch.optim.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None] = (None, None),
    ):
        super().__init__(
            model=model,
            reward_funcs=[],
            args=args,
            train_dataset=train_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )
        leave_loss_scaling_to_trainer(self.accelerator)
        # A sampled media token would have no features, and the forward pass would fail.
        names = ("video", "audio", "image", "vision_bos", "vision_eos", "audio_bos", "audio_eos")
        self.generation_config.suppress_tokens = [
            getattr(processing_class.tokenizer, f"{name}_token_id") for name in names
        ]
        self.judge = judge
        self.objective = args.objective
        if encoder is None and args.rac_weight:
            encoder = sentence_encoder(args.sentence_model)
        self.encoder = encoder

    def _generate_leaves(self, inputs: dict[str, Any]) -> list[Leaf]:
        args = self.args
        with (
            profiling_context(self, "transformers.generate"),
            unwrap_model_for_generation(
                self.model_wrapped,
                self.accelerator,
                gather_deepspeed3_params=args.ds3_gather_for_generation,
                generation_kwargs=self.generation_kwargs,
            ) as model,
            self.accelerator.autocast(),
        ):
            if args.plain_grpo:
                completions = generate_flat(
                    model, inputs, args.num_generations, args.max_completion_length, self.generation_config
                )
                return [Leaf(0, i, 0, ids) for i, ids in enumerate(completions)]
            return generate_tree(
                model,
                self.processing_class.tokenizer,
                inputs,
                args.num_branches,
                args.num_continuations,
                args.max_support_length,
                args.max_continuation_length,
                self.generation_config,
            )

    def _assign_credit(
        self, leaves: list[Leaf], texts: list[str], record: dict[str, Any]
    ) -> tuple[list[Credit], dict[str, float], dict[str, list[float]]]:
        """Return the credit of each leaf, the metrics of the question and the rewards to log."""
        if self.args.plain_grpo:
            answers = [score_answer(parse_trace(text), record, self.judge) for text in texts]
            return plain_credit(answers), {"rewards/answer": fmean(answers)}, {"answer": answers}

        scores = score_tree(leaves, self.processing_class.tokenizer, record, self.judge)
        credits = assign_credit(scores, self.objective, self.encoder)
        rewards = {
            name: [score.support[i] for score in scores] for i, name in enumerate(("time", "visual", "audio", "bind"))
        }
        rewards["process"] = [score.process for score in scores]
        rewards["answer"] = [score.answer for score in scores]
        metrics = {f"rewards/{name}": fmean(values) for name, values in rewards.items()}
        metrics["rac/active_branches"] = fmean(credit.anchor is not None for credit in credits)
        metrics["rac/distance"] = sum(credit.distance for credit in credits) / (
            self.args.num_branches * (self.args.num_continuations - 1)
        )
        metrics["incomplete_support"] = fmean(leaf.prefix_length == len(leaf.ids) for leaf in leaves)
        return credits, metrics, rewards

    @profiling_decorator
    def _generate_and_score_completions(self, inputs: list[dict[str, Any]]) -> dict[str, Any]:
        # The sampler repeats each question `num_generations` times in a row, so every group is one support tree.
        mode = "train" if self.model.training else "eval"
        device, group = self.accelerator.device, self.args.num_generations
        tokenizer = self.processing_class.tokenizer
        output: dict[str, Any] = {
            key: []
            for key in ("distance", "prefix_length", "completion_ids", "advantages", "old_logps", "multimodal_inputs")
        }
        for start in range(0, len(inputs), group):
            record = inputs[start]
            if len({row["sample_id"] for row in inputs[start : start + group]}) != 1:
                raise ValueError("Expected all leaves of a support tree on the same process")
            multimodal = build_inputs(
                self.processing_class,
                record,
                self.args.media_root,
                SYSTEM_PROMPT,
                self.args.max_frames,
                self.args.max_pixels,
            )
            multimodal = move_inputs(multimodal, device, self.model.dtype)
            leaves = self._generate_leaves(multimodal)
            texts = [tokenizer.decode(leaf.ids, skip_special_tokens=True) for leaf in leaves]
            scoring_record = {**record, "video": str(Path(self.args.media_root) / record["video"])}
            with profiling_context(self, "judge"):
                credits, metrics, rewards = self._assign_credit(leaves, texts, scoring_record)

            for leaf, credit in zip(leaves, credits, strict=True):
                masks = trace_masks(leaf.ids, tokenizer)
                advantages = route(credit, masks, torch.ones(len(leaf.ids)), self.objective)
                output["distance"].append(credit.distance)
                output["prefix_length"].append(leaf.prefix_length)
                output["completion_ids"].append(leaf.ids)
                output["advantages"].append(advantages.to(device))
                output["old_logps"].append(self._old_logps(multimodal, leaf.ids))
                output["multimodal_inputs"].append(multimodal)

            metrics["completions/mean_length"] = fmean(len(leaf.ids) for leaf in leaves)
            for name, value in metrics.items():
                gathered = self.accelerator.gather(torch.tensor(value, device=device, dtype=torch.float32))
                self._metrics[mode][name].append(gathered.mean().item())
            if self.log_completions:
                self._logs["prompt"].extend(gather_object([record["question"]] * group))
                self._logs["completion"].extend(gather_object(texts))
                self._logs["advantages"].extend(gather_object([credit.answer for credit in credits]))
                for name, values in rewards.items():
                    self._logs["rewards"][name].extend(gather_object(values))
        output["distance"] = torch.tensor(output["distance"])
        return output

    @torch.no_grad()
    def _old_logps(self, multimodal: dict[str, Any], ids: list[int]) -> torch.Tensor | None:
        # With a single update per rollout, the old log-probs equal those of the loss.
        if self.num_iterations == 1:
            return None
        with self.accelerator.autocast():
            return token_logps(self.model, multimodal, ids, temperature=self.temperature)

    def _compute_loss(self, model: nn.Module, inputs: dict[str, Any]) -> torch.Tensor:
        (ids,), (multimodal,) = inputs["completion_ids"], inputs["multimodal_inputs"]
        (advantages,), (old_logps,), (prefix_length,) = (
            inputs["advantages"],
            inputs["old_logps"],
            inputs["prefix_length"],
        )
        logps = token_logps(model, multimodal, ids, temperature=self.temperature)
        old_logps = logps.detach() if old_logps is None else old_logps
        loss = leaf_loss(
            logps,
            old_logps,
            advantages,
            inputs["distance"].item(),
            prefix_length,
            self.args.num_continuations,
            self.objective,
            self.args.num_branches,
        )
        ratio = (logps.detach() - old_logps).exp()
        clipped = ((ratio - 1).abs() > self.args.epsilon).float().mean()
        mode = "train" if self.model.training else "eval"
        self._metrics[mode]["clip_ratio"].append(self.accelerator.gather(clipped).mean().item())
        # The objective sums over the leaves of a question and averages over questions.
        questions = self.current_gradient_accumulation_steps / self.args.num_generations
        return loss / questions
