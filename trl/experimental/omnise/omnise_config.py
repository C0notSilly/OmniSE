import os
from dataclasses import dataclass, field

from ...trainer.grpo_config import GRPOConfig
from .objective import Objective


@dataclass
class OmniSEConfig(GRPOConfig):
    """
    Configuration class for [`OmniSETrainer`].

    It adds the parameters below to [`GRPOConfig`]. `num_generations`, `max_completion_length` and
    `gradient_accumulation_steps` are derived from them. `epsilon` is the clipping range and `num_iterations` the
    number of updates per rollout.

    Args:
        num_branches (`int`, *optional*, defaults to `4`):
            Support branches sampled per question.
        num_continuations (`int`, *optional*, defaults to `4`):
            Continuations sampled per support branch.
        max_support_length (`int`, *optional*, defaults to `768`):
            Maximum number of tokens of a support branch.
        max_continuation_length (`int`, *optional*, defaults to `512`):
            Maximum number of tokens of a continuation.
        questions_per_update (`int`, *optional*, defaults to `32`):
            Questions in one optimizer step, summed over all processes.
        utility_temperature (`float`, *optional*, defaults to `0.5`):
            Temperature of the pairwise utility.
        support_threshold (`float`, *optional*, defaults to `2.0`):
            Support reward, out of 4, that a branch must exceed for RAC to apply.
        continuation_threshold (`float`, *optional*, defaults to `0.0`):
            Value that the process reward plus the weighted answer reward of the anchor must exceed.
        answer_weight (`float`, *optional*, defaults to `1.0`):
            Weight of the answer reward when selecting the anchor.
        open_threshold (`float`, *optional*, defaults to `0.4`):
            Answer reward the anchor needs on open-ended questions. Multiple-choice answers must be correct.
        rac_weight (`float`, *optional*, defaults to `0.05`):
            Weight of reward-gated anchor consistency (RAC). `0` disables it.
        gate_answer (`bool`, *optional*, defaults to `False`):
            Whether to scale the answer reward by the support reward.
        routed (`bool`, *optional*, defaults to `True`):
            Whether to route each facet to its own tokens. If `False`, all facets apply to every token.
        factorized (`bool`, *optional*, defaults to `True`):
            Whether to use the factorized rewards. If `False`, only the answer is compared, across all leaves.
        plain_grpo (`bool`, *optional*, defaults to `False`):
            Whether to run the GRPO baseline: independent completions with a mean-centered answer reward.
        sentence_model (`str`, *optional*, defaults to `"sentence-transformers/all-MiniLM-L6-v2"`):
            Sentence-BERT model that embeds continuations for RAC.
        media_root (`str`, *optional*, defaults to `"."`):
            Directory that the video paths of the dataset are relative to.
        max_frames (`int`, *optional*, defaults to `32`):
            Maximum number of frames per video.
        max_pixels (`int`, *optional*, defaults to `100352`):
            Maximum number of pixels per frame.
    """

    num_branches: int = field(default=4, metadata={"help": "Support branches sampled per question."})
    num_continuations: int = field(default=4, metadata={"help": "Continuations sampled per support branch."})
    max_support_length: int = field(default=768, metadata={"help": "Maximum number of tokens of a support branch."})
    max_continuation_length: int = field(default=512, metadata={"help": "Maximum number of tokens of a continuation."})
    questions_per_update: int = field(
        default=32, metadata={"help": "Questions in one optimizer step, summed over all processes."}
    )
    utility_temperature: float = field(default=0.5, metadata={"help": "Temperature of the pairwise utility."})
    support_threshold: float = field(
        default=2.0, metadata={"help": "Support reward, out of 4, that a branch must exceed for RAC to apply."}
    )
    continuation_threshold: float = field(
        default=0.0, metadata={"help": "Value that the anchor's process plus weighted answer reward must exceed."}
    )
    answer_weight: float = field(
        default=1.0, metadata={"help": "Weight of the answer reward when selecting the anchor."}
    )
    open_threshold: float = field(
        default=0.4, metadata={"help": "Answer reward the anchor needs on open-ended questions."}
    )
    rac_weight: float = field(
        default=0.05, metadata={"help": "Weight of reward-gated anchor consistency. 0 disables it."}
    )
    gate_answer: bool = field(
        default=False, metadata={"help": "Whether to scale the answer reward by the support reward."}
    )
    routed: bool = field(default=True, metadata={"help": "Whether to route each facet to its own tokens."})
    factorized: bool = field(default=True, metadata={"help": "Whether to use the factorized rewards."})
    plain_grpo: bool = field(default=False, metadata={"help": "Whether to run the GRPO baseline."})
    sentence_model: str = field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        metadata={"help": "Sentence-BERT model that embeds continuations for RAC."},
    )
    media_root: str = field(default=".", metadata={"help": "Directory that video paths are relative to."})
    max_frames: int = field(default=32, metadata={"help": "Maximum number of frames per video."})
    max_pixels: int = field(default=100352, metadata={"help": "Maximum number of pixels per frame."})

    # Parameters whose default values are overridden from GRPOConfig
    per_device_train_batch_size: int = field(default=1, metadata={"help": "Completions per forward pass. Must be 1."})
    num_train_epochs: float = field(default=1, metadata={"help": "Number of epochs."})
    lr_scheduler_type: str = field(default="constant", metadata={"help": "Learning rate schedule."})
    remove_unused_columns: bool = field(default=False, metadata={"help": "Must be False: rewards use all columns."})

    def __post_init__(self):
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if min(self.num_branches, self.num_continuations) < 2:
            raise ValueError("The support tree needs at least two branches and two continuations")
        if self.per_device_train_batch_size != 1:
            raise ValueError("Use per_device_train_batch_size=1 and set questions_per_update")
        if self.questions_per_update < 1 or self.questions_per_update % world_size:
            raise ValueError(f"questions_per_update must be a positive multiple of {world_size} processes")
        if min(self.temperature, self.utility_temperature) <= 0 or self.rac_weight < 0:
            raise ValueError("Temperatures must be positive and rac_weight nonnegative")

        self.num_generations = self.num_branches * self.num_continuations
        self.max_completion_length = self.max_support_length + self.max_continuation_length
        self.gradient_accumulation_steps = self.questions_per_update // world_size * self.num_generations
        # Each rollout covers exactly one optimizer step.
        self.steps_per_generation = self.gradient_accumulation_steps
        self.generation_batch_size = None
        if self.plain_grpo:
            self.rac_weight = 0.0

        super().__post_init__()

        unsupported = {
            "use_vllm": self.use_vllm,
            "use_transformers_paged": self.use_transformers_paged,
            "use_liger_kernel": self.use_liger_kernel,
            "beta": self.beta != 0.0,
            "epsilon_high": self.epsilon_high is not None,
            "delta": self.delta is not None,
            "top_entropy_quantile": self.top_entropy_quantile != 1.0,
            "off_policy_mask_threshold": self.off_policy_mask_threshold is not None,
            "eval_strategy": self.eval_strategy != "no",
        }
        if any(unsupported.values()):
            names = ", ".join(name for name, used in unsupported.items() if used)
            raise ValueError(f"OmniSETrainer does not support: {names}")

    @property
    def objective(self) -> Objective:
        return Objective(
            temperature=self.utility_temperature,
            clip=self.epsilon,
            support_threshold=self.support_threshold,
            continuation_threshold=self.continuation_threshold,
            answer_weight=self.answer_weight,
            open_threshold=self.open_threshold,
            rac_weight=self.rac_weight,
            gate_answer=self.gate_answer,
            routed=self.routed,
            factorized=self.factorized,
        )
