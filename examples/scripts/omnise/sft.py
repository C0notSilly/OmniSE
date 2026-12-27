"""Train Qwen2.5-Omni to write evidence traces.

accelerate launch --num_processes 8 examples/scripts/omnise/sft.py \
    --model_name_or_path Qwen/Qwen2.5-Omni-7B --train_file train.jsonl --media_root media --output_dir runs/sft
"""

from dataclasses import dataclass, field

from datasets import load_dataset

from trl import SFTConfig, TrlParser
from trl.experimental.omnise import AVETCollator, AVETSFTTrainer, load_model


@dataclass
class ScriptArguments:
    model_name_or_path: str = field(metadata={"help": "Model to fine-tune."})
    train_file: list[str] = field(metadata={"help": "Records written by prepare_data.py."})
    media_root: str = field(metadata={"help": "Directory that video paths are relative to."})
    max_frames: int = field(default=64, metadata={"help": "Maximum number of frames per video."})
    max_pixels: int = field(default=100352, metadata={"help": "Maximum number of pixels per frame."})
    train_towers: bool = field(default=False, metadata={"help": "Whether to train the vision and audio towers."})


@dataclass
class TrainingConfig(SFTConfig):
    learning_rate: float = field(default=1e-5, metadata={"help": "Learning rate."})
    num_train_epochs: float = field(default=1, metadata={"help": "Number of epochs."})
    per_device_train_batch_size: int = field(default=1, metadata={"help": "Must be 1."})
    gradient_accumulation_steps: int = field(default=4, metadata={"help": "Records per process and update."})
    lr_scheduler_type: str = field(default="constant", metadata={"help": "Learning rate schedule."})


if __name__ == "__main__":
    parser = TrlParser((ScriptArguments, TrainingConfig))
    script_args, training_args = parser.parse_args_and_config()

    model, processor = load_model(script_args.model_name_or_path, train_towers=script_args.train_towers)
    dataset = load_dataset("json", data_files=script_args.train_file, split="train")
    trainer = AVETSFTTrainer(
        model=model,
        args=training_args,
        data_collator=AVETCollator(processor, script_args.media_root, script_args.max_frames, script_args.max_pixels),
        train_dataset=dataset,
        processing_class=processor,
    )
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.save_model(training_args.output_dir)
