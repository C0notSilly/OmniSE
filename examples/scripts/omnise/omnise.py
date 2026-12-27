"""Train the SFT model with OmniSE.

Set `OMNISE_SEMANTIC_URL` and `OMNISE_PROCESS_URL` to the judge services, then run

accelerate launch --num_processes 8 examples/scripts/omnise/omnise.py \
    --model_name_or_path runs/sft --train_file runs/hard.jsonl --media_root media --output_dir runs/omnise
"""

import json
from dataclasses import dataclass, field

from datasets import load_dataset

from trl import TrlParser
from trl.experimental.omnise import JudgeArguments, OmniSEConfig, OmniSETrainer, load_model


@dataclass
class ScriptArguments:
    model_name_or_path: str = field(metadata={"help": "Model trained by sft.py."})
    train_file: list[str] = field(metadata={"help": "Records written by select_hard.py."})
    train_towers: bool = field(default=False, metadata={"help": "Whether to train the vision and audio towers."})


if __name__ == "__main__":
    parser = TrlParser((ScriptArguments, JudgeArguments, OmniSEConfig))
    script_args, judge_args, training_args = parser.parse_args_and_config()

    judge = judge_args.build_judge()
    model, processor = load_model(script_args.model_name_or_path, train_towers=script_args.train_towers)
    trainer = OmniSETrainer(
        model=model,
        judge=judge,
        args=training_args,
        train_dataset=load_dataset("json", data_files=script_args.train_file, split="train"),
        processing_class=processor,
    )
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.save_model(training_args.output_dir)
    print(f"Judge calls on process {training_args.process_index}: {json.dumps(judge.stats)}")
