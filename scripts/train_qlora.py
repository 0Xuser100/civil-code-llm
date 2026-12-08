"""QLoRA supervised fine-tuning with TRL.

    uv run --extra train python scripts/train_qlora.py --config configs/qlora_qwen2.5_3b.yaml

The dataset is in prompt-completion form, so TRL computes the loss on the
assistant answer only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig
from transformers import BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/qlora_qwen2.5_3b.yaml"))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    q = cfg["quantization"]
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=q["load_in_4bit"],
        bnb_4bit_quant_type=q["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=q["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=getattr(torch, q["bnb_4bit_compute_dtype"]),
    )
    peft_config = LoraConfig(task_type="CAUSAL_LM", bias="none", **cfg["lora"])

    data = load_dataset("json", data_files={"train": cfg["train_file"], "validation": cfg["val_file"]})

    training_args = SFTConfig(
        output_dir=cfg["output_dir"],
        model_init_kwargs={"dtype": torch.bfloat16 if cfg["training"].get("bf16") else torch.float16},
        **cfg["training"],
    )

    trainer = SFTTrainer(
        model=cfg["model_name"],
        args=training_args,
        train_dataset=data["train"],
        eval_dataset=data["validation"],
        quantization_config=quantization_config,
        peft_config=peft_config,
    )
    trainer.model.print_trainable_parameters()
    trainer.train()

    adapter_dir = Path(cfg["output_dir"]) / "final-adapter"
    trainer.save_model(str(adapter_dir))
    print(f"Adapter saved to {adapter_dir}")


if __name__ == "__main__":
    main()
