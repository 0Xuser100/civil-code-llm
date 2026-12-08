"""Merge the LoRA adapter into the base weights.

Only needed for servers without LoRA support (e.g. exporting to GGUF for
Ollama). vLLM serves the adapter directly; see serve/.

    uv run --extra train python scripts/merge_adapter.py \
        --adapter outputs/civil-code-qlora/final-adapter --out outputs/civil-code-merged
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    model = AutoPeftModelForCausalLM.from_pretrained(str(args.adapter), dtype=torch.bfloat16)
    merged = model.merge_and_unload()
    merged.save_pretrained(str(args.out), safe_serialization=True)
    AutoTokenizer.from_pretrained(str(args.adapter)).save_pretrained(str(args.out))
    print(f"Merged model written to {args.out}")


if __name__ == "__main__":
    main()
