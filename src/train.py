"""LoRA / QLoRA SFT of a Qwen model as a clinical-note judge.

Data: the ``train.jsonl`` / ``val.jsonl`` written by ``python -m src.judge_data build``
(prompt/completion chat format, so the loss covers ONLY the assistant's JSON verdict).

    python -m src.train --train_data data/judge_sft/train.jsonl --val_data data/judge_sft/val.jsonl \\
        --output_dir ./qwen-judge --model_id Qwen/Qwen3-4B-Instruct-2507

Needs a CUDA GPU. ``--check_only`` validates the data and token lengths with just a
tokenizer (no GPU, no model download beyond the tokenizer).

Notes
* Sequences are ~2-4k tokens (conversation + note + prompt). ``--max_length`` defaults to 6144;
  examples that still do not fit are DROPPED (not truncated: a truncated note would corrupt the label).
* Needs transformers>=4.51 for Qwen3 and a TRL that supports prompt-completion data with
  ``completion_only_loss`` (see requirements.txt). Not tested on a GPU in this repo yet.
"""

from __future__ import annotations

import argparse
import json
import os


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Fine-tune a Qwen judge with (Q)LoRA SFT")
    p.add_argument("--train_data", default="data/judge_sft/train.jsonl")
    p.add_argument("--val_data", default="data/judge_sft/val.jsonl")
    p.add_argument("--output_dir", default="./qwen-judge")
    p.add_argument("--model_id", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--max_length", type=int, default=6144)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=1, help="per-device; long sequences, so keep small")
    p.add_argument("--grad_accum", type=int, default=16)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--no_4bit", action="store_true", help="plain bf16 LoRA instead of QLoRA (needs more VRAM)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_train_examples", type=int, default=None)
    p.add_argument("--check_only", action="store_true", help="validate data / token lengths and exit")
    return p.parse_args(argv)


def load_pc(path: str, limit=None) -> list[dict]:
    """Load prompt/completion records, keeping only the two training columns."""
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out.append({"prompt": r["prompt"], "completion": r["completion"]})
    return out[:limit] if limit else out


def token_count(tokenizer, rec: dict) -> int:
    ids = tokenizer.apply_chat_template(rec["prompt"] + rec["completion"], tokenize=True)
    if hasattr(ids, "keys"):  # newer transformers return a BatchEncoding
        ids = ids["input_ids"]
    return len(ids)


def filter_by_length(tokenizer, records: list[dict], max_length: int, name: str) -> list[dict]:
    lens = [token_count(tokenizer, r) for r in records]
    kept = [r for r, n in zip(records, lens) if n <= max_length]
    if lens:
        srt = sorted(lens)
        print(f"[{name}] {len(records)} examples; tokens p50={srt[len(srt)//2]} p95={srt[int(len(srt)*0.95)]} "
              f"max={srt[-1]}; dropped {len(records) - len(kept)} longer than {max_length}")
    return kept


def main(argv=None):
    args = parse_args(argv)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "right"

    train = filter_by_length(tokenizer, load_pc(args.train_data, args.max_train_examples), args.max_length, "train")
    val = filter_by_length(tokenizer, load_pc(args.val_data), args.max_length, "val")
    if not train:
        raise SystemExit("No training examples left after filtering.")
    if args.check_only:
        return

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    assert torch.cuda.is_available(), "No GPU detected! Check your CUDA installation."
    print(f"Using GPU: {torch.cuda.get_device_name(0)}  "
          f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    quant = None
    if not args.no_4bit:
        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, quantization_config=quant, torch_dtype=torch.bfloat16,
        device_map="cuda", trust_remote_code=True)
    model.config.use_cache = False

    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])

    cfg = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,  # float < 1 = ratio of total steps (transformers>=5)
        bf16=True,
        optim="paged_adamw_8bit" if quant else "adamw_torch",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch" if val else "no",
        load_best_model_at_end=bool(val),
        metric_for_best_model="eval_loss" if val else None,
        save_total_limit=2,
        max_length=args.max_length,
        packing=False,
        completion_only_loss=True,   # loss only on the assistant's JSON verdict
        seed=args.seed,
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model, args=cfg,
        train_dataset=Dataset.from_list(train),
        eval_dataset=Dataset.from_list(val) if val else None,
        peft_config=lora, processing_class=tokenizer)

    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in trainer.model.parameters())
    print(f"Trainable params: {trainable:,} ({100 * trainable / total:.2f}% of {total:,})")

    trainer.train()
    trainer.save_model(args.output_dir)          # saves the LoRA adapter
    tokenizer.save_pretrained(args.output_dir)
    with open(os.path.join(args.output_dir, "train_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"Done. Adapter saved to {args.output_dir}")


if __name__ == "__main__":
    main()
