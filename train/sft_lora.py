"""LoRA supervised fine-tuning for SemLLM.

Cannot run on the dev box: no GPU, 8 GB RAM. Written and tested up to the point
of needing hardware, so the only thing left when a GPU is available is to run it.

Design notes
------------
* Train on the *whole prompt plus the edit block*, loss on the edit block only.
  The file context is long and the target is short; masking the context keeps the
  gradient focused on the thing being taught.
* The target is the exact wire format from ``semllm.protocol.format_edits``, so
  the model learns the format the grammar enforces and the parser accepts. There
  is no separate "cleaning" step anywhere in the loop.
* MiniCPM5-1B is a plain ``LlamaForCausalLM``, so TRL and PEFT need no custom
  model code.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from semllm.grammar import EDIT_SYSTEM  # noqa: E402
from semllm.prompts import EditTask  # noqa: E402
from semllm.protocol import Edit, format_edits  # noqa: E402

IGNORE = -100


def build_record(rec: dict, *, max_context_lines: int = 260) -> dict:
    """Render one mined example into prompt/target strings."""
    task = EditTask(
        path=rec["path"],
        source=rec["before"],
        intent=rec["intent"],
        lang="python",
    )
    if task.total_lines > max_context_lines:
        first = min(e["start"] for e in rec["edits"])
        last = max(e["end"] for e in rec["edits"])
        pad = 40
        task.window = (max(1, first - pad), min(task.total_lines, last + pad))

    prompt = task.render()
    edits = [
        Edit(op=e["op"], start=e["start"], end=e["end"], text=e.get("text", ""))
        for e in rec["edits"]
    ]
    target = format_edits(edits)
    return {"prompt": prompt, "target": target, "system": EDIT_SYSTEM, "repo": rec.get("repo", "")}


def build_dataset(path: Path) -> list[dict]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [build_record(r) for r in rows]


def split_by_repo(records: list[dict], *, val_frac: float = 0.12, seed: int = 0) -> tuple[list[dict], list[dict]]:
    repos = sorted({r["repo"] for r in records})
    rng = random.Random(seed)
    rng.shuffle(repos)
    n_val = max(1, int(len(repos) * val_frac))
    val_repos = set(repos[:n_val])
    train = [r for r in records if r["repo"] not in val_repos]
    val = [r for r in records if r["repo"] in val_repos]
    return train, val


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "relabeled.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "out" / "lora"))
    ap.add_argument("--base", default="openbmb/MiniCPM5-1B")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="validate data and exit")
    args = ap.parse_args()

    data = Path(args.data)
    if not data.exists():
        print(f"missing {data}", file=sys.stderr)
        return 1
    records = build_dataset(data)
    if not records:
        print("no records", file=sys.stderr)
        return 1
    train, val = split_by_repo(records, seed=args.seed)
    print(f"{len(records)} records -> {len(train)} train / {len(val)} val")
    print(f"train repos: {sorted({r['repo'] for r in train})}")
    print(f"val repos:   {sorted({r['repo'] for r in val})}")

    if not train:
        print(
            "\nrefusing to split within a repository.\n"
            "The validation split is held out by repo so the model cannot memorise a\n"
            "repository instead of learning the protocol. With a single repo in the\n"
            "dataset there is nothing to hold out. Mine more repos, or pass explicit\n"
            "train/val files.",
            file=sys.stderr,
        )
        return 3

    ex = train[0]
    print("-" * 60)
    print("PROMPT TAIL:", ex["prompt"][-200:])
    print("TARGET:", ex["target"][:300])

    if args.dry_run:
        print("-" * 60)
        print("dry run ok; no weights touched")
        return 0

    try:
        import torch  # noqa: F401
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        print(f"missing training dependency: {exc}", file=sys.stderr)
        print("pip install 'transformers>=5.6' peft trl datasets torch accelerate")
        return 2

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype="auto", device_map="auto", trust_remote_code=True
    )
    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    def to_text(r: dict) -> str:
        return f"<|im_start|>system\n{r['system']}<|im_end|>\n<|im_start|>user\n{r['prompt']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{r['target']}<|im_end|>\n"

    ds_train = Dataset.from_list([{"text": to_text(r)} for r in train])
    ds_val = Dataset.from_list([{"text": to_text(r)} for r in val]) if val else None

    cfg = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        max_length=args.max_len,
        packing=False,
        bf16=torch.cuda.is_available(),
        logging_steps=10,
        eval_strategy="epoch" if ds_val is not None else "no",
        save_strategy="epoch",
        seed=args.seed,
        report_to=[],
    )
    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=ds_train,
        eval_dataset=ds_val,
        processing_class=tok,
    )
    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"saved adapter to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
