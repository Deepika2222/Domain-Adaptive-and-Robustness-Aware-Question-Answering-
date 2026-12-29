"""
Full SQuAD 2.0 BERT-base Baseline Training & Evaluation Script.

Reuses the validated SQuAD 2.0 raw splits (data/raw/squad_v2/),
fast-tokenizer sliding-window alignment (max_length=384, doc_stride=128),
and official-style EM/F1 evaluation from src/evaluation/squad_metrics.py.

Saves required artifacts to:
  - models/bert_squad2_full/           (best checkpoint by validation loss or F1)
  - results/baseline/bert/metrics.json
  - results/baseline/bert/training_log.json
  - results/baseline/bert/validation_predictions.json
  - results/baseline/bert/training_config.json

Usage:
  # Check device, data shapes & estimated runtime without training:
  .venv/bin/python src/training/train_bert_squad2.py --dry-run

  # Launch full SQuAD 2.0 baseline training (requires user approval):
  .venv/bin/python src/training/train_bert_squad2.py --epochs 2 --batch-size 16 --lr 3e-5
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.evaluation.squad_metrics import (
    decode_example_best_span,
    evaluate_squad_predictions,
    find_best_no_answer_threshold,
)


DEFAULT_LOCAL_CKPT = "bert-base-uncased"
CANONICAL_HF_ALIAS = "google-bert/bert-base-uncased"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def detect_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def prepare_squad_features(
    df: pd.DataFrame,
    tokenizer: AutoTokenizer,
    max_length: int = 384,
    doc_stride: int = 128,
) -> Dict:
    """
    Tokenize SQuAD 2.0 examples with fast-tokenizer sliding windows and exact
    character-to-token span alignment. Preserves example_id and masked
    offset_mapping for EM/F1 span decoding.
    """
    questions = df["question"].fillna("").astype(str).str.strip().tolist()
    contexts = df["context"].fillna("").astype(str).tolist()
    ids = df["id"].astype(str).tolist()

    enc = tokenizer(
        questions,
        contexts,
        max_length=max_length,
        truncation="only_second",
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    sample_mapping = enc.pop("overflow_to_sample_mapping")
    raw_offsets = enc.pop("offset_mapping")

    cls_id = tokenizer.cls_token_id
    start_positions: List[int] = []
    end_positions: List[int] = []
    example_ids: List[str] = []
    clean_offsets: List[List[List[int]]] = []

    for feat_idx, offsets in enumerate(raw_offsets):
        sample_idx = sample_mapping[feat_idx]
        row = df.iloc[sample_idx]
        ans = row["answers"]
        texts = list(ans["text"]) if isinstance(ans, dict) else []
        starts = [int(x) for x in ans["answer_start"]] if isinstance(ans, dict) else []
        is_imp = len(texts) == 0

        seq_ids = enc.sequence_ids(feat_idx)
        cls_idx = enc["input_ids"][feat_idx].index(cls_id)

        masked = [
            [int(o[0]), int(o[1])] if (seq_ids[i] == 1 and o is not None) else [0, 0]
            for i, o in enumerate(offsets)
        ]
        clean_offsets.append(masked)
        example_ids.append(ids[sample_idx])

        ctx_pos = [i for i, sid in enumerate(seq_ids) if sid == 1]
        if is_imp or not ctx_pos:
            start_positions.append(cls_idx)
            end_positions.append(cls_idx)
            continue

        s_char = starts[0]
        e_char = s_char + len(texts[0])
        c_first, c_last = ctx_pos[0], ctx_pos[-1]

        if offsets[c_first][0] > s_char or offsets[c_last][1] < e_char:
            start_positions.append(cls_idx)
            end_positions.append(cls_idx)
            continue

        t_start = c_first
        while t_start <= c_last and offsets[t_start][1] <= s_char:
            t_start += 1
        t_end = c_last
        while t_end >= c_first and offsets[t_end][0] >= e_char:
            t_end -= 1

        if t_start > t_end:
            start_positions.append(cls_idx)
            end_positions.append(cls_idx)
        else:
            start_positions.append(t_start)
            end_positions.append(t_end)

    enc["start_positions"] = start_positions
    enc["end_positions"] = end_positions
    enc["example_id"] = example_ids
    enc["offset_mapping"] = clean_offsets
    return enc


def evaluate_model(
    model: AutoModelForQuestionAnswering,
    val_features: Dict,
    val_df: pd.DataFrame,
    device: torch.device,
    batch_size: int = 16,
    n_best_size: int = 20,
    max_answer_length: int = 30,
    tune_threshold: bool = True,
) -> Tuple[float, Dict, Dict[str, str], Dict[str, float]]:
    """Compute validation loss + full SQuAD 2.0 EM/F1 metrics across all windows."""
    val_ds = TensorDataset(
        torch.tensor(val_features["input_ids"], dtype=torch.long),
        torch.tensor(val_features["attention_mask"], dtype=torch.long),
        torch.tensor(val_features["token_type_ids"], dtype=torch.long),
        torch.tensor(val_features["start_positions"], dtype=torch.long),
        torch.tensor(val_features["end_positions"], dtype=torch.long),
    )
    loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model.eval()
    total_loss = 0.0
    grouped_windows: Dict[str, List[Dict]] = defaultdict(list)
    feat_cursor = 0

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            input_ids, attention_mask, token_type_ids, s_pos, e_pos = [x.to(device) for x in batch]
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                start_positions=s_pos,
                end_positions=e_pos,
            )
            total_loss += float(outputs.loss.item())
            s_logits = outputs.start_logits.detach().cpu().numpy()
            e_logits = outputs.end_logits.detach().cpu().numpy()

            bsz = s_logits.shape[0]
            for i in range(bsz):
                idx = feat_cursor + i
                ex_id = val_features["example_id"][idx]
                grouped_windows[ex_id].append({
                    "start_logits": s_logits[i],
                    "end_logits": e_logits[i],
                    "offset_mapping": val_features["offset_mapping"][idx],
                })
            feat_cursor += bsz

    avg_val_loss = total_loss / len(loader)
    ctx_map = dict(zip(val_df["id"].astype(str), val_df["context"].astype(str)))
    references = [
        {"id": str(r.id), "answers": {"text": list(r.answers["text"]), "answer_start": [int(x) for x in r.answers["answer_start"]]}}
        for r in val_df.itertuples(index=False)
    ]

    raw_preds: Dict[str, str] = {}
    null_diffs: Dict[str, float] = {}
    for ref in references:
        qid = ref["id"]
        dec = decode_example_best_span(
            grouped_windows[qid],
            context=ctx_map[qid],
            n_best_size=n_best_size,
            max_answer_length=max_answer_length,
        )
        raw_preds[qid] = dec["best_non_null_text"]
        null_diffs[qid] = dec["null_score_diff"]

    if tune_threshold:
        best_thr, metrics = find_best_no_answer_threshold(
            references, raw_preds, null_diffs, metric="overall_f1"
        )
        metrics["no_answer_threshold_zero"] = evaluate_squad_predictions(
            references, raw_preds, no_answer_threshold=0.0, null_score_diffs=null_diffs
        )
    else:
        best_thr = 0.0
        metrics = evaluate_squad_predictions(
            references, raw_preds, no_answer_threshold=0.0, null_score_diffs=null_diffs
        )

    effective_preds = {
        qid: ("" if null_diffs[qid] > best_thr else raw_preds[qid])
        for qid in raw_preds
    }
    return avg_val_loss, metrics, effective_preds, null_diffs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train BERT-base SQuAD 2.0 baseline.")
    p.add_argument("--model-name", default=DEFAULT_LOCAL_CKPT, help="Local/HF checkpoint (alias: google-bert/bert-base-uncased)")
    p.add_argument("--train-parquet", default=str(PROJECT_ROOT / "data/raw/squad_v2/train/0000.parquet"))
    p.add_argument("--val-parquet", default=str(PROJECT_ROOT / "data/raw/squad_v2/validation/0000.parquet"))
    p.add_argument("--output-model-dir", default=str(PROJECT_ROOT / "models/bert_squad2_full"))
    p.add_argument("--results-dir", default=str(PROJECT_ROOT / "results/baseline/bert"))
    p.add_argument("--max-length", type=int, default=384)
    p.add_argument("--doc-stride", type=int, default=128)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Inspect data/device/memory and benchmark 5 steps without full training.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = detect_device(args.device)

    train_df = pd.read_parquet(args.train_parquet)
    val_df = pd.read_parquet(args.val_parquet)

    print(f"Device: {device} | Seed: {args.seed}")
    print(f"Model: {args.model_name} (canonical HF alias: {CANONICAL_HF_ALIAS})")
    print(f"Train rows: {len(train_df):,} | Val rows: {len(val_df):,}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name, use_fast=True, local_files_only=args.local_files_only
    )
    assert tokenizer.is_fast, "Fast tokenizer required for offset mappings."

    if args.dry_run:
        # Micro-benchmark on 5 batches of real data
        sample_df = train_df.head(args.batch_size * 5)
        t0 = time.time()
        sample_feats = prepare_squad_features(sample_df, tokenizer, args.max_length, args.doc_stride)
        tok_time = time.time() - t0
        model = AutoModelForQuestionAnswering.from_pretrained(
            args.model_name, local_files_only=args.local_files_only
        ).to(device)
        opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        ds = TensorDataset(
            torch.tensor(sample_feats["input_ids"], dtype=torch.long),
            torch.tensor(sample_feats["attention_mask"], dtype=torch.long),
            torch.tensor(sample_feats["token_type_ids"], dtype=torch.long),
            torch.tensor(sample_feats["start_positions"], dtype=torch.long),
            torch.tensor(sample_feats["end_positions"], dtype=torch.long),
        )
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
        model.train()
        step_times = []
        for i, batch in enumerate(loader):
            if i >= 5:
                break
            ts = time.time()
            input_ids, mask, tti, sp, ep = [x.to(device) for x in batch]
            opt.zero_grad()
            loss = model(input_ids=input_ids, attention_mask=mask, token_type_ids=tti, start_positions=sp, end_positions=ep).loss
            loss.backward()
            opt.step()
            if device.type == "mps":
                torch.mps.synchronize()
            step_times.append(time.time() - ts)
        avg_step = float(np.mean(step_times[1:])) if len(step_times) > 1 else float(step_times[0])
        est_train_feats = int(len(train_df) * 1.012)
        steps_per_epoch = est_train_feats / args.batch_size
        est_epoch_min = (steps_per_epoch * avg_step) / 60.0
        print(f"[DRY RUN] Avg step time ({device}, bs={args.batch_size}): {avg_step:.3f}s")
        print(f"[DRY RUN] Est. features/epoch: ~{est_train_feats:,} | steps/epoch: ~{steps_per_epoch:.0f}")
        print(f"[DRY RUN] Est. train time/epoch on {device}: ~{est_epoch_min:.1f} min | {args.epochs} epochs: ~{est_epoch_min * args.epochs:.1f} min")
        return

    out_model_dir = Path(args.output_model_dir)
    res_dir = Path(args.results_dir)
    out_model_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    print("Tokenizing training & validation splits...")
    train_feats = prepare_squad_features(train_df, tokenizer, args.max_length, args.doc_stride)
    val_feats = prepare_squad_features(val_df, tokenizer, args.max_length, args.doc_stride)
    print(f"Train features: {len(train_feats['input_ids']):,} | Val features: {len(val_feats['input_ids']):,}")

    train_ds = TensorDataset(
        torch.tensor(train_feats["input_ids"], dtype=torch.long),
        torch.tensor(train_feats["attention_mask"], dtype=torch.long),
        torch.tensor(train_feats["token_type_ids"], dtype=torch.long),
        torch.tensor(train_feats["start_positions"], dtype=torch.long),
        torch.tensor(train_feats["end_positions"], dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    model = AutoModelForQuestionAnswering.from_pretrained(
        args.model_name, local_files_only=args.local_files_only
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_opt_steps = max(1, (len(train_loader) * args.epochs) // args.grad_accum_steps)
    warmup_steps = int(args.warmup_ratio * total_opt_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    training_config = {
        "model_checkpoint": CANONICAL_HF_ALIAS,
        "local_checkpoint_used": args.model_name,
        "dataset": "SQuAD 2.0",
        "train_split_size": len(train_df),
        "train_feature_count": len(train_feats["input_ids"]),
        "validation_split_size": len(val_df),
        "validation_feature_count": len(val_feats["input_ids"]),
        "max_length": args.max_length,
        "doc_stride": args.doc_stride,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "warmup_steps": warmup_steps,
        "total_optimizer_steps": total_opt_steps,
        "max_grad_norm": args.max_grad_norm,
        "seed": args.seed,
        "device": str(device),
        "model_selection_criterion": "highest validation overall_f1 (tie-break: lowest val_loss)",
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(res_dir / "training_config.json", "w", encoding="utf-8") as f:
        json.dump(training_config, f, indent=2)

    training_log: List[Dict] = []
    best_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_metrics = None
    best_preds = None
    best_diffs = None

    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        ep_start = time.time()
        model.train()
        total_train_loss = 0.0
        optimizer.zero_grad()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for step, batch in enumerate(pbar, start=1):
            input_ids, mask, tti, sp, ep = [x.to(device) for x in batch]
            outputs = model(
                input_ids=input_ids,
                attention_mask=mask,
                token_type_ids=tti,
                start_positions=sp,
                end_positions=ep,
            )
            loss = outputs.loss / args.grad_accum_steps
            loss.backward()
            total_train_loss += float(outputs.loss.item())

            if step % args.grad_accum_steps == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            pbar.set_postfix(loss=f"{outputs.loss.item():.4f}")

        avg_train_loss = total_train_loss / len(train_loader)
        val_loss, val_metrics, val_preds, val_diffs = evaluate_model(
            model, val_feats, val_df, device, batch_size=args.eval_batch_size, tune_threshold=True
        )
        ep_sec = time.time() - ep_start

        entry = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 6),
            "val_loss": round(val_loss, 6),
            "overall_em": val_metrics["overall_em"],
            "overall_f1": val_metrics["overall_f1"],
            "answerable_em": val_metrics["answerable_em"],
            "answerable_f1": val_metrics["answerable_f1"],
            "unanswerable_em": val_metrics["unanswerable_em"],
            "unanswerable_accuracy": val_metrics["unanswerable_accuracy"],
            "no_answer_threshold": val_metrics["no_answer_threshold"],
            "epoch_duration_seconds": round(ep_sec, 2),
        }
        training_log.append(entry)
        print(
            f"Epoch {epoch}: train_loss={avg_train_loss:.4f} val_loss={val_loss:.4f} "
            f"EM={val_metrics['overall_em']:.2f} F1={val_metrics['overall_f1']:.2f} "
            f"HasAns_F1={val_metrics['answerable_f1']:.2f} NoAns_Acc={val_metrics['unanswerable_accuracy']:.2f} "
            f"({ep_sec/60:.1f} min)"
        )

        is_better = (val_metrics["overall_f1"] > best_f1) or (
            val_metrics["overall_f1"] == best_f1 and val_loss < best_val_loss
        )
        if is_better:
            best_f1 = val_metrics["overall_f1"]
            best_val_loss = val_loss
            best_epoch = epoch
            best_metrics = val_metrics
            best_preds = val_preds
            best_diffs = val_diffs
            model.save_pretrained(out_model_dir)
            tokenizer.save_pretrained(out_model_dir)
            print(f"  -> Saved new best checkpoint to {out_model_dir}")

        with open(res_dir / "training_log.json", "w", encoding="utf-8") as f:
            json.dump(training_log, f, indent=2)

    total_sec = time.time() - t_start
    final_metrics = {
        "model_checkpoint": CANONICAL_HF_ALIAS,
        "local_checkpoint_used": args.model_name,
        "dataset_name": "SQuAD 2.0",
        "training_split_size": len(train_df),
        "validation_split_size": len(val_df),
        "random_seed": args.seed,
        "epoch_count": args.epochs,
        "best_epoch": best_epoch,
        "best_validation_loss": round(best_val_loss, 6),
        "overall_em": best_metrics["overall_em"],
        "overall_f1": best_metrics["overall_f1"],
        "answerable_em": best_metrics["answerable_em"],
        "answerable_f1": best_metrics["answerable_f1"],
        "unanswerable_em": best_metrics["unanswerable_em"],
        "unanswerable_accuracy": best_metrics["unanswerable_accuracy"],
        "no_answer_threshold": best_metrics["no_answer_threshold"],
        "threshold_zero_reference": best_metrics.get("no_answer_threshold_zero"),
        "training_duration_seconds": round(total_sec, 2),
        "training_duration_human": f"{total_sec / 60:.2f} minutes",
        "hardware_device": str(device),
        "checkpoint_path": str(out_model_dir),
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(res_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)
    with open(res_dir / "validation_predictions.json", "w", encoding="utf-8") as f:
        json.dump({"threshold": best_metrics["no_answer_threshold"], "predictions": best_preds, "null_score_diffs": best_diffs}, f, indent=2)

    print(f"\nCompleted in {total_sec/60:.2f} min. Metrics saved to {res_dir / 'metrics.json'}.")


if __name__ == "__main__":
    main()
