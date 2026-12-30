"""
Memory-efficient, resumable SQuAD 2.0 baseline trainer backed by .npz shards.

Designed for Google Colab T4 GPUs (16 GB VRAM, ~12.7 GB system RAM) as well as
local debugging. Streams one training shard at a time so the full tokenized
dataset never lives in RAM at once.

Supports:
  - FacebookAI/roberta-base  (explicitly omits token_type_ids)
  - microsoft/deberta-base   (passes token_type_ids if present in shards)
  - google-bert/bert-base-uncased / bert-base-uncased

Saves under --results-dir:
  - checkpoint/                    (best model + tokenizer by validation overall_f1)
  - resume_state.pt                (atomic periodic resume checkpoint)
  - training_config.json
  - training_log.json
  - validation_predictions.json
  - metrics.json

Usage (dry run before full training):
  python src/training/train_squad2_sharded.py \
      --model-name FacebookAI/roberta-base \
      --train-shards-dir data/processed/squad2/shards/roberta/train \
      --val-shards-dir data/processed/squad2/shards/roberta/validation \
      --val-parquet data/raw/squad_v2/validation/0000.parquet \
      --results-dir results/baseline/roberta \
      --dry-run

Usage (full Colab T4 training with fp16 and resume):
  python src/training/train_squad2_sharded.py \
      --model-name FacebookAI/roberta-base \
      --train-shards-dir data/processed/squad2/shards/roberta/train \
      --val-shards-dir data/processed/squad2/shards/roberta/validation \
      --val-parquet data/raw/squad_v2/validation/0000.parquet \
      --results-dir results/baseline/roberta \
      --epochs 2 --batch-size 16 --eval-batch-size 32 --lr 3e-5 --resume
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import psutil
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


def get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def get_gpu_mem_info(device: torch.device) -> Dict[str, Optional[float]]:
    if device.type != "cuda" or not torch.cuda.is_available():
        return {"device_name": str(device), "total_gb": None, "allocated_gb": None, "reserved_gb": None, "free_gb": None}
    props = torch.cuda.get_device_properties(device)
    total = props.total_memory / (1024**3)
    alloc = torch.cuda.memory_allocated(device) / (1024**3)
    resv = torch.cuda.memory_reserved(device) / (1024**3)
    return {
        "device_name": props.name,
        "total_gb": round(total, 2),
        "allocated_gb": round(alloc, 2),
        "reserved_gb": round(resv, 2),
        "free_gb": round(total - resv, 2),
    }


def estimate_vram_gb(num_params: int, batch_size: int, seq_len: int, fp16: bool) -> Dict[str, float]:
    """Conservative VRAM estimate for AdamW fine-tuning of a base transformer."""
    bytes_per_param = 2 if fp16 else 4
    weights_gb = (num_params * bytes_per_param) / (1024**3)
    grads_gb = (num_params * 4) / (1024**3)  # fp32 master grads
    optim_gb = (num_params * 8) / (1024**3)  # AdamW m + v in fp32
    master_weights_gb = (num_params * 4) / (1024**3) if fp16 else 0.0
    # Rough activation heuristic for 12-layer hidden=768 BERT/RoBERTa/DeBERTa-base
    act_factor = 0.00018 if fp16 else 0.00034
    activations_gb = batch_size * seq_len * act_factor
    total_gb = weights_gb + master_weights_gb + grads_gb + optim_gb + activations_gb
    return {
        "weights_gb": round(weights_gb, 2),
        "master_weights_gb": round(master_weights_gb, 2),
        "grads_gb": round(grads_gb, 2),
        "optimizer_gb": round(optim_gb, 2),
        "est_activations_gb": round(activations_gb, 2),
        "est_total_vram_gb": round(total_gb, 2),
    }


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


def load_shard_manifest(shards_dir: Path) -> Dict:
    manifest_path = shards_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Shard manifest not found: {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def list_shards(shards_dir: Path, manifest: Dict) -> List[Path]:
    names = sorted(manifest["completed_shards"].keys())
    paths = [shards_dir / n for n in names]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing shard files in {shards_dir}: {missing[:5]}")
    return paths


def load_shard_dataset(shard_path: Path, use_token_type_ids: bool) -> Tuple[TensorDataset, Optional[np.ndarray], Optional[np.ndarray]]:
    """Load one .npz shard into a TensorDataset (plus optional offsets/example_id for validation)."""
    with np.load(shard_path, allow_pickle=True) as z:
        input_ids = torch.from_numpy(z["input_ids"].astype(np.int64, copy=False))
        attention_mask = torch.from_numpy(z["attention_mask"].astype(np.int64, copy=False))
        start_positions = torch.from_numpy(z["start_positions"].astype(np.int64, copy=False))
        end_positions = torch.from_numpy(z["end_positions"].astype(np.int64, copy=False))

        if use_token_type_ids:
            if "token_type_ids" not in z.files:
                raise KeyError(f"Shard {shard_path} missing required 'token_type_ids'.")
            token_type_ids = torch.from_numpy(z["token_type_ids"].astype(np.int64, copy=False))
            ds = TensorDataset(input_ids, attention_mask, token_type_ids, start_positions, end_positions)
        else:
            ds = TensorDataset(input_ids, attention_mask, start_positions, end_positions)

        offsets = np.array(z["offset_mapping"], copy=True) if "offset_mapping" in z.files else None
        ex_ids = np.array(z["example_id"], copy=True) if "example_id" in z.files else None
    return ds, offsets, ex_ids


def forward_qa_batch(
    model: AutoModelForQuestionAnswering,
    batch: Tuple[torch.Tensor, ...],
    device: torch.device,
    use_token_type_ids: bool,
):
    """Run one QA batch with strict model-specific inputs (no token_type_ids for RoBERTa)."""
    if use_token_type_ids:
        input_ids, attention_mask, token_type_ids, start_positions, end_positions = [x.to(device, non_blocking=True) for x in batch]
        return model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            start_positions=start_positions,
            end_positions=end_positions,
        )
    input_ids, attention_mask, start_positions, end_positions = [x.to(device, non_blocking=True) for x in batch]
    return model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        start_positions=start_positions,
        end_positions=end_positions,
    )


def evaluate_sharded(
    model: AutoModelForQuestionAnswering,
    val_shards: List[Path],
    val_df: pd.DataFrame,
    device: torch.device,
    use_token_type_ids: bool,
    batch_size: int = 32,
    use_fp16: bool = False,
    n_best_size: int = 20,
    max_answer_length: int = 30,
    tune_threshold: bool = True,
) -> Tuple[float, Dict, Dict[str, str], Dict[str, float]]:
    """Evaluate across validation shards one shard at a time using shared squad_metrics."""
    model.eval()
    total_loss = 0.0
    total_batches = 0
    grouped_windows: Dict[str, List[Dict]] = defaultdict(list)

    with torch.no_grad():
        for shard_path in val_shards:
            ds, offsets, ex_ids = load_shard_dataset(shard_path, use_token_type_ids)
            if offsets is None or ex_ids is None:
                raise KeyError(f"Validation shard {shard_path} must contain offset_mapping and example_id.")
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False, pin_memory=(device.type == "cuda"))
            cursor = 0
            for batch in loader:
                if use_fp16 and device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        outputs = forward_qa_batch(model, batch, device, use_token_type_ids)
                else:
                    outputs = forward_qa_batch(model, batch, device, use_token_type_ids)
                total_loss += float(outputs.loss.item())
                total_batches += 1
                s_logits = outputs.start_logits.detach().float().cpu().numpy()
                e_logits = outputs.end_logits.detach().float().cpu().numpy()
                bsz = s_logits.shape[0]
                for i in range(bsz):
                    idx = cursor + i
                    qid = str(ex_ids[idx])
                    grouped_windows[qid].append({
                        "start_logits": s_logits[i],
                        "end_logits": e_logits[i],
                        "offset_mapping": offsets[idx],
                    })
                cursor += bsz
            del ds, loader, offsets, ex_ids
            gc.collect()

    avg_val_loss = total_loss / max(1, total_batches)
    ctx_map = dict(zip(val_df["id"].astype(str), val_df["context"].astype(str)))
    references = [
        {
            "id": str(r.id),
            "answers": {
                "text": list(r.answers["text"]),
                "answer_start": [int(x) for x in r.answers["answer_start"]],
            },
        }
        for r in val_df.itertuples(index=False)
    ]

    raw_preds: Dict[str, str] = {}
    null_diffs: Dict[str, float] = {}
    for ref in references:
        qid = ref["id"]
        if qid not in grouped_windows:
            raise ValueError(f"Validation example id={qid} missing from validation shards.")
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


def save_resume_state(
    path: Path,
    model: AutoModelForQuestionAnswering,
    optimizer: AdamW,
    scheduler,
    scaler: Optional[torch.amp.GradScaler],
    epoch: int,
    next_shard_idx: int,
    global_step: int,
    best_f1: float,
    best_val_loss: float,
    best_epoch: int,
    training_log: List[Dict],
) -> None:
    tmp = path.with_suffix(".pt.tmp")
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "next_shard_idx": next_shard_idx,
        "global_step": global_step,
        "best_f1": best_f1,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "training_log": training_log,
        "py_random_state": random.getstate(),
        "np_random_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    torch.save(state, tmp)
    tmp.replace(path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sharded, resumable SQuAD 2.0 QA trainer.")
    p.add_argument("--model-name", required=True, help="e.g. FacebookAI/roberta-base or microsoft/deberta-base")
    p.add_argument("--train-shards-dir", required=True)
    p.add_argument("--val-shards-dir", required=True)
    p.add_argument("--val-parquet", default=str(PROJECT_ROOT / "data/raw/squad_v2/validation/0000.parquet"))
    p.add_argument("--results-dir", required=True, help="e.g. results/baseline/roberta")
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
    p.add_argument("--no-fp16", action="store_true", help="Disable CUDA fp16 mixed precision.")
    p.add_argument("--save-every-shards", type=int, default=5, help="Save resume_state.pt every N shards.")
    p.add_argument("--resume", action="store_true", help="Resume from results-dir/resume_state.pt if present.")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Benchmark a few steps and report RAM/VRAM without full training.")
    p.add_argument("--dry-run-steps", type=int, default=3)
    p.add_argument("--max-train-shards", type=int, default=None, help="Optional cap for smoke testing.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = detect_device(args.device)
    use_fp16 = (device.type == "cuda") and (not args.no_fp16)

    train_dir = Path(args.train_shards_dir)
    val_dir = Path(args.val_shards_dir)
    res_dir = Path(args.results_dir)
    ckpt_dir = res_dir / "checkpoint"
    resume_path = res_dir / "resume_state.pt"

    train_manifest = load_shard_manifest(train_dir)
    val_manifest = load_shard_manifest(val_dir)
    train_shards = list_shards(train_dir, train_manifest)
    val_shards = list_shards(val_dir, val_manifest)
    if args.max_train_shards is not None:
        train_shards = train_shards[: args.max_train_shards]

    use_tti = bool(train_manifest["config"]["use_token_type_ids"])
    if "roberta" in args.model_name.lower() and use_tti:
        raise ValueError("RoBERTa shards must have use_token_type_ids=False.")
    if bool(val_manifest["config"]["use_token_type_ids"]) != use_tti:
        raise ValueError("Train and validation shards disagree on use_token_type_ids.")

    seq_len = int(train_manifest["config"]["max_length"])
    total_train_feats = sum(
        int(train_manifest["completed_shards"][p.name]["stats"]["features"]) for p in train_shards
    )
    total_val_feats = int(val_manifest["totals"]["features"])
    steps_per_epoch = sum(
        math.ceil(int(train_manifest["completed_shards"][p.name]["stats"]["features"]) / args.batch_size)
        for p in train_shards
    )
    total_opt_steps = max(1, (steps_per_epoch * args.epochs) // args.grad_accum_steps)
    warmup_steps = int(args.warmup_ratio * total_opt_steps)

    print(f"Model: {args.model_name} | Device: {device} | fp16: {use_fp16} | token_type_ids: {use_tti}")
    print(f"Train shards: {len(train_shards)} ({total_train_feats:,} feats) | Val shards: {len(val_shards)} ({total_val_feats:,} feats)")
    print(f"Steps/epoch: {steps_per_epoch:,} | Total opt steps: {total_opt_steps:,} | Warmup steps: {warmup_steps:,}")

    gpu_info = get_gpu_mem_info(device)
    print(f"GPU info: {gpu_info}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name, use_fast=True, local_files_only=args.local_files_only
    )
    model = AutoModelForQuestionAnswering.from_pretrained(
        args.model_name, local_files_only=args.local_files_only
    ).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    vram_est = estimate_vram_gb(num_params, args.batch_size, seq_len, use_fp16)
    print(f"Parameters: {num_params:,} | Est. VRAM (bs={args.batch_size}, seq={seq_len}, fp16={use_fp16}): {vram_est}")

    if args.dry_run:
        opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scaler = torch.amp.GradScaler("cuda") if use_fp16 else None
        ds, _, _ = load_shard_dataset(train_shards[0], use_tti)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
        model.train()
        step_times = []
        losses = []
        rss_before = get_rss_mb()
        for i, batch in enumerate(loader):
            if i >= args.dry_run_steps:
                break
            ts = time.time()
            opt.zero_grad()
            if use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = forward_qa_batch(model, batch, device, use_tti)
                scaler.scale(out.loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                out = forward_qa_batch(model, batch, device, use_tti)
                out.loss.backward()
                opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            elif device.type == "mps":
                torch.mps.synchronize()
            step_times.append(time.time() - ts)
            losses.append(round(float(out.loss.item()), 4))
        rss_after = get_rss_mb()
        avg_step = float(np.mean(step_times[1:])) if len(step_times) > 1 else float(step_times[0])
        est_epoch_min = (steps_per_epoch * avg_step) / 60.0
        print(
            f"[DRY RUN] steps={len(step_times)} | losses={losses} | avg_step={avg_step:.3f}s | "
            f"est_epoch={est_epoch_min:.1f} min | est_total={est_epoch_min * args.epochs:.1f} min"
        )
        print(f"[DRY RUN] RSS before={rss_before:.1f}MB -> after={rss_after:.1f}MB")
        print(f"[DRY RUN] GPU after={get_gpu_mem_info(device)}")
        print("[DRY RUN] Passed. No full training launched and no checkpoint written.")
        return

    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    val_df = pd.read_parquet(args.val_parquet)
    if args.max_train_shards is not None:
        # Filter val_df only if val shards are a strict subset (smoke test)
        val_ids = set()
        for sp in val_shards:
            with np.load(sp, allow_pickle=True) as z:
                val_ids.update(str(x) for x in z["example_id"])
        val_df = val_df[val_df["id"].astype(str).isin(val_ids)].reset_index(drop=True)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)
    scaler = torch.amp.GradScaler("cuda") if use_fp16 else None

    start_epoch = 1
    start_shard_idx = 0
    global_step = 0
    best_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    training_log: List[Dict] = []

    if args.resume and resume_path.exists():
        print(f"Resuming from {resume_path}...")
        state = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        if scaler is not None and state.get("scaler_state_dict") is not None:
            scaler.load_state_dict(state["scaler_state_dict"])
        start_epoch = int(state["epoch"])
        start_shard_idx = int(state["next_shard_idx"])
        global_step = int(state["global_step"])
        best_f1 = float(state["best_f1"])
        best_val_loss = float(state["best_val_loss"])
        best_epoch = int(state["best_epoch"])
        training_log = list(state["training_log"])
        random.setstate(state["py_random_state"])
        np.random.set_state(state["np_random_state"])
        torch.set_rng_state(state["torch_rng_state"].cpu())
        print(f"  Resumed at epoch={start_epoch}, next_shard_idx={start_shard_idx}, best_f1={best_f1:.2f}")

    training_config = {
        "model_checkpoint": args.model_name,
        "dataset": "SQuAD 2.0",
        "train_shards_dir": str(train_dir),
        "val_shards_dir": str(val_dir),
        "train_shard_count": len(train_shards),
        "train_feature_count": total_train_feats,
        "validation_split_size": len(val_df),
        "validation_feature_count": total_val_feats,
        "use_token_type_ids": use_tti,
        "max_length": seq_len,
        "doc_stride": int(train_manifest["config"]["doc_stride"]),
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
        "fp16": use_fp16,
        "seed": args.seed,
        "device": str(device),
        "gpu_info": gpu_info,
        "vram_estimate": vram_est,
        "parameter_count": num_params,
        "model_selection_criterion": "highest validation overall_f1 (tie-break: lowest val_loss)",
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(res_dir / "training_config.json", "w", encoding="utf-8") as f:
        json.dump(training_config, f, indent=2)

    best_metrics = None
    best_preds = None
    best_diffs = None
    t_start = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        ep_start = time.time()
        model.train()
        total_train_loss = 0.0
        total_train_batches = 0
        optimizer.zero_grad()

        shard_order = list(range(len(train_shards)))
        rng_ep = random.Random(args.seed + epoch)
        rng_ep.shuffle(shard_order)

        first_idx = start_shard_idx if epoch == start_epoch else 0
        for pos in range(first_idx, len(shard_order)):
            s_idx = shard_order[pos]
            shard_path = train_shards[s_idx]
            ds, _, _ = load_shard_dataset(shard_path, use_tti)
            loader = DataLoader(
                ds, batch_size=args.batch_size, shuffle=True, pin_memory=(device.type == "cuda")
            )
            pbar = tqdm(loader, desc=f"Ep {epoch}/{args.epochs} Shard {pos + 1}/{len(shard_order)}", leave=False)
            for step_in_shard, batch in enumerate(pbar, start=1):
                if use_fp16:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        outputs = forward_qa_batch(model, batch, device, use_tti)
                        loss = outputs.loss / args.grad_accum_steps
                    scaler.scale(loss).backward()
                else:
                    outputs = forward_qa_batch(model, batch, device, use_tti)
                    loss = outputs.loss / args.grad_accum_steps
                    loss.backward()

                raw_loss = float(outputs.loss.item())
                total_train_loss += raw_loss
                total_train_batches += 1

                if total_train_batches % args.grad_accum_steps == 0:
                    if use_fp16:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                        optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                pbar.set_postfix(loss=f"{raw_loss:.4f}")

            del ds, loader
            gc.collect()

            if args.save_every_shards > 0 and (pos + 1) % args.save_every_shards == 0 and (pos + 1) < len(shard_order):
                save_resume_state(
                    resume_path, model, optimizer, scheduler, scaler,
                    epoch=epoch, next_shard_idx=pos + 1, global_step=global_step,
                    best_f1=best_f1, best_val_loss=best_val_loss, best_epoch=best_epoch,
                    training_log=training_log,
                )

        avg_train_loss = total_train_loss / max(1, total_train_batches)
        val_loss, val_metrics, val_preds, val_diffs = evaluate_sharded(
            model, val_shards, val_df, device, use_tti,
            batch_size=args.eval_batch_size, use_fp16=use_fp16, tune_threshold=True,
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
            "rss_mb": round(get_rss_mb(), 2),
        }
        training_log.append(entry)
        print(
            f"Epoch {epoch}: train_loss={avg_train_loss:.4f} val_loss={val_loss:.4f} "
            f"EM={val_metrics['overall_em']:.2f} F1={val_metrics['overall_f1']:.2f} "
            f"HasAns_F1={val_metrics['answerable_f1']:.2f} NoAns_Acc={val_metrics['unanswerable_accuracy']:.2f} "
            f"({ep_sec / 60:.1f} min)"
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
            model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)
            print(f"  -> Saved new best checkpoint to {ckpt_dir}")

        with open(res_dir / "training_log.json", "w", encoding="utf-8") as f:
            json.dump(training_log, f, indent=2)

        start_shard_idx = 0
        save_resume_state(
            resume_path, model, optimizer, scheduler, scaler,
            epoch=epoch + 1, next_shard_idx=0, global_step=global_step,
            best_f1=best_f1, best_val_loss=best_val_loss, best_epoch=best_epoch,
            training_log=training_log,
        )

    total_sec = time.time() - t_start
    if best_metrics is not None:
        final_metrics = {
            "model_checkpoint": args.model_name,
            "dataset_name": "SQuAD 2.0",
            "training_split_size": int(train_manifest["totals"]["examples"]),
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
            "fp16": use_fp16,
            "checkpoint_path": str(ckpt_dir),
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        with open(res_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(final_metrics, f, indent=2)
        with open(res_dir / "validation_predictions.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "threshold": best_metrics["no_answer_threshold"],
                    "predictions": best_preds,
                    "null_score_diffs": best_diffs,
                },
                f,
                indent=2,
            )
        print(f"\nCompleted in {total_sec / 60:.2f} min. Metrics saved to {res_dir / 'metrics.json'}.")


if __name__ == "__main__":
    main()
