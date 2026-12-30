"""
Memory-efficient, resumable, chunked SQuAD 2.0 tokenization into disk-backed shards.

Supports model-specific fast tokenizers:
  - FacebookAI/roberta-base (NO token_type_ids)
  - microsoft/deberta-base
  - google-bert/bert-base-uncased / bert-base-uncased

Writes compact compressed .npz shards per chunk + a manifest.json supporting
safe resume after interruption. Training shards omit offset_mapping/example_id
by default to keep RAM and disk minimal; validation shards always retain them
for exact span decoding and EM/F1 evaluation.

Usage (500-example RoBERTa smoke test):
  .venv/bin/python src/preprocessing/chunked_squad_tokenizer.py \
      --model-name FacebookAI/roberta-base \
      --split validation \
      --input-parquet data/raw/squad_v2/validation/0000.parquet \
      --output-dir data/processed/squad2/shards_test/roberta_500 \
      --limit 500 --chunk-size 250 --local-files-only
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq
from transformers import AutoTokenizer


def get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def model_uses_token_type_ids(model_name: str, tokenizer: AutoTokenizer) -> bool:
    """Explicitly disable token_type_ids for RoBERTa; allow only when tokenizer returns them."""
    lower = model_name.lower()
    if "roberta" in lower:
        return False
    return "token_type_ids" in getattr(tokenizer, "model_input_names", [])


def tokenize_chunk(
    df: pd.DataFrame,
    tokenizer: AutoTokenizer,
    use_token_type_ids: bool,
    max_length: int,
    doc_stride: int,
    save_offsets: bool,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Tokenize one chunk of SQuAD 2.0 rows into compact NumPy arrays + alignment stats."""
    questions = df["question"].fillna("").astype(str).str.strip().tolist()
    contexts = df["context"].fillna("").astype(str).tolist()
    ids = df["id"].astype(str).tolist()
    raw_answers = df["answers"].tolist()

    enc = tokenizer(
        questions,
        contexts,
        max_length=max_length,
        truncation="only_second",
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
        return_token_type_ids=use_token_type_ids,
    )

    sample_mapping: List[int] = enc.pop("overflow_to_sample_mapping")
    raw_offsets = enc.pop("offset_mapping")
    input_ids_list = enc["input_ids"]
    attn_mask_list = enc["attention_mask"]
    tti_list = enc.get("token_type_ids") if use_token_type_ids else None

    cls_id = tokenizer.cls_token_id
    if cls_id is None:
        raise ValueError(f"Tokenizer {tokenizer.name_or_path} has no cls_token_id.")

    n_feats = len(input_ids_list)
    n_examples = len(df)
    start_positions = np.empty(n_feats, dtype=np.int16)
    end_positions = np.empty(n_feats, dtype=np.int16)

    clean_offsets: Optional[np.ndarray] = (
        np.zeros((n_feats, max_length, 2), dtype=np.int32) if save_offsets else None
    )
    example_ids_out: Optional[List[str]] = [] if save_offsets else None

    # Per-example tracking
    example_is_ans = np.zeros(n_examples, dtype=bool)
    example_covered = np.zeros(n_examples, dtype=bool)
    example_window_count = np.zeros(n_examples, dtype=np.int32)

    out_of_window_ans_features = 0
    invalid_spans: List[Dict[str, Any]] = []
    exact_char_checks = 0
    exact_char_matches = 0
    cls_missing_count = 0

    for feat_idx in range(n_feats):
        sample_idx = sample_mapping[feat_idx]
        example_window_count[sample_idx] += 1
        ans = raw_answers[sample_idx]
        if isinstance(ans, dict):
            texts = list(ans.get("text", []))
            starts = [int(x) for x in ans.get("answer_start", [])]
        else:
            texts, starts = [], []
        is_impossible = len(texts) == 0 or all(t == "" for t in texts)
        if not is_impossible:
            example_is_ans[sample_idx] = True

        seq_ids = enc.sequence_ids(feat_idx)
        offsets = raw_offsets[feat_idx]

        # Locate CLS/<s> token index
        try:
            cls_idx = input_ids_list[feat_idx].index(cls_id)
        except ValueError:
            cls_idx = 0
            cls_missing_count += 1

        if save_offsets and clean_offsets is not None and example_ids_out is not None:
            for tok_i, off in enumerate(offsets):
                if seq_ids[tok_i] == 1 and off is not None:
                    clean_offsets[feat_idx, tok_i, 0] = int(off[0])
                    clean_offsets[feat_idx, tok_i, 1] = int(off[1])
            example_ids_out.append(ids[sample_idx])

        ctx_pos = [i for i, sid in enumerate(seq_ids) if sid == 1]
        if is_impossible or not ctx_pos:
            start_positions[feat_idx] = cls_idx
            end_positions[feat_idx] = cls_idx
            if not is_impossible and not ctx_pos:
                invalid_spans.append({
                    "id": ids[sample_idx],
                    "reason": "no_context_tokens_in_window",
                    "feat_idx": feat_idx,
                })
            continue

        s_char = starts[0]
        ans_text = texts[0]
        e_char = s_char + len(ans_text)
        c_first, c_last = ctx_pos[0], ctx_pos[-1]

        if offsets[c_first][0] > s_char or offsets[c_last][1] < e_char:
            start_positions[feat_idx] = cls_idx
            end_positions[feat_idx] = cls_idx
            out_of_window_ans_features += 1
            continue

        t_start = c_first
        while t_start <= c_last and offsets[t_start][1] <= s_char:
            t_start += 1
        t_end = c_last
        while t_end >= c_first and offsets[t_end][0] >= e_char:
            t_end -= 1

        if t_start > t_end:
            start_positions[feat_idx] = cls_idx
            end_positions[feat_idx] = cls_idx
            invalid_spans.append({
                "id": ids[sample_idx],
                "reason": "collapsed_token_span",
                "s_char": s_char,
                "e_char": e_char,
            })
        else:
            start_positions[feat_idx] = t_start
            end_positions[feat_idx] = t_end
            example_covered[sample_idx] = True
            exact_char_checks += 1
            extracted = contexts[sample_idx][offsets[t_start][0] : offsets[t_end][1]]
            if extracted.strip() == ans_text.strip():
                exact_char_matches += 1

    # Check if any answerable example had zero covering windows across the chunk
    uncovered_ans_ids: List[str] = []
    for i in range(n_examples):
        if example_is_ans[i] and not example_covered[i]:
            uncovered_ans_ids.append(ids[i])
            invalid_spans.append({
                "id": ids[i],
                "reason": "answer_not_covered_by_any_window",
            })

    arrays: Dict[str, np.ndarray] = {
        "input_ids": np.asarray(input_ids_list, dtype=np.int32),
        "attention_mask": np.asarray(attn_mask_list, dtype=np.uint8),
        "start_positions": start_positions,
        "end_positions": end_positions,
    }
    if use_token_type_ids and tti_list is not None:
        arrays["token_type_ids"] = np.asarray(tti_list, dtype=np.uint8)
    if save_offsets and clean_offsets is not None and example_ids_out is not None:
        arrays["offset_mapping"] = clean_offsets
        arrays["example_id"] = np.asarray(example_ids_out, dtype=object)

    stats: Dict[str, Any] = {
        "examples": n_examples,
        "answerable_examples": int(example_is_ans.sum()),
        "unanswerable_examples": int(n_examples - example_is_ans.sum()),
        "features": n_feats,
        "overflow_examples": int((example_window_count > 1).sum()),
        "answerable_covered": int((example_is_ans & example_covered).sum()),
        "uncovered_answerable_count": len(uncovered_ans_ids),
        "out_of_window_ans_features": out_of_window_ans_features,
        "cls_missing_count": cls_missing_count,
        "exact_char_checks": exact_char_checks,
        "exact_char_matches": exact_char_matches,
        "invalid_spans": invalid_spans,
    }

    del enc, raw_offsets, input_ids_list, attn_mask_list, tti_list, sample_mapping
    return arrays, stats


def load_or_init_manifest(manifest_path: Path, config: Dict[str, Any]) -> Dict[str, Any]:
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        for key in ("model_name", "split", "max_length", "doc_stride", "use_token_type_ids", "save_offsets", "chunk_size"):
            if manifest.get("config", {}).get(key) != config[key]:
                raise ValueError(
                    f"Existing manifest config mismatch on '{key}': "
                    f"{manifest['config'].get(key)} != {config[key]}. "
                    f"Use a different --output-dir or delete the old directory."
                )
        return manifest
    return {
        "config": config,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "completed_shards": {},
        "totals": {},
        "invalid_spans": [],
    }


def recompute_totals(manifest: Dict[str, Any]) -> None:
    keys = [
        "examples",
        "answerable_examples",
        "unanswerable_examples",
        "features",
        "overflow_examples",
        "answerable_covered",
        "uncovered_answerable_count",
        "out_of_window_ans_features",
        "cls_missing_count",
        "exact_char_checks",
        "exact_char_matches",
    ]
    totals = {k: 0 for k in keys}
    for shard_info in manifest["completed_shards"].values():
        for k in keys:
            totals[k] += int(shard_info["stats"].get(k, 0))
    totals["num_shards"] = len(manifest["completed_shards"])
    totals["alignment_failures"] = totals["uncovered_answerable_count"] + totals["cls_missing_count"]
    manifest["totals"] = totals


def save_manifest(manifest_path: Path, manifest: Dict[str, Any]) -> None:
    tmp = manifest_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    tmp.replace(manifest_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chunked, resumable SQuAD 2.0 sharded tokenizer.")
    p.add_argument("--model-name", required=True, help="HF checkpoint ID (e.g. FacebookAI/roberta-base)")
    p.add_argument("--split", required=True, choices=["train", "validation"])
    p.add_argument("--input-parquet", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--max-length", type=int, default=384)
    p.add_argument("--doc-stride", type=int, default=128)
    p.add_argument("--chunk-size", type=int, default=2000)
    p.add_argument("--limit", type=int, default=None, help="Optional cap on examples for smoke tests.")
    p.add_argument("--save-offsets", action="store_true", help="Force saving offsets (always True for validation).")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--no-compress", action="store_true", help="Use np.savez instead of np.savez_compressed.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    rss_start = get_rss_mb()
    peak_rss = rss_start

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name, use_fast=True, local_files_only=args.local_files_only
    )
    if not tokenizer.is_fast:
        raise RuntimeError(f"Fast tokenizer required for {args.model_name}.")

    use_tti = model_uses_token_type_ids(args.model_name, tokenizer)
    save_offsets = True if args.split == "validation" else bool(args.save_offsets)

    pf = pq.ParquetFile(args.input_parquet)
    total_rows = pf.metadata.num_rows
    if args.limit is not None:
        total_rows = min(total_rows, args.limit)

    config = {
        "model_name": args.model_name,
        "tokenizer_class": tokenizer.__class__.__name__,
        "is_fast": tokenizer.is_fast,
        "cls_token": tokenizer.cls_token,
        "cls_token_id": tokenizer.cls_token_id,
        "sep_token": tokenizer.sep_token,
        "sep_token_id": tokenizer.sep_token_id,
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
        "split": args.split,
        "input_parquet": str(args.input_parquet),
        "total_rows_target": total_rows,
        "max_length": args.max_length,
        "doc_stride": args.doc_stride,
        "chunk_size": args.chunk_size,
        "use_token_type_ids": use_tti,
        "save_offsets": save_offsets,
        "limit": args.limit,
    }

    manifest = load_or_init_manifest(manifest_path, config)
    print(
        f"Model: {args.model_name} ({tokenizer.__class__.__name__}, fast={tokenizer.is_fast}) | "
        f"split={args.split} | rows={total_rows:,} | chunk={args.chunk_size} | "
        f"token_type_ids={use_tti} | save_offsets={save_offsets}"
    )

    row_cursor = 0
    shard_idx = 0
    for batch in pf.iter_batches(batch_size=args.chunk_size):
        if row_cursor >= total_rows:
            break
        df = batch.to_pandas()
        if row_cursor + len(df) > total_rows:
            df = df.iloc[: total_rows - row_cursor].copy()

        shard_name = f"shard_{shard_idx:04d}.npz"
        shard_path = out_dir / shard_name
        chunk_rows = len(df)

        if shard_name in manifest["completed_shards"] and shard_path.exists():
            print(f"  [SKIP] {shard_name} (already completed, rows {row_cursor}..{row_cursor + chunk_rows - 1})")
            row_cursor += chunk_rows
            shard_idx += 1
            continue

        arrays, stats = tokenize_chunk(
            df=df,
            tokenizer=tokenizer,
            use_token_type_ids=use_tti,
            max_length=args.max_length,
            doc_stride=args.doc_stride,
            save_offsets=save_offsets,
        )

        # Save shard to disk via temp file for atomic writes
        tmp_path = out_dir / f"{shard_name}.tmp.npz"
        if args.no_compress:
            np.savez(tmp_path, **arrays)
        else:
            np.savez_compressed(tmp_path, **arrays)
        tmp_path.replace(shard_path)

        size_mb = shard_path.stat().st_size / (1024.0 * 1024.0)
        rss_now = get_rss_mb()
        peak_rss = max(peak_rss, rss_now)

        shard_invalid = stats.pop("invalid_spans")
        manifest["completed_shards"][shard_name] = {
            "shard_idx": shard_idx,
            "row_start": row_cursor,
            "row_end": row_cursor + chunk_rows,
            "size_mb": round(size_mb, 3),
            "rss_mb": round(rss_now, 2),
            "stats": stats,
        }
        if shard_invalid:
            manifest["invalid_spans"].extend(shard_invalid)

        recompute_totals(manifest)
        save_manifest(manifest_path, manifest)

        print(
            f"  [OK] {shard_name}: rows={row_cursor}..{row_cursor + chunk_rows - 1} | "
            f"feats={stats['features']} | ans_cov={stats['answerable_covered']}/{stats['answerable_examples']} | "
            f"fails={stats['uncovered_answerable_count'] + stats['cls_missing_count']} | "
            f"disk={size_mb:.2f}MB | rss={rss_now:.1f}MB"
        )

        del arrays, df, batch
        gc.collect()

        row_cursor += chunk_rows
        shard_idx += 1

    elapsed = time.time() - t0
    manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
    manifest["elapsed_seconds"] = round(elapsed, 2)
    manifest["rss_start_mb"] = round(rss_start, 2)
    manifest["peak_rss_mb"] = round(peak_rss, 2)
    save_manifest(manifest_path, manifest)

    t = manifest["totals"]
    print(
        f"\nDone in {elapsed:.2f}s | Peak RSS: {peak_rss:.1f} MB (start {rss_start:.1f} MB) | "
        f"Examples: {t['examples']:,} ({t['answerable_examples']:,} ans / {t['unanswerable_examples']:,} unans) | "
        f"Features: {t['features']:,} | Overflow examples: {t['overflow_examples']:,} | "
        f"Answerable covered: {t['answerable_covered']:,}/{t['answerable_examples']:,} | "
        f"Exact char matches: {t['exact_char_matches']:,}/{t['exact_char_checks']:,} | "
        f"Alignment failures: {t['alignment_failures']}"
    )
    print(f"Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
