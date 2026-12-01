"""Freeze the remaining English LiquidAI unseen documents for paired evaluation."""

import argparse
from collections import Counter
import json
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer

from .data import load_split
from .generate import MODEL, REVISION as MODEL_REVISION
from .prepare_liquidai import DATASET, REVISION, candidates, write_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/liquidai-half-english"))
    parser.add_argument("--pilot-data-dir", type=Path, default=Path("data/liquidai-english"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)

    train = load_split(args.data_dir, "train")
    validation = load_split(args.data_dir, "validation")
    previous_test = load_split(args.data_dir, "test")
    pilot_test = load_split(args.pilot_data_dir, "test")
    heldout_families = {row["family_id"] for row in previous_test}
    excluded = {row.get("source_id", row["id"]) for row in previous_test + pilot_test}

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION, cache_dir=args.cache_dir)
    model_config = AutoConfig.from_pretrained(MODEL, revision=MODEL_REVISION, cache_dir=args.cache_dir)
    counts = Counter()
    source = candidates("test_unseen", tokenizer, model_config.max_position_embeddings,
                        args.cache_dir, counts, language="en", include_language=True)
    if set(source) != heldout_families:
        raise ValueError("Unseen source families differ from the existing held-out families")
    if heldout_families & {row["family_id"] for row in train + validation}:
        raise ValueError("A held-out family appears in training or validation")
    all_ids = {row["id"] for rows in source.values() for row in rows}
    if not excluded <= all_ids or len(all_ids) != counts["eligible"]:
        raise ValueError("Unseen source IDs differ from the original test documents or contain duplicates")
    test = [row for family in sorted(source) for row in sorted(source[family], key=lambda r: r["id"])
            if row["id"] not in excluded]
    if {row["family_id"] for row in test} != heldout_families:
        raise ValueError("A held-out family has no fresh rows")
    schemas = {json.dumps(row["schema"], sort_keys=True) for row in train + validation}
    if schemas & {json.dumps(row["schema"], sort_keys=True) for row in test}:
        raise ValueError("A test schema appears in training or validation")

    warmup = train[0]
    splits = {"train": [warmup["family_id"]], "validation": [], "test": sorted(heldout_families)}
    manifest = {
        "dataset": DATASET, "revision": REVISION, "source_split": "test_unseen", "language": "en",
        "source_counts": dict(counts), "excluded_source_ids": sorted(excluded),
        "prior_test_sources": [str(args.pilot_data_dir), str(args.data_dir)],
        "test_ids": [row["id"] for row in test],
        "family_counts": dict(Counter(row["family_id"] for row in test)),
        "max_sequence_tokens": max(row["sequence_tokens"] for row in test),
        "warmup_id": warmup["id"],
    }
    write_dataset(args.output_dir, {"train": [warmup], "test": test}, splits, manifest)
    print(f"Saved {len(test)} fresh test rows under {args.output_dir}")


if __name__ == "__main__":
    main()
