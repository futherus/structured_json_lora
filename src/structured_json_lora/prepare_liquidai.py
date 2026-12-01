"""Prepare the full LiquidAI corpus or a small English subset."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random

from huggingface_hub import hf_hub_download
from jsonschema import Draft202012Validator
import pyarrow.parquet as parquet
from transformers import AutoConfig, AutoTokenizer

from .data import load_split
from .generate import MODEL, REVISION as MODEL_REVISION, positive_int
from .train import training_example


DATASET = "LiquidAI/structured-extraction"
REVISION = "8e75ddc465f0785ff1030eb2e0aecfce695e3130"
INSTRUCTIONS = (
    "Extract the information requested by the schema from the document. "
    "Use YYYY-MM-DD for dates and HH:MM for times. Use null for missing scalar values "
    "and an empty array for missing lists where the schema allows them."
)


def candidates(source_split, tokenizer, max_length, cache_dir, counts, *, language="en",
               include_language=False):
    path = hf_hub_download(
        DATASET, f"{source_split}.parquet", repo_type="dataset", revision=REVISION,
        cache_dir=cache_dir,
    )
    families = defaultdict(list)
    validators = {}
    for source in parquet.read_table(path).to_pylist():
        if language is not None and source["language"] != language:
            continue
        counts["all_languages" if language is None else "english"] += 1
        schema = json.loads(source["schema"])
        answer = json.loads(source["extraction"])
        if source["schema"] not in validators:
            Draft202012Validator.check_schema(schema)
            validators[source["schema"]] = Draft202012Validator(
                schema, format_checker=Draft202012Validator.FORMAT_CHECKER,
            )
        if not validators[source["schema"]].is_valid(answer):
            counts["invalid_reference"] += 1
            continue
        row = {
            "id": source["id"],
            "family_id": source["doc_type"],
            "prompt": f"{INSTRUCTIONS}\n\nDocument:\n{source['document']}",
            "schema": schema,
            "answer": answer,
        }
        if include_language or language is None:
            row["language"] = source["language"]
        try:
            encoded = training_example(tokenizer, row, max_length)
        except ValueError:
            counts["excluded_by_token_limit_or_chat_template"] += 1
            continue
        row["sequence_tokens"] = encoded["input_ids"].numel()
        families[row["family_id"]].append(row)
        counts["eligible"] += 1
    return families


def write_dataset(output_dir, rows_by_split, splits, manifest):
    output_dir.mkdir(parents=True)
    with (output_dir / "examples.jsonl").open("w", encoding="utf-8") as output:
        for rows in rows_by_split.values():
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    (output_dir / "splits.json").write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def prepare_full(args):
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION, cache_dir=args.cache_dir)
    model_config = AutoConfig.from_pretrained(MODEL, revision=MODEL_REVISION, cache_dir=args.cache_dir)
    counts = Counter()
    language = "en" if args.english_only else None
    families = candidates(
        "train", tokenizer, model_config.max_position_embeddings, args.cache_dir, counts,
        language=language, include_language=True,
    )
    held_out = {row["family_id"] for row in load_split(args.holdout_data, "validation")}
    test = load_split(args.holdout_data, "test")
    if args.english_only and any(row.get("language", "en") != "en" for row in test):
        raise ValueError("English-only mode requires an English fixed test set")
    splits = {"train": sorted(set(families) - held_out), "validation": sorted(held_out),
              "test": sorted({row["family_id"] for row in test})}
    if set(families).intersection(splits["test"]):
        raise ValueError("A test family appears in the LiquidAI training source")
    rows_by_split = {
        name: [row for family in splits[name] for row in families[family]]
        for name in ("train", "validation")
    }
    rows_by_split["test"] = test
    schemas = [{json.dumps(row["schema"], sort_keys=True) for row in rows}
               for rows in rows_by_split.values()]
    if sum(map(len, schemas)) != len(set().union(*schemas)):
        raise ValueError("An identical schema appears in multiple splits")
    available = {name: len(rows) for name, rows in rows_by_split.items()}
    cutoff = None
    if args.shortest_half:
        lengths = sorted(row["sequence_tokens"] for row in rows_by_split["train"])
        cutoff = lengths[(len(lengths) - 1) // 2]
        for name in ("train", "validation"):
            rows_by_split[name] = [row for row in rows_by_split[name]
                                   if row["sequence_tokens"] <= cutoff]
            splits[name] = sorted({row["family_id"] for row in rows_by_split[name]})
        if not rows_by_split["validation"]:
            raise ValueError("No validation examples fit the training cutoff")
    manifest = {
        "dataset": DATASET,
        "revision": REVISION,
        "license": "Apache-2.0",
        "source_split": "train",
        "source_counts": counts,
        "available_before_length_filter": available,
        "training_length_cutoff": cutoff,
        "fixed_test_source": str(args.holdout_data),
        "family_assignments": splits,
        "splits": {
            name: {
                "rows": len(rows),
                "languages": Counter(row.get("language", "en") for row in rows),
                "max_sequence_tokens": max(row["sequence_tokens"] for row in rows),
                "rows_above_896_tokens": sum(row["sequence_tokens"] > 896 for row in rows),
            }
            for name, rows in rows_by_split.items()
        },
    }
    if args.english_only:
        manifest["language"] = "en"
    write_dataset(args.output_dir, rows_by_split, splits, manifest)
    return manifest


def prepare(args):
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, revision=MODEL_REVISION, cache_dir=args.cache_dir,
    )
    rng = Random(args.seed)
    source_counts = {split: Counter() for split in ("train", "test_unseen")}
    train = candidates("train", tokenizer, args.max_length, args.cache_dir, source_counts["train"])
    test = candidates(
        "test_unseen", tokenizer, args.max_length, args.cache_dir, source_counts["test_unseen"],
    )
    eligible_train = sorted(family for family, rows in train.items() if len(rows) >= 12)
    if len(eligible_train) < 12 or not test:
        raise ValueError(f"Too few eligible families: {len(eligible_train)} train, {len(test)} test")
    rng.shuffle(eligible_train)
    splits = {
        "train": sorted(eligible_train[:8]),
        "validation": sorted(eligible_train[8:12]),
        "test": sorted(test),
    }
    if sum(map(len, splits.values())) != len(set().union(*splits.values())):
        raise ValueError("A document family appears in multiple splits")

    rows_by_split = {
        split: [
            row
            for family in splits[split]
            for row in rng.sample(pool[family], min(per_family, len(pool[family])))
        ]
        for split, pool, per_family in (("train", train, 12), ("validation", train, 3), ("test", test, 2))
    }
    schemas = [set(json.dumps(row["schema"], sort_keys=True) for row in rows) for rows in rows_by_split.values()]
    if sum(map(len, schemas)) != len(set().union(*schemas)):
        raise ValueError("An identical schema appears in multiple splits")

    manifest = {
        "dataset": DATASET,
        "revision": REVISION,
        "license": "Apache-2.0",
        "language": "en",
        "seed": args.seed,
        "max_sequence_length": args.max_length,
        "source_counts": source_counts,
        "rows": {split: len(rows) for split, rows in rows_by_split.items()},
        "family_assignments": splits,
    }
    write_dataset(args.output_dir, rows_by_split, splits, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-length", type=positive_int, help="Token limit for the English subset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--full", action="store_true", help="Ingest all languages in the official train split")
    parser.add_argument("--english-only", action="store_true", help="Use only English rows in full mode")
    parser.add_argument("--shortest-half", action="store_true",
                        help="Keep roughly half of the eligible training rows by token length")
    parser.add_argument("--holdout-data", type=Path, default=Path("data/liquidai-matched/ordinary"),
                        help="Existing validation families and fixed test cases to preserve in full mode")
    args = parser.parse_args()
    if args.shortest_half and not args.full:
        parser.error("--shortest-half requires --full")
    if args.english_only and not args.full:
        parser.error("--english-only requires --full")
    if args.full:
        if args.max_length is not None:
            parser.error("--max-length is for the English subset")
        manifest = prepare_full(args)
    else:
        args.max_length = 896 if args.max_length is None else args.max_length
        manifest = prepare(args)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
