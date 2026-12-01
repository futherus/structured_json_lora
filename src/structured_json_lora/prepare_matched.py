"""Build a paired ordinary-versus-targeted LiquidAI experiment."""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random

from jsonschema import Draft202012Validator
from transformers import AutoTokenizer

from .data import load_split
from .generate import MODEL, REVISION
from .prepare_liquidai import DATASET, REVISION as DATA_REVISION, candidates
from .train import training_example


KINDS = ("missing", "competing", "filtered_array")
LIMIT = 896


def variant(row, kind, tokenizer):
    schema, answer = row["schema"], row["answer"]
    properties = schema.get("properties", {})
    revised = dict(answer)
    if kind == "missing":
        fields = [
            name for name, value in answer.items()
            if value is not None and "null" in properties.get(name, {}).get("type", [])
        ]
        if not fields:
            return None
        field = fields[0]
        revised[field] = None
        rule = (
            f"The original document's value for {field} was withdrawn as unverified. "
            f"No replacement is available. Return JSON null for {field}."
        )
    elif kind == "competing":
        fields = [
            name for name, value in answer.items()
            if isinstance(value, str) and value and value in row["prompt"]
            and any(marker in name for marker in ("code", "number", "_id", "reference"))
        ]
        if not fields:
            return None
        field = fields[0]
        decoy = f"{Random(row['id']).randrange(100000, 999999)}"
        rule = (
            f"A separate, unrelated record lists {field} as {decoy}. "
            f"Extract {field} for the original document only."
        )
    else:
        for field, items in answer.items():
            if not isinstance(items, list) or len(items) < 2 or not all(isinstance(i, dict) for i in items):
                continue
            for key, value in items[-1].items():
                if not isinstance(value, str) or not value:
                    continue
                filtered = [item for item in items if item.get(key) == value]
                if 0 < len(filtered) < len(items):
                    revised[field] = filtered
                    rule = (
                        f"For {field}, keep only entries where {key} is exactly "
                        f"{json.dumps(value, ensure_ascii=False)}. Keep their original order."
                    )
                    break
            else:
                continue
            break
        else:
            return None

    result = {
        **row, "id": f"{row['id']}-{kind}", "source_id": row["id"], "challenge": kind,
        "target_field": field,
        "prompt": f"{row['prompt']}\n\nExtraction addendum: {rule}",
        "answer": revised,
    }
    validator = Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)
    if not validator.is_valid(revised):
        return None
    try:
        result["sequence_tokens"] = training_example(tokenizer, result, LIMIT)["input_ids"].numel()
    except ValueError:
        return None
    return result


def sample_pairs(pool, kinds, count, tokenizer):
    used = set()
    pairs = []
    for kind in kinds:
        by_family = Counter()
        for row in pool:
            if row["id"] in used or by_family[row["family_id"]] >= 2:
                continue
            changed = variant(row, kind, tokenizer)
            if changed is not None:
                used.add(row["id"])
                pairs.append((row, changed))
                by_family[row["family_id"]] += 1
                if sum(by_family.values()) == count:
                    break
        if sum(by_family.values()) != count:
            raise ValueError(f"Only {sum(by_family.values())} usable {kind} examples found")
    return pairs, used


def save(directory, train, validation, test):
    groups = {"train": train, "validation": validation, "test": test}
    splits = {name: sorted({row["family_id"] for row in rows}) for name, rows in groups.items()}
    if sum(map(len, splits.values())) != len(set().union(*splits.values())):
        raise ValueError("Document family crosses a split")
    schemas = [{json.dumps(row["schema"], sort_keys=True) for row in rows}
               for rows in groups.values()]
    if sum(map(len, schemas)) != len(set().union(*schemas)):
        raise ValueError("Identical schema crosses a split")
    directory.mkdir(parents=True)
    (directory / "splits.json").write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    (directory / "examples.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                for rows in groups.values() for row in rows), encoding="utf-8",
    )


def run(args):
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    rng = Random(42)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=args.cache_dir)
    validation_all = load_split(args.previous_data, "validation")
    validation = list({row["family_id"]: row for row in reversed(validation_all)}.values())
    used_test_ids = {row["id"] for row in load_split(args.previous_data, "test")}
    train_sets = candidates("train", tokenizer, LIMIT, args.cache_dir, Counter())
    unseen = candidates("test_unseen", tokenizer, LIMIT, args.cache_dir, Counter())
    excluded = {row["family_id"] for row in validation_all} | set(unseen)
    pool = [row for family in sorted(train_sets) if family not in excluded for row in train_sets[family]]
    rng.shuffle(pool)
    pairs, used = sample_pairs(pool, KINDS, 6, tokenizer)
    shared = []
    for row in pool:
        if row["id"] not in used and row["family_id"] not in {r["family_id"] for r in shared}:
            shared.append(row)
            if len(shared) == 6:
                break

    fresh = {family: [r for r in rows if r["id"] not in used_test_ids]
             for family, rows in sorted(unseen.items())}
    stress_pool = [row for rows in fresh.values() for row in rows]
    rng.shuffle(stress_pool)
    stress, stress_ids = sample_pairs(stress_pool, KINDS, 2, tokenizer)
    ordinary_test = []
    for rows in fresh.values():
        options = [row for row in rows if row["id"] not in stress_ids]
        # In a small family the original and challenge can share the same unseen source.
        ordinary_test.extend(rng.sample(options if len(options) >= 2 else rows, 2))
    test = ordinary_test + [changed for _, changed in stress]
    arms = {"ordinary": [row for row, _ in pairs] + shared,
            "targeted": [changed for _, changed in pairs] + shared}
    if any(len(train) != 24 for train in arms.values()):
        raise ValueError("Expected 24 examples per arm")
    for name, train in arms.items():
        save(args.output_dir / name, train, validation, test)
    manifest = {
        "source": DATASET, "revision": DATA_REVISION, "seed": 42, "max_sequence_length": LIMIT,
        "arms": {
            name: {"examples": len(rows), "input_tokens": sum(r["sequence_tokens"] for r in rows),
                   "families": dict(Counter(r["family_id"] for r in rows)),
                   "ids": [r["id"] for r in rows]}
            for name, rows in arms.items()
        },
        "paired_sources": {changed["id"]: row["id"] for row, changed in pairs},
        "validation_ids": [r["id"] for r in validation],
        "test_ids": [r["id"] for r in test],
        "test_slices": {r["id"]: r.get("challenge", "ordinary") for r in test},
        "test_target_fields": {r["id"]: r["target_field"] for r in test if "target_field" in r},
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["arms"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--previous-data", type=Path, default=Path("data/liquidai-english"))
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
