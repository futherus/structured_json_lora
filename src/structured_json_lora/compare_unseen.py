"""Compare base, rank-8 and rank-16 predictions on the frozen unseen split."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .data import load_split
from .evaluate import parse_completion


ARMS = ("base", "rank8", "rank16")
SCORES = ("json_validity", "schema_compliance", "exact_match", "reached_token_cap")
SETTINGS = ("model", "revision", "precision", "split", "decoding", "batch_size", "max_new_tokens", "repeats")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(rows):
    return {"examples": len(rows), **{
        arm: {key: sum(row[arm][key] for row in rows) for key in SCORES} for arm in ARMS
    }}


def compare(data_dir: Path, run_dir: Path) -> dict:
    manifest = read_json(data_dir / "manifest.json")
    reference = load_split(data_dir, "test")
    expected = [row["id"] for row in reference]
    if expected != manifest["test_ids"] or Counter(r["family_id"] for r in reference) != manifest["family_counts"]:
        raise ValueError("Test split differs from the frozen manifest")

    rows = [{"id": r["id"], "family_id": r["family_id"]} for r in reference]
    settings = None
    prompt_lengths = None
    inference = {}
    for arm in ARMS:
        folder = run_dir / arm
        metrics = read_json(folder / "metrics.json")
        arm_settings = {key: metrics[key] for key in SETTINGS}
        if settings is not None and settings != arm_settings:
            raise ValueError(f"Generation settings differ for {arm}")
        settings = arm_settings
        predictions = [json.loads(line) for line in (folder / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        scores = metrics["evaluation"]["scores"]
        if [r["id"] for r in predictions] != expected or [r["id"] for r in scores] != expected:
            raise ValueError(f"Test IDs differ for {arm}")
        lengths = [r["prompt_tokens"] for r in predictions]
        if prompt_lengths is not None and prompt_lengths != lengths:
            raise ValueError(f"Prompt lengths differ for {arm}")
        prompt_lengths = lengths
        for row, source, prediction, score in zip(rows, reference, predictions, scores, strict=True):
            if any(prediction[key] != source[key] for key in ("family_id", "schema", "answer")):
                raise ValueError(f"Reference data differs for {arm} on {row['id']}")
            row[arm] = {
                "json_validity": score["json_validity"],
                "schema_compliance": score["schema_compliance"],
                "exact_match": parse_completion(prediction["raw_completion"]) == source["answer"],
                "reached_token_cap": any(m["generated_tokens"] == settings["max_new_tokens"]
                                         for m in prediction["measurements"]),
            }
        inference[arm] = {key: metrics[key] for key in ("adapter", "speed", "vram_mib")}

    changes = {}
    for left, right in (("base", "rank8"), ("base", "rank16"), ("rank8", "rank16")):
        changes[f"{left}_to_{right}"] = {
            "wins": [r["id"] for r in rows if not r[left]["exact_match"] and r[right]["exact_match"]],
            "regressions": [r["id"] for r in rows if r[left]["exact_match"] and not r[right]["exact_match"]],
        }
    return {
        "settings": settings,
        "all": summarize(rows),
        "by_family": {family: summarize([r for r in rows if r["family_id"] == family])
                      for family in manifest["family_counts"]},
        "paired_exact_match_changes": changes,
        "inference": inference,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.data_dir, args.run_dir)
    path = args.run_dir / "comparison.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(json.dumps(report["all"], indent=2))


if __name__ == "__main__":
    main()
