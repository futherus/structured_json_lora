"""Compare the two LiquidAI LoRA arms on identical held-out examples."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from .evaluate import evaluate_jsonl


def parse_completion(completion):
    text = completion.strip()
    fence = chr(96) * 3
    if text.startswith(fence) and text.endswith(fence):
        text = text.partition("\n")[2].rpartition("\n")[0]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def compare(run_dir, manifest):
    results = {}
    examples = None
    generation_settings = None
    for arm in ("ordinary", "targeted"):
        training = json.loads((run_dir / arm / "training_metrics.json").read_text(encoding="utf-8"))
        path = run_dir / arm / "test" / "predictions.jsonl"
        generation = json.loads(path.with_name("metrics.json").read_text(encoding="utf-8"))
        settings = {key: generation[key] for key in (
            "model", "revision", "precision", "split", "decoding", "batch_size", "max_new_tokens",
        )}
        if generation_settings is not None and generation_settings != settings:
            raise ValueError("Generation settings differ across the two arms")
        generation_settings = settings
        predictions = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        identifiers = [(row["id"], row["schema"], row["answer"]) for row in predictions]
        if examples is not None and examples != identifiers:
            raise ValueError("The two arms did not score the same examples")
        if [row["id"] for row in predictions] != manifest["test_ids"]:
            raise ValueError("The evaluated examples differ from the frozen manifest")
        examples = identifiers

        report = evaluate_jsonl(path)
        groups = defaultdict(list)
        rows = []
        for score, prediction in zip(report["scores"], predictions, strict=True):
            group = manifest["test_slices"][score["id"]]
            parsed = parse_completion(prediction["raw_completion"])
            row = {
                **score, "slice": group, "family_id": prediction["family_id"],
                "exact_match": parsed == prediction["answer"],
            }
            for key in ("all", group):
                groups[key].append(row)
            if group != "ordinary":
                groups["stress"].append(row)
                field = manifest["test_target_fields"][score["id"]]
                row["target_field"] = field
                row["target_field_match"] = (
                    isinstance(parsed, dict) and field in parsed
                    and parsed[field] == prediction["answer"][field]
                )
            rows.append(row)
        results[arm] = {
            "optimizer_steps": training["optimizer_steps"],
            "input_tokens": sum(training["sequence_lengths"]),
            "training_seconds": training["seconds"],
            "peak_reserved_mib": training["peak_reserved_mib"],
            "validation_loss": training["progress"][-1]["validation_loss"],
            "stress_target_field_matches": sum(row["target_field_match"] for row in groups["stress"]),
            "slices": {
                key: {"examples": len(values), **{
                    metric: sum(row[metric] for row in values)
                    for metric in ("json_validity", "schema_compliance", "exact_match")
                }}
                for key, values in groups.items()
            },
            "rows": rows,
        }
        if training["optimizer_steps"] != 24 or training["skipped_steps"]:
            raise ValueError(f"{arm} did not complete the matched optimizer budget")
        if results[arm]["input_tokens"] != manifest["arms"][arm]["input_tokens"]:
            raise ValueError(f"{arm} used different training token counts than the manifest")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/liquidai-matched"))
    parser.add_argument("--manifest", type=Path, default=Path("data/liquidai-matched/manifest.json"))
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    report = compare(args.run_dir, manifest)
    text = json.dumps(report, indent=2) + "\n"
    (args.run_dir / "comparison.json").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
