"""Score saved JSON completions using the upstream JSONSchemaBench metrics."""

import argparse
import json
from pathlib import Path

from ._vendor import jsonschemabench_metrics


def parse_completion(completion):
    text = completion.strip()
    fence = chr(96) * 3
    if text.startswith(fence) and text.endswith(fence):
        text = text.partition("\n")[2].rpartition("\n")[0]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def score_completion(schema: dict | bool | str, raw_completion: str) -> dict[str, bool]:
    """Score an object, boolean, or serialized JSON Schema and a model completion."""
    references = [schema if isinstance(schema, str) else json.dumps(schema)]
    predictions = [raw_completion]
    return {
        "json_validity": jsonschemabench_metrics.json_validity(references, predictions),
        "schema_compliance": jsonschemabench_metrics.schema_compliance(references, predictions),
    }


def evaluate_jsonl(path: Path) -> dict:
    """Evaluate records containing an ID, a schema, and a raw completion."""
    scores = []
    with path.open(encoding="utf-8") as records:
        for line_number, line in enumerate(records, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                scores.append({
                    "id": row["id"],
                    **score_completion(row["schema"], row["raw_completion"]),
                })
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error

    total = len(scores)
    if not total:
        raise ValueError(f"{path}: no predictions to score")

    return {
        "total": total,
        "json_validity": sum(row["json_validity"] for row in scores) / total,
        "schema_compliance": sum(row["schema_compliance"] for row in scores) / total,
        "scores": scores,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="JSONL with id, schema, and raw_completion")
    args = parser.parse_args()
    try:
        report = evaluate_jsonl(args.predictions)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
