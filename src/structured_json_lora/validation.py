"""Generate and score a fixed validation set for adapter selection."""

import json
from pathlib import Path

import torch
from jsonschema import Draft202012Validator

from .evaluate import parse_completion, score_completion
from .generate import encode_prompt, greedy_completion_tokens


def load_generation_validation(manifest_path: Path, validation_rows: list[dict]):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in validation_rows}
    ids = manifest["natural_ids"]
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= by_id.keys():
        raise ValueError("Generation validation requires unique natural IDs from the validation split")
    natural = [by_id[row_id] for row_id in ids]
    path = manifest_path.parent / manifest["withdrawn_examples"]
    withdrawn = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen = set(by_id)
    for row in withdrawn:
        source = by_id.get(row["schema_source_id"])
        field = row["target_field"]
        if (row["id"] in seen or source is None or row["family_id"] != source["family_id"]
                or row["schema"] != source["schema"] or field not in row["answer"]
                or row["answer"][field] is not None):
            raise ValueError(f"Invalid withdrawn-value validation case: {row['id']}")
        Draft202012Validator(row["schema"], format_checker=Draft202012Validator.FORMAT_CHECKER).validate(row["answer"])
        seen.add(row["id"])
    if not withdrawn:
        raise ValueError("The withdrawn-value slice is empty")
    cap = manifest["max_new_tokens"]
    if type(cap) is not int or cap <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    return {"natural": natural, "withdrawn": withdrawn}, cap


def reject_nonfinite(value: str):
    raise ValueError(f"Invalid JSON constant {value}")


@torch.inference_mode()
def generation_validation(model, tokenizer, groups, max_new_tokens, device, predictions_path):
    model.eval()
    summary = {}
    try:
        with predictions_path.open("w", encoding="utf-8") as output:
            for group, rows in groups.items():
                counts = dict.fromkeys(("strict_json", "schema_compliance", "exact_match", "reached_token_cap"), 0)
                if group == "withdrawn":
                    counts["target_field_match"] = 0
                for row in rows:
                    inputs = encode_prompt(tokenizer, row, device)
                    tokens = greedy_completion_tokens(model, inputs, max_new_tokens)
                    completion = tokenizer.decode(tokens, skip_special_tokens=True)
                    parsed = parse_completion(completion)
                    try:
                        json.loads(completion, parse_constant=reject_nonfinite)
                        strict = True
                    except ValueError:
                        strict = False
                    scores = {
                        **score_completion(row["schema"], completion),
                        "strict_json": strict,
                        "exact_match": parsed == row["answer"],
                        "reached_token_cap": tokens.numel() == max_new_tokens,
                    }
                    field = row.get("target_field")
                    if group == "withdrawn":
                        scores["target_field_match"] = isinstance(parsed, dict) and field in parsed and parsed[field] is None
                    for key in counts:
                        counts[key] += scores[key]
                    prediction = {"id": row["id"], "slice": group, "family_id": row["family_id"],
                                  "target_field": field, "answer": row["answer"],
                                  "raw_completion": completion, **scores}
                    output.write(json.dumps(prediction, ensure_ascii=False, allow_nan=False) + "\n")
                summary[group] = {"examples": len(rows), **counts}
    finally:
        model.train()
    return summary
