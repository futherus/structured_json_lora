"""Load examples from the curated, family-level splits."""

import json
from pathlib import Path


def load_split(data_dir: Path, split: str) -> list[dict]:
    splits = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    families = set(splits[split])
    examples = []
    with (data_dir / "examples.jsonl").open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                row = json.loads(line)
                if row["family_id"] in families:
                    examples.append(row)
    if not examples:
        raise ValueError(f"No examples in {split!r} under {data_dir}")
    return examples
