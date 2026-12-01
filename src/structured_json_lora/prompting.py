"""Shared chat messages for the structured JSON task."""

import json


def prompt_messages(prompt: str, schema: dict) -> list[dict[str, str]]:
    schema_text = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    return [
        {"role": "system", "content": "Return only JSON that conforms to the supplied schema."},
        {"role": "user", "content": f"{prompt}\n\nJSON Schema:\n{schema_text}"},
    ]
