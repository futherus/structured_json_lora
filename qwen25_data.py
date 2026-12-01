"""Fetch and select the data used by the local Qwen2.5 benchmark."""

from pathlib import Path
from random import Random

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download


CACHE = Path(__file__).resolve().parent / ".cache" / "huggingface"
MODEL_REPO = "tensorblock/Qwen2.5-1.5B-GGUF"
MODEL_REVISION = "b6bdaafe8931cff58bdd5bc23b63890a89e71eca"
MODEL_FILE = "Qwen2.5-1.5B-Q3_K_M.gguf"
WINO_REPO = "allenai/winogrande"
WINO_REVISION = "01e74176c63542e6b0bcb004dcdea22d94fb67b5"
MATH_REPO = "EleutherAI/hendrycks_math"
MATH_REVISION = "7811dc4cf37bd3a0384adc84f33da0695629b4dc"
MATH_SUBJECTS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)


def weights_path():
    return Path(hf_hub_download(
        MODEL_REPO, MODEL_FILE, revision=MODEL_REVISION, cache_dir=CACHE,
    ))


def read_split(repo, revision, config, split):
    path = hf_hub_download(
        repo, f"{config}/{split}-00000-of-00001.parquet",
        repo_type="dataset", revision=revision, cache_dir=CACHE,
    )
    return pq.read_table(path).to_pylist()


def load_benchmark(*, limit=5, seed=42):
    """Use `None` for all labeled evaluation rows, or a per-task sample size."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive or None")

    rng = Random(seed)
    wino_train = read_split(WINO_REPO, WINO_REVISION, "winogrande_xl", "train")
    wino_demos = rng.sample(wino_train, 5)
    wino_eval = read_split(WINO_REPO, WINO_REVISION, "winogrande_xl", "validation")
    wino_rows = [dict(row, index=index) for index, row in enumerate(wino_eval)]

    math_train = read_split(MATH_REPO, MATH_REVISION, "algebra", "train")
    # Keep the four fixed demonstrations short so they leave room for generation.
    short_examples = [
        (row["problem"], row["solution"]) for row in math_train
        if len(row["problem"]) + len(row["solution"]) <= 600
        and r"\boxed{" in row["solution"]
    ]
    math_demos = rng.sample(short_examples, 4)
    math_rows = []
    for subject in MATH_SUBJECTS:
        rows = read_split(MATH_REPO, MATH_REVISION, subject, "test")
        math_rows.extend(dict(row, subject=subject, index=index) for index, row in enumerate(rows))

    if limit is not None:
        wino_rows = rng.sample(wino_rows, min(limit, len(wino_rows)))
        math_rows = rng.sample(math_rows, min(limit, len(math_rows)))

    return {
        "seed": seed,
        "winogrande": wino_rows,
        "winogrande_demos": wino_demos,
        "math": math_rows,
        "math_demos": math_demos,
        "sources": {
            "model": {"repo": MODEL_REPO, "revision": MODEL_REVISION, "file": MODEL_FILE},
            "winogrande": {"repo": WINO_REPO, "revision": WINO_REVISION, "split": "validation"},
            "math": {"repo": MATH_REPO, "revision": MATH_REVISION, "split": "test"},
        },
    }
