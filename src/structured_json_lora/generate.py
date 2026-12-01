"""Generate and measure Qwen2.5-Coder with an optional LoRA adapter on CUDA."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import load_split
from .evaluate import evaluate_jsonl
from .prompting import prompt_messages


MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"
MIB = 1024 ** 2


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def load_base_model(cache_dir: Path, device: torch.device):
    return AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, cache_dir=cache_dir, dtype=torch.float16,
        device_map={"": device},
    )


def timed_generate(model, inputs, max_new_tokens: int) -> tuple[torch.Tensor, float]:
    torch.cuda.synchronize()
    started = perf_counter()
    full_sequence = model.generate(
        **inputs,
        do_sample=False, #WIM
        max_new_tokens=max_new_tokens,
        use_cache=True, #WIM
    )
    torch.cuda.synchronize()
    elapsed = perf_counter() - started
    return full_sequence[0, inputs["input_ids"].shape[-1]:], elapsed #WIM: is it answer-token masking?


@torch.inference_mode()
def run(args) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("This baseline requires a CUDA GPU available to PyTorch.")
    if args.output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.output_dir}")

    examples = load_split(args.data_dir, args.split)
    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    free_before, total = torch.cuda.mem_get_info(device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=args.cache_dir) #WIM: is tokenizer shipped as part of Qwen model?

    started = perf_counter()
    model = load_base_model(args.cache_dir, device)
    if args.adapter is not None:
        from peft import PeftModel #WIM: peft?

        if not args.adapter.is_dir():
            raise FileNotFoundError(f"Adapter directory does not exist: {args.adapter}")
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    torch.cuda.synchronize()
    model_load_seconds = perf_counter() - started
    loaded_allocated = torch.cuda.memory_allocated(device)
    loaded_reserved = torch.cuda.memory_reserved(device)
    # Greedy generation uses these defaults without applying sampling controls.
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    def encode(row):
        return tokenizer.apply_chat_template(
            prompt_messages(row["prompt"], row["schema"]),
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt", #WIM
        ).to(device)

    # Warm up on a separate split when timing the test set.
    warmup = load_split(args.data_dir, "train")[0]
    timed_generate(model, encode(warmup), args.max_new_tokens)
    torch.cuda.reset_peak_memory_stats(device)

    predictions = []
    for row in examples:
        inputs = encode(row)
        measurements = []
        for repeat in range(args.repeats): #WIM: repeats?
            generated, elapsed = timed_generate(model, inputs, args.max_new_tokens)
            measurements.append({"seconds": elapsed, "generated_tokens": generated.numel()}) #WIM: numel
            if repeat == 0:
                completion = tokenizer.decode(generated, skip_special_tokens=True)
        predictions.append({
            "id": row["id"],
            "family_id": row["family_id"],
            "schema": row["schema"],
            "answer": row["answer"],
            "raw_completion": completion,
            "prompt_tokens": inputs["input_ids"].shape[-1],
            "measurements": measurements,
        })

    measurements = [measurement for row in predictions for measurement in row["measurements"]]
    timings = [measurement["seconds"] for measurement in measurements]
    token_count = sum(measurement["generated_tokens"] for measurement in measurements)
    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)

    args.output_dir.mkdir(parents=True)
    predictions_path = args.output_dir / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as output:
        for prediction in predictions:
            output.write(json.dumps(prediction, ensure_ascii=False) + "\n")
    report = {
        "model": MODEL,
        "revision": REVISION,
        "adapter": str(args.adapter) if args.adapter is not None else None,
        "precision": "fp16",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu": properties.name,
        "split": args.split,
        "batch_size": 1,
        "decoding": "greedy",
        "max_new_tokens": args.max_new_tokens,
        "repeats": args.repeats,
        "warmup_requests": 1,
        "model_load_seconds": model_load_seconds,
        "speed": {
            "timed_requests": len(timings),
            "median_latency_seconds": median(timings),
            "min_latency_seconds": min(timings),
            "max_latency_seconds": max(timings),
            "generated_tokens": token_count,
            "total_generation_seconds": sum(timings),
            "generated_tokens_per_second": token_count / sum(timings),
        },
        "vram_mib": {
            "device_total": total / MIB,
            "device_free_before_load": free_before / MIB,
            "model_loaded_allocated": loaded_allocated / MIB,
            "model_loaded_reserved": loaded_reserved / MIB,
            "generation_peak_allocated": peak_allocated / MIB,
            "generation_peak_reserved": peak_reserved / MIB,
        },
        "evaluation": evaluate_jsonl(predictions_path),
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--adapter", type=Path, help="Local PEFT adapter directory")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--repeats", type=positive_int, default=3)
    parser.add_argument("--max-new-tokens", type=positive_int, default=192)
    print(json.dumps(run(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
