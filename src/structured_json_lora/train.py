"""Train a plain LoRA adapter on the curated extraction examples."""

import argparse
import json
from math import cos, pi
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import peft
import torch
import transformers
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoTokenizer, set_seed

from .data import load_split
from .generate import MIB, MODEL, REVISION, configure_greedy_generation, load_base_model, positive_int
from .prompting import prompt_messages
from .validation import generation_validation, load_generation_validation

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

def training_example(tokenizer, row: dict, max_length: int) -> dict[str, torch.Tensor]:
    messages = prompt_messages(row["prompt"], row["schema"])
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    answer = json.dumps(row["answer"], ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    messages.append({"role": "assistant", "content": answer})
    tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    if tokens[:len(prompt)] != prompt:
        raise ValueError(f"{row['id']}: the tokenized prompt is not a prefix of the training example")

    # Include the end-of-answer token in the loss and drop the following separator.
    end = tokens.index(tokenizer.eos_token_id, len(prompt)) + 1
    if end > max_length:
        raise ValueError(f"{row['id']}: training example has {end} tokens, exceeding {max_length}")
    labels = [-100] * len(prompt) + tokens[len(prompt):end]
    return {
        "input_ids": torch.tensor([tokens[:end]], dtype=torch.long),
        "labels": torch.tensor([labels], dtype=torch.long),
    }


def answer_loss(model, example, device: torch.device) -> tuple[torch.Tensor, int]:
    target_tokens = example["labels"].ne(-100).sum().item()
    # Keep the position just before the answer so it predicts the first target.
    # Transformers shifts the labels internally and ignores the final position.
    keep = target_tokens + 1
    with torch.autocast("cuda", dtype=torch.float16): #WIM: autocast
        loss = model(
            input_ids=example["input_ids"].to(device), #WIM
            labels=example["labels"][:, -keep:].to(device), #WIM
            logits_to_keep=keep, #WIM
            use_cache=False,
        ).loss
    return loss, target_tokens


@torch.inference_mode()
def validation_loss(model, examples, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for example in examples:
        loss, tokens = answer_loss(model, example, device)
        total_loss += loss.item() * tokens
        total_tokens += tokens
    model.train()
    return total_loss / total_tokens


def learning_rate_for_update(initial, decay, completed, total_steps):
    if decay is None or completed < decay["hold_updates"]:
        return initial
    fraction = (completed - decay["hold_updates"] + 1) / (total_steps - decay["hold_updates"])
    return decay["min_learning_rate"] + (initial - decay["min_learning_rate"]) * (1 + cos(pi * fraction)) / 2


def run(args) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA GPU available to PyTorch.")
    if args.output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.output_dir}")
    config_text = args.config.read_text(encoding="utf-8")
    config = tomllib.loads(config_text)
    set_seed(config["seed"])
    rng = Random(config["seed"])
    generation_manifest = getattr(args, "generation_validation", None)
    if generation_manifest is not None and args.eval_every is None:
        raise ValueError("Generation validation requires --eval-every")

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=args.cache_dir)
    rows = load_split(args.data_dir, "train")
    examples = [training_example(tokenizer, row, config["max_sequence_length"]) for row in rows]
    total_steps = len(examples) * config["epochs"]
    initial_lr = config["learning_rate"]
    decay = config.get("cosine_decay")
    if decay is not None and (
        type(decay["hold_updates"]) is not int or not 0 <= decay["hold_updates"] < total_steps
        or not 0 <= decay["min_learning_rate"] <= initial_lr
    ):
        raise ValueError("Cosine decay requires hold_updates below the update budget and a valid minimum LR")
    validation = []
    generation_groups = None
    if args.eval_every is not None:
        validation_rows = load_split(args.data_dir, "validation")
        validation = [
            training_example(tokenizer, row, config["max_sequence_length"])
            for row in validation_rows
        ]
        if generation_manifest is not None:
            generation_groups, max_new_tokens = load_generation_validation(generation_manifest, validation_rows)
    device = torch.device("cuda:0")
    model = get_peft_model(
        load_base_model(args.cache_dir, device),
        LoraConfig(**config["lora"], revision=REVISION, task_type=TaskType.CAUSAL_LM),
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}) #WIM
    if generation_groups is not None:
        configure_greedy_generation(model)
    model.train()
    trainable = [param for param in model.parameters() if param.requires_grad] #WIM
    optimizer = torch.optim.AdamW(trainable, lr=initial_lr)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024) #WIM
    order = list(range(len(examples)))
    losses = []
    learning_rates = []
    skipped_steps = 0
    validation_seconds = 0.0
    progress = []
    best_checkpoint = None
    best_key = None
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "lora.toml").write_text(config_text, encoding="utf-8")

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()

    def record_progress():
        nonlocal validation_seconds, best_checkpoint, best_key
        checked = perf_counter()
        previous_step = progress[-1]["attempted_steps"] if progress else 0
        recent = losses[previous_step:]
        point = {
            "attempted_steps": len(losses),
            "optimizer_steps": len(losses) - skipped_steps,
            "training_seconds": checked - started - validation_seconds,
            "interval_mean_training_loss": mean(recent) if recent else None,
        }
        if learning_rates:
            point["last_attempted_learning_rate"] = learning_rates[-1]
        if point["optimizer_steps"]:
            checkpoint = Path("checkpoints") / f"step-{point['optimizer_steps']:06d}"
            destination = args.output_dir / checkpoint
            if not destination.exists():
                destination.parent.mkdir(exist_ok=True)
                with TemporaryDirectory(dir=destination.parent) as temp_dir:
                    staged = Path(temp_dir) / "adapter"
                    model.save_pretrained(staged, save_embedding_layers=False)
                    staged.rename(destination)
            point["checkpoint"] = checkpoint.as_posix()
        point["validation_loss"] = validation_loss(model, validation, device)
        if generation_groups is not None:
            path = f"validation-predictions-{len(losses):06d}.jsonl"
            scores = generation_validation(
                model, tokenizer, generation_groups, max_new_tokens, device, args.output_dir / path,
            )
            point["generation"] = {"predictions": path, "max_new_tokens": max_new_tokens, **scores}
            natural = scores["natural"]
            withdrawn = scores["withdrawn"]
            key = (natural["exact_match"], withdrawn["target_field_match"],
                   natural["schema_compliance"], natural["strict_json"])
            if "checkpoint" in point and (best_key is None or key > best_key):
                best_key = key
                best_checkpoint = {
                    key: point[key] for key in ("optimizer_steps", "checkpoint", "validation_loss", "generation")
                }
                staged = args.output_dir / "best_checkpoint.json.tmp"
                staged.write_text(json.dumps(best_checkpoint, indent=2) + "\n", encoding="utf-8")
                staged.replace(args.output_dir / "best_checkpoint.json")
        validation_seconds += perf_counter() - checked
        progress.append(point)
        with (args.output_dir / "progress.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(point, allow_nan=False) + "\n")
        print(f"Validation at step {point['optimizer_steps']} · loss {point['validation_loss']:.4f}",
              flush=True)

    if validation:
        record_progress()
    for epoch in range(config["epochs"]):
        rng.shuffle(order)
        for index in order:
            lr = learning_rate_for_update(initial_lr, decay, len(losses) - skipped_steps, total_steps)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss, _ = answer_loss(model, examples[index], device)
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite loss on {rows[index]['id']}")
            # WIM lines 143-150
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped_steps += scaler.get_scale() < scale
            losses.append(loss.item())
            learning_rates.append(lr)
            print(f"Epoch {epoch + 1}, step {len(losses)} · {rows[index]['id']} · loss {losses[-1]:.4f}",
                  flush=True)
            if validation and (len(losses) % args.eval_every == 0 or len(losses) == total_steps):
                optimizer.zero_grad(set_to_none=True)
                record_progress()

    torch.cuda.synchronize(device)
    wall_seconds = perf_counter() - started
    elapsed = wall_seconds - validation_seconds
    optimizer_steps = len(losses) - skipped_steps
    if not optimizer_steps:
        raise RuntimeError("No optimizer steps completed.")
    report = {
        "model": MODEL,
        "revision": REVISION,
        "gpu": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "base_dtype": "fp16",
        "adapter_dtype": str(trainable[0].dtype),
        "train_examples": len(examples),
        "batch_size": 1,
        "trainable_parameters": sum(param.numel() for param in trainable),
        "sequence_lengths": [example["input_ids"].numel() for example in examples],
        "optimizer_steps": optimizer_steps,
        "skipped_steps": skipped_steps,
        "seconds": elapsed,
        "wall_seconds": wall_seconds,
        "validation_seconds": validation_seconds,
        "validation_examples": len(validation),
        "progress": progress,
        "tokens_per_second": sum(x["input_ids"].numel() for x in examples) * config["epochs"] / elapsed,
        "mean_training_loss": mean(losses),
        "step_losses": losses,
        "step_learning_rates": learning_rates,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / MIB,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / MIB,
    }
    if best_checkpoint is not None:
        report["best_checkpoint"] = best_checkpoint
    model.save_pretrained(args.output_dir / "adapter", save_embedding_layers=False)
    (args.output_dir / "training_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/lora.toml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/huggingface"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--eval-every", type=positive_int, help="Measure validation loss every N steps")
    parser.add_argument("--generation-validation", type=Path, help="Fixed generation validation manifest")
    print(json.dumps(run(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
