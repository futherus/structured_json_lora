# Structured JSON with LoRA

The [Qwen2.5 benchmark notebook](qwen2-5-1-5b-winogrande-math.ipynb) is a starting point for general-task evaluation. The structured JSON project brief specifies Qwen2.5-Coder-1.5B-Instruct for LoRA training. [Course project brief](../course-Modern-AI/raw/lectures/01_intro/project_pages/p05_json_lora.html)

## Run the structured JSON baseline on GPU

In an environment with CUDA-enabled PyTorch, install the inference dependencies and run the unadapted checkpoint against the test split.

```bash
python -m pip install -e '.[inference]'
python -m structured_json_lora.generate --split test --output-dir runs/baseline
```

The first run downloads the pinned model into `.cache/huggingface/`. Use `--cache-dir` to change that location. The run saves one raw completion per example in `predictions.jsonl` and records speed, VRAM, and evaluator scores in `metrics.json` under the output directory. Set `--split validation` to run the development split.

The baseline uses FP16, greedy decoding, and batch size 1. Latency includes prompt processing and generation after one warm-up. Tokenization and decoding are outside the timed region. The generated token count includes stop tokens emitted by the model. Peak VRAM reports PyTorch's allocated and reserved memory on the GPU, including the resident model.

## Train and evaluate the plain LoRA adapter

Using the same CUDA-enabled environment, install the training extra and run the smoke configuration.

```bash
python -m pip install -e '.[training]'
python -m structured_json_lora.train --output-dir runs/lora-smoke
python -m structured_json_lora.generate --adapter runs/lora-smoke/adapter \
    --split test --repeats 1 --output-dir runs/lora-smoke/test
```

Training uses only the train families from `data/splits.json`. The configuration is in [configs/lora.toml](configs/lora.toml). The run saves the adapter, the effective configuration, per-step loss, and peak CUDA memory. The generation command reloads the adapter and scores the held-out test examples with the same prompt template and decoding settings as the baseline.

## Measure learning on LiquidAI Structured Extraction

In the CUDA-enabled environment, prepare the pinned English subset and train with periodic validation.

```bash
python -m pip install -e '.[liquidai]'
python -m structured_json_lora.prepare_liquidai --output-dir data/liquidai-english
python -m structured_json_lora.train --data-dir data/liquidai-english \
    --config configs/liquidai-lora.toml --eval-every 24 --output-dir runs/lora-liquidai
```

The subset manifest records the source revision, family assignments, and selection counts. Training appends a row to `progress.jsonl` before the first update and after each validation interval. Each row gives optimizer steps, cumulative training seconds excluding validation, mean training loss for the interval, and token-weighted answer loss on the same validation examples. [LiquidAI dataset card](https://huggingface.co/datasets/LiquidAI/structured-extraction)

To evaluate both models with greedy generation on the fixed external test families, run:

```bash
python -m structured_json_lora.generate --data-dir data/liquidai-english \
    --split test --repeats 1 --output-dir runs/lora-liquidai/base-test
python -m structured_json_lora.generate --data-dir data/liquidai-english \
    --split test --repeats 1 --adapter runs/lora-liquidai/adapter \
    --output-dir runs/lora-liquidai/adapter-test
```

### Prepare the full multilingual corpus

```bash
python -m structured_json_lora.prepare_liquidai --full --output-dir data/liquidai-full
```

Full mode reads all languages from the pinned LiquidAI `train` split, validates the references, and measures the full Qwen token sequence without the pilot's 896-token cap. By default it reserves the matched experiment's validation families and copies its fixed test cases. The manifest records row counts, languages, and maximum sequence lengths. Use it when choosing a sequence limit for a future training config.

Add `--shortest-half` and use `--output-dir data/liquidai-half` to derive the cutoff from the median training length. The filter keeps ties at the cutoff, applies the same limit to validation, and preserves the test cases. The [half-corpus config](configs/liquidai-half-lora.toml) matches the measured 1,022-token cutoff for the pinned revision and default split.

The English-only subset uses a 962-token cutoff. The [rank-8 config](configs/liquidai-half-english-lora.toml) records the settings used in the first English half-corpus run.

```bash
python -m structured_json_lora.prepare_liquidai --full --english-only --shortest-half \
    --output-dir data/liquidai-half-english
```

## Train rank 16 and select a checkpoint by generated answers

The [rank-16 config](configs/liquidai-half-english-rank16-lora.toml) keeps the first 263 successful updates at `2e-4`, then applies cosine decay toward `2e-5` on the last planned update. If mixed precision skips an update, the next attempt reuses its learning rate.

```bash
python -m structured_json_lora.train --data-dir data/liquidai-half-english \
    --config configs/liquidai-half-english-rank16-lora.toml --eval-every 263 \
    --generation-validation data/liquidai-half-english/generation-validation.json \
    --output-dir runs/lora-liquidai-half-english-rank16
```

The [validation manifest](data/liquidai-half-english/generation-validation.json) fixes 16 natural English prompts, four per validation family sampled across sequence lengths. The [authored withdrawn-value slice](data/liquidai-half-english/withdrawn-values.jsonl) adds eight new documents using schemas from those same families. At every check, the trainer measures teacher-forced loss on the full validation split and writes raw greedy outputs and scores for both generation slices. `best_checkpoint.json` records the saved adapter with the highest natural exact match, breaking ties by withdrawn-field correctness, natural schema compliance, then natural strict JSON validity. An exact tie keeps the earlier adapter. The run also exports the final adapter under `adapter/`.

## Compare ordinary and targeted LoRA training

The matched experiment uses 24 LiquidAI source documents. One arm trains on the originals. The other replaces 18 with variants that test withdrawn values, competing identifiers, and array filtering. Both arms use the same source order, four validation examples, and 16 test cases.

```bash
python -m structured_json_lora.prepare_matched --output-dir data/liquidai-matched
for arm in ordinary targeted; do
    python -m structured_json_lora.train --data-dir "data/liquidai-matched/$arm" \
        --config configs/liquidai-lora.toml --eval-every 12 --output-dir "runs/liquidai-matched/$arm"
    python -m structured_json_lora.generate --data-dir data/liquidai-matched/ordinary \
        --split test --repeats 1 --adapter "runs/liquidai-matched/$arm/adapter" \
        --output-dir "runs/liquidai-matched/$arm/test"
done
python -m structured_json_lora.compare_matched
```

The preparation command expects the earlier `data/liquidai-english` subset and uses it to exclude previously inspected test sources. The comparison reports natural and challenge cases individually, including whether the targeted field matched.

## Evaluate on 124 fresh English documents

The [unseen manifest](data/liquidai-unseen-english/manifest.json) freezes all eligible English rows in the five published `test_unseen` families after excluding the 25 source documents used in the pilot and the 16-case comparison. The split keeps full prompts and reference answers even when the sequence exceeds 962 tokens. Its single training row is used to warm up generation.

To rebuild the evaluation data in a separate directory, run `python -m structured_json_lora.prepare_unseen --output-dir data/liquidai-unseen-english-rebuilt`. To evaluate the frozen data, use the same CUDA environment and cached base checkpoint for each arm.

```bash
data_dir=data/liquidai-unseen-english
run_dir=runs/liquidai-unseen-english
evaluate() {
    local arm=$1
    shift
    python -m structured_json_lora.generate --data-dir "$data_dir" --split test \
        --repeats 1 --max-new-tokens 384 --progress --output-dir "$run_dir/$arm" "$@"
}
evaluate base
evaluate rank8 --adapter runs/lora-liquidai-half-english/adapter
evaluate rank16 --adapter runs/lora-liquidai-half-english-rank16/checkpoints/step-001052
python -m structured_json_lora.compare_unseen --data-dir "$data_dir" --run-dir "$run_dir"
```

The comparison reports valid JSON, schema compliance, exact match, and token-cap hits overall and by family. It also records which documents gained or lost exact matches. The 384-token generation cap is shared across all three arms and gives the longer documents room for complete answers.

## Score saved JSON completions

The evaluator uses the JSONSchemaBench metrics from EleutherAI's evaluation harness. It preserves the upstream Markdown-fence handling and reports JSON validity and schema compliance for each completion and across all rows. These metrics measure syntax and schema adherence. Reference-answer exact match requires a separate metric. [Pinned upstream scorer](https://github.com/EleutherAI/lm-evaluation-harness/blob/f9472c4d5583479e7fc7682683c73aa04661d38e/lm_eval/tasks/jsonschema_bench/metrics.py)

Save one prediction per line in a JSONL file.

```jsonl
{"id":"example-1","schema":{"type":"object","required":["quantity"],"properties":{"quantity":{"type":"integer"}}},"raw_completion":"```json\n{\"quantity\":2}\n```"}
```

From this directory, install the package into your Python environment and score the file.

```bash
python -m pip install -e .
python -m structured_json_lora.evaluate predictions.jsonl > scores.json
```

## Run the notebook locally

From the workspace root, use Python 3.12–3.14 and start Jupyter in the project directory. The pinned llama.cpp CPU wheel supports Linux x86-64 and ARM64, Apple Silicon, and Windows x86-64. The commands below use a Unix shell. [llama-cpp-python CPU wheels](https://abetlen.github.io/llama-cpp-python/whl/cpu/llama-cpp-python/)

```bash
cd structured_json
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m notebook qwen2-5-1-5b-winogrande-math.ipynb
```

If Debian or Ubuntu reports that `ensurepip` is missing, install the `python3-venv` package for your Python version. If your system Python already has pip, you can also create the environment with `python3 -m venv --without-pip .venv` and install the requirements with `python3 -m pip --python .venv install -r requirements.txt`. [pip environment option](https://pip.pypa.io/en/stable/topics/python-option/)

Select the Python 3 kernel and run all cells. The first run needs internet access to download the 824 MB Q3_K_M GGUF of the Qwen2.5-1.5B base model and the public dataset files. Downloads go into `.cache/huggingface/`. Set `HF_HUB_OFFLINE=1` before starting Jupyter to use a fully populated cache offline. [GGUF files](https://huggingface.co/tensorblock/Qwen2.5-1.5B-GGUF/tree/main) · [Hugging Face Hub cache settings](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables)

The default run samples five rows per task on CPU with seed 42. Set `LIMIT = None` in the first cell to use all labeled evaluation rows. A full MATH run can take substantially longer on CPU. Per-example JSONL and `summary.json` go under `qwen25-results/sample-5/seed-42/` by default or `qwen25-results/full/seed-42/` for a full run.

WinoGrande uses `winogrande_xl` training examples for five-shot prompts and the validation split for scoring. MATH uses four short algebra training examples for prompts and the test splits of all seven subjects for scoring. MATH rows without an extractable boxed reference count as misses and are tracked in `math_ungradable`. The scores in the Qwen report are reference values. This local run uses a public quantization and its own few-shot examples and sample. [WinoGrande](https://huggingface.co/datasets/allenai/winogrande) · [MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math) · [Qwen2.5 technical report](https://arxiv.org/abs/2412.15115)
