# Project instructions

1. Update [DEVLOG.md](DEVLOG.md) before finishing work that changes the dataset, splits, prompts, scoring, or model setup, or produces a meaningful experiment result. Add a short dated entry with the decision or result, its rationale, and any relevant artifact paths. Record failed runs when they affect the next step.
2. Keep related schemas together when assigning data splits. Use validation for tuning and keep the held-out test families fixed for the final comparison.
3. Use plain LoRA for the first training run. Compare the base checkpoint and adapter with the same prompt format, precision, and unconstrained decoding settings.
4. For multi-hour LoRA training runs, save a reloadable adapter checkpoint at every scheduled validation check after training begins. Store each checkpoint separately under its optimizer step and record its path alongside the validation metrics so earlier and later checkpoints can be compared.
