# RoBERTa-base + LoRA Adapter (Sarcasm Detection)

- **Base Model:** `roberta-base`
- **PEFT Method:** LoRA (`r=8`, `lora_alpha=16`, `lora_dropout=0.1`, `target_modules=["query", "value"]`)
- **Trainable Parameters:** `887,042` (`0.71%` of total parameters)
- **Held-out Test Performance (N = 4,276):** Accuracy `91.65%`, Macro-F1 `91.57%`, ROC-AUC `98.01%`
- **Adapter Footprint:** `6.79 MB` (vs `478.91 MB` Full Fine-Tuning)
