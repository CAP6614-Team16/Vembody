# Fine-tuning

bf16 LoRA fine-tuning (rank 16, vision and language layers) on solver-labelled Minesweeper
screenshots. Uses its own venv (`.venv-train`, setup at the top of `requirements.txt`).

1. Download the base model:
   `.venv-train/bin/hf download google/gemma-4-12B-it --local-dir <models>/gemma-4-12B-it`
2. Generate data (project venv, ~4 min):
   `python scripts/generate_sft_data.py --episodes 800 --out data/sft`
3. Train (one epoch, resumes from the last checkpoint when rerun):
   `.venv-train/bin/python training/train_lora.py --model <models>/gemma-4-12B-it --out runs/lora-12b --vision`
   31B in bf16 on one 80 GB GPU needs `--batch 1`. `--limit 200 --max-steps 30` does a quick
   smoke run. On one H100, 12B takes ~2.4 h and 31B ~4.4 h.
4. Export to GGUF (Q8_0 plus the vision projector):
   `.venv-train/bin/python training/export_gguf.py --model <models>/gemma-4-12B-it --adapter runs/lora-12b/adapter --out <models>/gemma-4-12B-it-minesweeper-GGUF`
5. Serve it with thinking off (LM Studio, or `llama-server --jinja --chat-template-kwargs
   '{"enable_thinking":false}'`), set `VEMBODY_LMSTUDIO_MODEL`, and evaluate with
   `configs/models/lmstudio-sft.yaml`.

Training prompts come from `vembody.models.prompts`, so regenerate the data after any
prompt change. The released fine-tunes were trained before `instruction_rule` was added to
the prompt and are evaluated with it; see `docs/results.md`.
