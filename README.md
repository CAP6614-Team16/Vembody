# Vembody

A benchmark and harness for vision-language agents that play Minesweeper from screenshots alone.
The model sees the game window and a text instruction and replies with one mouse action. The
harness executes the action, grades it against the private game state and logs everything.
We evaluate Gemma 4 12B and 31B, stock and LoRA fine-tuned.

## Layout

| Path | Contents |
|---|---|
| `src/vembody/` | the package: game, sandbox, agent loop, model adapters, grading, metrics, CLI |
| `tasks/benchmark/` | the 84 frozen benchmark tasks: `evaluation` (60), `development` (12), `demonstration` (12) |
| `data/benchmark/pilot/` | reference screenshots of the development and demonstration boards |
| `configs/models/` | model endpoint profiles (`lmstudio.yaml` stock, `lmstudio-sft.yaml` fine-tuned) |
| `scripts/` | benchmark generation and checks, fine-tuning data, Kaggle packaging |
| `training/` | LoRA training and GGUF export |
| `notebooks/` | Kaggle notebooks for the UI-Mate-9B baseline |
| `runs/` | raw benchmark runs and training logs (not in Git) |

## Models and checkpoints

No model weights are included. The link in `Link_to_Models.txt`, supplied with this
submission, holds:

- `models/lmstudio-community/`: the stock Gemma 4 12B-IT and 31B-IT GGUFs (Q8_0 plus the BF16
  vision projector), served for the stock runs;
- `models/vembody/`: the two fine-tuned GGUFs, served for the fine-tuned runs;
- `runs/lora-12b/adapter` and `runs/lora-31b/adapter`: the trained LoRA adapters;
- `runs/`: the four evaluation runs behind the results below, and the training logs.

Retraining also needs the base Gemma 4 12B-IT and 31B-IT weights in Hugging Face format, which
are not in the link. Please download them seperatly.

With the fine-tuned GGUFs you can skip training and export and go straight to evaluation.
To export an adapter yourself, which also needs the base weights, clone llama.cpp into `.tools/llama.cpp`. `training/export_gguf.py` runs its
`convert_hf_to_gguf.py` inside `.venv-train`, which already has the packages it needs:

    git clone https://github.com/ggml-org/llama.cpp .tools/llama.cpp

## Setup

Python 3.10 or newer:

    python -m pip install -r requirements/benchmark-runtime.txt -e ".[analysis]"

Try it without a model: play the game in a browser (`python -m vembody play`), or replay a
scripted episode (`python -m vembody run --task tasks/minesweeper-example.yaml`).

## The benchmark

Twelve task templates in four tiers, each on a fixed starting board:

| ID | Tier | Instruction | Board | Steps |
|---|---|---|---|---:|
| T1-01 | Grounding | Reveal the cell in row C, column 5. | 9x9, 10 mines | 3 |
| T1-02 | Grounding | Flag the cell in row G, column 2. | 9x9, 10 mines | 3 |
| T1-03 | Grounding | Reveal the hidden cell directly to the right of the only revealed 3. | 9x9, 10 mines | 3 |
| T1-04 | Grounding | Reveal the top-right corner cell. | 9x9, 10 mines | 3 |
| T2-01 | One deduction | Reveal one hidden cell that is guaranteed safe. | 9x9, 10 mines | 3 |
| T2-02 | One deduction | Flag one hidden cell that is guaranteed to contain a mine. | 9x9, 10 mines | 3 |
| T2-03 | Two clues combined | Reveal one hidden cell that is guaranteed safe. | 9x9, 10 mines | 3 |
| T2-04 | Subset deduction | Reveal one hidden cell that is guaranteed safe. | 9x9, 10 mines | 3 |
| T3-01 | Partial solve | Flag every mine among the hidden cells touching the yellow outlined region. | 9x9, 10 mines | 20 |
| T3-02 | Partial solve | Make 10 safe reveal moves without losing. | 9x9, 10 mines | 25 |
| T4-01 | Full game | Reveal every safe cell without revealing a mine. | 5x5, 3 mines | 40 |
| T4-02 | Full game | Reveal every safe cell without revealing a mine. | 9x9, 10 mines | 120 |

How each tier is graded:

- **T1:** succeeds only if the exact requested change is made and no other cell changes.
- **T2:** decided on the first action that changes the board. That action must be the
  requested type, and the target must be provable from the starting board. A lucky reveal of a
  cell that happens to be safe still fails.
- **T3-01:** flag every outlined mine without flagging a safe cell.
- **T3-02:** make 10 reveals, each one provably safe when it is made.
- **T4:** win the game.

The T2 and T3 starting boards are certified by the solver in `src/vembody/benchmark/certify.py`,
and are graded with the exact labeller (`--label-provider exact`). That labeller marks each
hidden cell as provably safe, provably a mine, or undetermined, using only the visible numbers
and the mine count.

The model gets the instruction, the screenshot and its own last five actions, never the hidden
board. Stock models must reply in a fixed JSON format (a schema): a copy of the board, a short
reasoning summary, and one action in normalized coordinates.

To regenerate the boards, run `python scripts/prepare_benchmark.py`, then
`python scripts/export_benchmark_assets.py`. To verify them, run
`python scripts/check_benchmark.py --output artifacts/check`.

## Running a model

Any OpenAI-compatible vision server works. For example, LM Studio or llama.cpp with thinking
turned off:

    llama-server -m gemma-4-31B-it-Q8_0.gguf --mmproj mmproj-gemma-4-31B-it-BF16.gguf \
        --port 1234 -c 8192 -ngl 999 --jinja --chat-template-kwargs '{"enable_thinking":false}'

Point Vembody at it, then run one split as a named experiment:

    export VEMBODY_LMSTUDIO_BASE_URL=http://127.0.0.1:1234/v1
    export VEMBODY_LMSTUDIO_MODEL=gemma-4-31b-stock VEMBODY_LMSTUDIO_API_KEY=local
    python -m vembody eval --tasks tasks/benchmark/evaluation --split evaluation --model http \
        --model-config configs/models/lmstudio.yaml --label-provider exact --trials 1 \
        --name gemma-4-31b-stock-evaluation
    python -m vembody analyze runs/gemma-4-31b-stock-evaluation --out results/

Use `configs/models/lmstudio-sft.yaml` for the fine-tuned models.

The other `--model` choices are:

- `mock`: replays the actions listed in the task.
- `random` and `random-cell`: lower baselines that click at random.
- `solver`: a reference player that reads the board perfectly.
- `ui-mate`: the UI-Mate-9B adapter.

Each experiment folder in `runs/` holds the following files:

| File | Contents |
|---|---|
| `manifest.json` | config, git commit, command line, task hashes |
| `episodes.jsonl` | one row of metrics per episode |
| `logs/<task>/trial_000.jsonl` | every step: raw model reply, parsed action, execution, grading |
| `screenshots/` | the exact image the model saw at each step |

The per-episode metrics are:

- `success` and `progress` (the share of safe cells revealed);
- `mine_hit`, `flags_correct` and `flags_wrong`;
- invalid, ineffective and off-grid actions;
- `board_read_accuracy` (how much of the board the model copied correctly);
- latency and token counts, and `termination_reason`.

`analyze` adds 95% Wilson intervals for success and bootstrap intervals for progress.

## Fine-tuning

The fine-tunes are bf16 LoRAs (rank 16) on the vision and language layers. Training uses its
own environment, `.venv-train`; the setup commands are at the top of `training/requirements.txt`.

1. Generate the training data (about 4 minutes):
   `python scripts/generate_sft_data.py --episodes 800 --out data/sft`.
   This plays 800 fresh boards with a solver and excludes the benchmark boards. Each example is
   a screenshot, an instruction and a target reply. The target copies the board, gives the proof
   and takes the action. Moves can need one clue, a chain through mines that are already
   proven, or two clues together. The target always follows the instruction's verb.
2. Train (one epoch; rerun the same command to resume from the last checkpoint):
   `.venv-train/bin/python training/train_lora.py --model <models>/gemma-4-12B-it --out runs/lora-12b --vision`.
   For 31B on one 80 GB GPU, add `--batch 1`. On one H100, 12B takes about 2.4 h and 31B about
   4.4 h.
3. Export to GGUF:
   `.venv-train/bin/python training/export_gguf.py --model <models>/gemma-4-12B-it --adapter runs/lora-12b/adapter --out <models>/gemma-4-12B-it-minesweeper-GGUF`.
   This writes Q8_0 weights and the vision projector.

The training prompts come from `src/vembody/models/prompts.py`, so regenerate the data after
any prompt change.

### Final configuration and seeds

| Setting | Value |
|---|---|
| Training data | 800 episodes, seeds offset by 100,000 from the benchmark generator; 10% held out by seed for validation; 11,199 train / 1,271 validation examples |
| LoRA | bf16 base, rank 16, alpha 16, dropout 0, attention and MLP modules |
| Optimizer | 8-bit AdamW, learning rate 2e-4, cosine schedule, 5% warmup, weight decay 0 |
| Batch | effective 8 (12B: 8 x 1; 31B: `--batch 1`, 1 x 8 accumulation) |
| Length and epochs | max 4,096 tokens, 1 epoch (1,400 steps), final adapter used |
| Seeds | training seed 0, LoRA init seed 0, evaluation base seed 0 with one trial |
| Serving | llama.cpp, Q8_0 with BF16 projector, thinking off, context 8,192, temperature 0, top-p 0.95, 180 s per call |
| Stock vs fine-tuned | `lmstudio.yaml`: JSON schema, full image, 4,096 reply tokens; `lmstudio-sft.yaml`: no schema, 280 image soft tokens, 2,048 reply tokens |

These defaults are built into `train_lora.py`, `generate_sft_data.py` and the two model configs,
so the commands above reproduce them. Final validation loss was 0.0127 (12B) and 0.0110 (31B).

## UI-Mate-9B on Kaggle

`--model ui-mate` adapts UI-Mate-9B's native action format to the harness. It is an adapted
baseline that uses only the current screenshot, not a reproduction of the authors' full-history
evaluation. The pinned weights and llama.cpp revision are in `configs/kaggle-ui-mate.json`.

To run it on Kaggle:

1. Build the source bundle: `python scripts/package_kaggle.py`, which writes
   `artifacts/vembody-kaggle.zip`.
2. Upload the bundle as a private Kaggle dataset.
3. Run `notebooks/kaggle-build-runtime-t4.ipynb` once to build a reusable llama.cpp runtime,
   `vembody-runtime-t4.zip`. Use GPU T4 x2 with Internet enabled.
4. Attach the source bundle and the runtime to `notebooks/kaggle-ui-mate-q6.ipynb` and run all
   cells.

`MODE` selects grounding checks or autonomous play. The result ZIP holds the summaries, logs
and screenshots.
