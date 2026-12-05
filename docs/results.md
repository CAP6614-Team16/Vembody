# Results: Gemma 4 12B and 31B, stock vs fine-tuned

All 84 benchmark tasks (evaluation 60, development 12, demonstration 12), one trial each.
Every model runs on llama.cpp (Q8_0, one H100 PCIe 80 GB) with thinking off, no time limit,
exact-solver labels, and the same prompt (`vembody.models.prompts`, including
`instruction_rule`). Stock models use `configs/models/lmstudio.yaml` (JSON schema, full image).
Fine-tunes use `configs/models/lmstudio-sft.yaml` (280 image soft tokens). There were no
infrastructure failures.

The fine-tunes are bf16 LoRAs (rank 16, vision and language layers), trained for one epoch on
11,199 examples from `scripts/generate_sft_data.py` (800 episodes, benchmark boards excluded).
Every target follows the instruction's verb. Every move is proven from the board by one clue,
by a chain through proven mines, or by two clues together, and is checked against the true mine
layout. Training took 2.4 h for 12B and 4.4 h for 31B, with final eval loss 0.0127 and 0.0110.
The training prompts predate `instruction_rule`; the field is added only at evaluation.

| model | T1 | T2 | T3 | T4 | total | evaluation | development | demonstration | eval wall | tokens/step | board read |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma-4-12b stock | 23/28 | 2/28 | 1/14 | 0/14 | 26/84 | 17/60 | 4/12 | 5/12 | 111 min | ~1,000 | 0.69–0.92 |
| gemma-4-31b stock | 28/28 | 17/28 | 5/14 | 3/14 | 53/84 | 36/60 | 8/12 | 9/12 | 226 min | ~800 | 0.71–0.94 |
| gemma-4-12b fine-tuned | 28/28 | 13/28 | 1/14 | 3/14 | 45/84 | 33/60 | 6/12 | 6/12 | 16 min | ~175 | 1.00 |
| gemma-4-31b fine-tuned | 28/28 | 14/28 | 4/14 | 4/14 | 50/84 | 37/60 | 7/12 | 6/12 | 35 min | ~175 | 1.00 |

Board read is the mean cell accuracy of the board the model writes out, across tiers.

By template (successes out of 7):

| template | 12b stock | 31b stock | 12b fine-tuned | 31b fine-tuned |
|---|---|---|---|---|
| T1-01..04 | 7/5/5/6 | 7/7/7/7 | 7/7/7/7 | 7/7/7/7 |
| T2-01 | 0 | 3 | 4 | 5 |
| T2-02 | 0 | 7 | 5 | 4 |
| T2-03 | 1 | 3 | 1 | 0 |
| T2-04 | 1 | 4 | 3 | 5 |
| T3-01 | 1 | 5 | 1 | 4 |
| T3-02 | 0 | 0 | 0 | 0 |
| T4-01 | 0 | 3 | 3 | 4 |
| T4-02 | 0 | 0 | 0 | 0 |

## Findings

- **Fine-tuned 31B matches stock 31B on the held-out evaluation split** (37/60 vs 36/60). It
  runs about 6.5× faster (35 vs 226 min) and writes about 175 tokens per step instead of
  about 800.
- **Fine-tuned 12B nearly doubles stock 12B** (45 vs 26 of 84). It comes within 3 of stock 31B
  on evaluation (33 vs 36) at 1/14 of the stock 12B wall time.
- **Fine-tuning removes perception errors.** Both fine-tunes copy the board perfectly. Both
  stock models misread 6–30% of cells.
- **T3-02 and T4-02 are unsolved by every model.**

## Limitations

Across all 84, fine-tuned 31B trails stock 31B by 3 tasks, lost on T2-02 (4 vs 7) and
T2-03 (0 vs 3). These tasks need multi-clue deductions. The fine-tunes read the board
correctly but write reasoning that has the form of the training targets without their logic.
They treat cells as proven mines when the board proves nothing about them. Some conclusions
contradict themselves. Occasionally they fall back to an invalid single-clue count. Of
fine-tuned 31B's 34 failures, 25 cite a "proven" mine and 16 use the two-clue comparison. 17
end on a revealed mine and 4 on a flagged safe cell. Fine-tuned 12B fails the same way.

The likely cause is the training targets. They state only the conclusion of the deduction,
in one sentence. Stock 31B reasons at length and can check its work. Targets that show the
intermediate working (each clue's hidden cells and remaining mine count, then the comparison),
along with more multi-clue examples and longer training, are the natural next steps.
