"""Generate supervised fine-tuning examples from solver play on fresh boards.

Each example is a screenshot with the same prompt used at inference, and a target
reply with the board copy, the clue(s) that prove the move, and the action. Only
provable moves are used as targets, and the target always follows the instruction's
verb (reveal or flag). Moves may need one clue, a chain through proven mines, or two
clues together. Benchmark boards are skipped.

    python scripts/generate_sft_data.py --episodes 800 --out data/sft
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import replace
from pathlib import Path

from vembody.actions import action_from_dict
from vembody.benchmark.environment import prepare
from vembody.benchmark.labels import visible_board
from vembody.minesweeper.deduce import cell_name, deductions
from vembody.minesweeper.screen import MinesweeperScreen
from vembody.models.prompts import PROMPT_VERSION, SYSTEM_PROMPT, task_prompt
from vembody.results import StepResult
from vembody.tasks import load_task

SIZES = [(5, 5, 3), (6, 6, 5), (7, 7, 7), (8, 8, 9), (9, 9, 10), (9, 9, 12)]
# small boards give fewer examples per game
SIZE_WEIGHTS = [4, 3, 2, 1.5, 1, 1]
PLAY = "Reveal every safe cell without revealing a mine."
RECOVERY = 0.2  # share whose history ends with a repeated action that changed nothing
SEED_OFFSET = 100_000  # keeps seeds away from the benchmark generator's
BENCHMARK = Path("tasks/benchmark")
TEMPLATE = BENCHMARK / "development/t4-01.yaml"


def benchmark_boards() -> set:
    """Visible starting boards of every benchmark task, to keep them out of training."""
    return {
        visible_board(prepare(load_task(path))).cells for path in sorted(BENCHMARK.glob("*/*.yaml"))
    }


def click(screen: MinesweeperScreen, cell, kind: str) -> dict:
    px, py = screen.cell_center(cell)
    return {
        "type": kind,
        "x": round(px / (screen.width - 1), 3),
        "y": round(py / (screen.height - 1), 3),
    }


def wasted_action(rng, screen: MinesweeperScreen, board) -> dict:
    """A click that changes nothing: on an opened cell or off the grid."""
    opened = [
        (r, c) for r, row in enumerate(board) for c, cell in enumerate(row) if cell not in "#F"
    ]
    if opened and rng.random() < 0.6:
        return click(screen, rng.choice(opened), "click")
    return {"type": rng.choice(["click", "right_click"]), "x": round(rng.random(), 3), "y": 0.01}


SAFE = [
    "Reveal one hidden cell that is guaranteed safe.",
    "Reveal a cell that is provably safe.",
    "Click one hidden cell that cannot contain a mine.",
    "Open one cell that the numbers prove is safe.",
]
MINE = [
    "Flag one hidden cell that is guaranteed to contain a mine.",
    "Flag a cell that is provably a mine.",
    "Right-click one hidden cell that must hold a mine.",
    "Mark one cell that the numbers prove is a mine.",
]
SIDES = {"to the right of": (0, 1), "to the left of": (0, -1), "above": (-1, 0), "below": (1, 0)}


def names(cells) -> str:
    return " ".join(cell_name(c) for c in sorted(cells))


def deduce_all(board) -> dict:
    """Map provable hidden cells to (action, reason), using more than one clue when needed.

    Starts from single-clue deductions, then repeats until nothing new is found: clues count
    proven mines as flagged (chains), and a clue whose hidden cells are a subset of another's
    proves the rest of the larger one (two-clue subsets).
    """
    found = dict(deductions(board))
    rows, cols = len(board), len(board[0])
    while True:
        mines = {c for c, (kind, _) in found.items() if kind == "right_click"}
        clues = []
        for r in range(rows):
            for c in range(cols):
                if not board[r][c].isdigit():
                    continue
                near = [
                    (a, b)
                    for a in range(r - 1, r + 2)
                    for b in range(c - 1, c + 2)
                    if (a, b) != (r, c) and 0 <= a < rows and 0 <= b < cols
                ]
                flags = sum(board[a][b] == "F" for a, b in near)
                proven = {n for n in near if n in mines and board[n[0]][n[1]] == "#"}
                hidden = frozenset(n for n in near if board[n[0]][n[1]] == "#" and n not in found)
                need = int(board[r][c]) - flags - len(proven)
                if hidden:
                    note = f" (with {names(proven)} proven mines)" if proven else ""
                    name = f"{cell_name((r, c))}={board[r][c]}{note}"
                    text = f"{name} needs {need} more among {names(hidden)}"
                    clues.append((hidden, need, text))
        new = {}
        for cells, need, text in clues:  # one clue, after proven mines
            if need in (0, len(cells)):
                kind = "click" if need == 0 else "right_click"
                for cell in cells:
                    new.setdefault(
                        cell, (kind, f"{text}, so {'none' if need == 0 else 'all'} are mines")
                    )
        for a_cells, a_need, a_text in clues:  # two clues, one inside the other
            for b_cells, b_need, b_text in clues:
                if not a_cells < b_cells:
                    continue
                rest, left = b_cells - a_cells, b_need - a_need
                if left in (0, len(rest)):
                    kind = "click" if left == 0 else "right_click"
                    reason = (
                        f"{a_text}; {b_text}; those are all among the second's, so "
                        f"{names(rest)} hold {left}, so {'none' if left == 0 else 'all'} are mines"
                    )
                    for cell in rest:
                        new.setdefault(cell, (kind, reason))
        new = {c: v for c, v in new.items() if c not in found}
        if not new:
            return found
        found.update(new)


def landmarks(board, mines) -> list[list]:
    """Lists of (instruction, cell, kind, summary): corners, and cells beside a unique number."""
    rows, cols, corners, beside = len(board), len(board[0]), [], []

    def verb(cell):
        return ("Reveal", "click") if cell not in mines else ("Flag", "right_click")

    for name, cell in {
        "top-left": (0, 0),
        "top-right": (0, cols - 1),
        "bottom-left": (rows - 1, 0),
        "bottom-right": (rows - 1, cols - 1),
    }.items():
        if board[cell[0]][cell[1]] == "#":
            v, kind = verb(cell)
            corners.append(
                (
                    f"{v} the {name} corner cell.",
                    cell,
                    kind,
                    f"The {name} corner cell is {cell_name(cell)}.",
                )
            )
    numbers = [(r, c) for r in range(rows) for c in range(cols) if board[r][c].isdigit()]
    for r, c in numbers:
        n = board[r][c]
        if sum(board[a][b] == n for a, b in numbers) != 1:
            continue
        for side, (dr, dc) in SIDES.items():
            cell = (r + dr, c + dc)
            if 0 <= cell[0] < rows and 0 <= cell[1] < cols and board[cell[0]][cell[1]] == "#":
                v, kind = verb(cell)
                beside.append(
                    (
                        f"{v} the hidden cell directly {side} the only revealed {n}.",
                        cell,
                        kind,
                        f"The only revealed {n} is {cell_name((r, c))}; the cell "
                        f"directly {side} it is {cell_name(cell)}.",
                    )
                )
    return [group for group in (corners, beside) if group]


def choose(rng, board, moves, mines):
    """Pick (instruction, cell, kind, summary) for one example; the target follows the verb.

    20% name a cell by coordinates, 10% by a landmark, 25% ask for any safe cell or any mine,
    and the rest ask for full play, which reveals when a safe cell is provable.
    """
    safe = sorted(c for c, (k, _) in moves.items() if k == "click")
    flag = sorted(c for c, (k, _) in moves.items() if k == "right_click")
    roll = rng.random()
    if roll < 0.2:
        cell = rng.choice(sorted(moves))
        kind, name = moves[cell][0], cell_name(cell)
        v = "Reveal" if kind == "click" else "Flag"
        return (
            f"{v} the cell in row {name[0]}, column {name[1:]}.",
            cell,
            kind,
            f"The instruction names {name}: row {name[0]}, column {name[1:]}.",
        )
    if roll < 0.3 and (groups := landmarks(board, mines)):
        return rng.choice(rng.choice(groups))
    if roll < 0.55 and (safe if roll < 0.45 else flag):
        pool, phrases = (safe, SAFE) if roll < 0.45 else (flag, MINE)
        cell = rng.choice(pool)
        v = "reveal" if pool is safe else "flag"
        return (
            rng.choice(phrases),
            cell,
            moves[cell][0],
            f"{moves[cell][1]}; {v} {cell_name(cell)}.",
        )
    cell = rng.choice(safe or flag)
    v = "reveal" if safe else "flag"
    return PLAY, cell, moves[cell][0], f"{moves[cell][1]}; {v} {cell_name(cell)}."


def example(rng, screen, board, moves, history, template) -> dict:
    """Build one (instruction, history, target) triple for a provable move."""
    instruction, cell, kind, summary = choose(rng, board, moves, screen.game.mines)
    history = list(history)
    if rng.random() < RECOVERY:
        miss = wasted_action(rng, screen, board)
        repeats = rng.choice([1, 2, 3, 5, 10, 20, 40])  # shown as one entry with "times"
        history += [StepResult(observation=None, action=action_from_dict(miss))] * repeats
    target = {
        "board": [" ".join(row) for row in board],
        "reasoning_summary": summary,
        "action": click(screen, cell, kind),
    }
    task = replace(template, instruction=instruction)
    return {
        "system": SYSTEM_PROMPT,
        "prompt": task_prompt(task, history),
        "response": json.dumps(target),
    }


def episode(seed: int, template, excluded: set, images: Path) -> list[dict]:
    """Play one board with random provable moves; guess a safe cell only when none is provable."""
    rng = random.Random(seed)
    rows, cols, mines = rng.choices(SIZES, weights=SIZE_WEIGHTS)[0]
    screen = MinesweeperScreen(rows, cols, mines, seed=seed, benchmark=True, grid_labels=True)
    game = screen.game
    game.reveal((rng.randrange(rows), rng.randrange(cols)))
    history, examples = [], []
    while game.status == "playing":
        board = visible_board(screen).cells
        moves = deduce_all(board)
        assert all((k == "right_click") == (c in game.mines) for c, (k, _) in moves.items())
        if moves:
            if board not in excluded:
                record = example(rng, screen, board, moves, history, template)
                path = images / f"{seed}-{len(history):03d}.png"
                screen.screenshot().save(path)
                examples.append({"id": path.stem, "seed": seed, "image": path.name, **record})
            cell = rng.choice(sorted(moves))
            kind = moves[cell][0]
        else:
            safe = [
                (r, c)
                for r in range(rows)
                for c in range(cols)
                if board[r][c] == "#" and (r, c) not in game.mines
            ]
            cell, kind = rng.choice(safe), "click"
        action = click(screen, cell, kind)
        history.append(StepResult(observation=None, action=action_from_dict(action)))
        game.reveal(cell) if kind == "click" else game.toggle_flag(cell)
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--episodes", type=int, default=800)
    parser.add_argument("--val-share", type=float, default=0.1)
    parser.add_argument("--out", type=Path, default=Path("data/sft"))
    args = parser.parse_args()

    template = load_task(TEMPLATE)
    excluded = benchmark_boards()
    images = args.out / "images"
    images.mkdir(parents=True, exist_ok=True)
    val_episodes = max(1, round(args.episodes * args.val_share))
    counts = {}
    for split, seeds in (
        ("val", range(SEED_OFFSET, SEED_OFFSET + val_episodes)),
        ("train", range(SEED_OFFSET + val_episodes, SEED_OFFSET + args.episodes)),
    ):
        with (args.out / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            counts[split] = 0
            for seed in seeds:
                for record in episode(seed, template, excluded, images):
                    handle.write(json.dumps(record) + "\n")
                    counts[split] += 1
    meta = {"prompt_version": PROMPT_VERSION, "episodes": args.episodes, "examples": counts}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {counts['train']} train and {counts['val']} val examples to {args.out}")


if __name__ == "__main__":
    main()
