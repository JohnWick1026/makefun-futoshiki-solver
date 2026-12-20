#!/usr/bin/env python3
"""Tests for the Futoshiki solver.  Run: python3 tests/test_entry.py"""

import os
import random
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import main  # noqa: E402

# Public sample, as a flat token stream parsed as: T, then per puzzle
# N K, then N*N grid values, then K*4 constraint values.  That gives
# givens 3 at (1,0) and 4 at (2,0), and constraints (0,0)<(0,1),
# (0,1)<(0,2), (0,2)<(0,3), (1,2)<(1,3), (2,3)<(2,2), (3,1)<(3,0),
# which the expected output satisfies.
SAMPLE_TOKENS = (
    "1 4 6 0 0 0 0 3 0 0 0 4 0 0 0 0 0 0 0 0 "
    "0 0 1 0 1 0 2 0 2 0 3 1 2 1 3 2 3 2 2 3 1 3 0"
)
SAMPLE_INPUT = """\
1
4 6
0 0 0 0
3 0 0 0
4 0 0 0
0 0 0 0
0 0 0 1
0 1 0 2
0 2 0 3
1 2 1 3
2 3 2 2
3 1 3 0
"""
SAMPLE_EXPECTED = "1 2 3 4\n3 4 1 2\n4 3 2 1\n2 1 4 3\n"


def check_valid(n, grid, constraints, solved):
    """solved is a Latin square respecting givens and inequalities."""
    want = set(range(1, n + 1))
    for r in range(n):
        assert set(solved[r]) == want, f"row {r} not a permutation"
        assert {solved[rr][r] for rr in range(n)} == want, \
            f"column {r} not a permutation"
    for r in range(n):
        for c in range(n):
            given = grid[r * n + c]
            if given:
                assert solved[r][c] == given, "given not preserved"
    for r1, c1, r2, c2 in constraints:
        assert solved[r1][c1] < solved[r2][c2], "inequality violated"


def random_latin_square(n, rng):
    rows = list(range(n))
    cols = list(range(n))
    syms = list(range(1, n + 1))
    rng.shuffle(rows)
    rng.shuffle(cols)
    rng.shuffle(syms)
    grid = [[syms[(rows[r] + cols[c]) % n] for c in range(n)]
            for r in range(n)]
    if rng.random() < 0.5:
        grid = [list(row) for row in zip(*grid)]
    return grid


def make_puzzle(n, rng, num_givens, num_constraints):
    """Blank cells of a solved Latin square and add true inequalities.

    The original square is always a solution, so the puzzle is solvable;
    uniqueness is not required for these generated tests.
    """
    solution = random_latin_square(n, rng)
    cells = [(r, c) for r in range(n) for c in range(n)]
    rng.shuffle(cells)
    grid = [0] * (n * n)
    for r, c in cells[:num_givens]:
        grid[r * n + c] = solution[r][c]
    pairs = []
    for r in range(n):
        for c in range(n):
            if c + 1 < n:
                pairs.append(((r, c), (r, c + 1)))
            if r + 1 < n:
                pairs.append(((r, c), (r + 1, c)))
    rng.shuffle(pairs)
    constraints = []
    for (r1, c1), (r2, c2) in pairs[:num_constraints]:
        if solution[r1][c1] < solution[r2][c2]:
            constraints.append((r1, c1, r2, c2))
        else:
            constraints.append((r2, c2, r1, c1))
    return grid, constraints


def test_sample():
    # Both the structured input and the published flat token stream.
    assert main.solve_text(SAMPLE_INPUT) == SAMPLE_EXPECTED
    assert main.solve_text(SAMPLE_TOKENS) == SAMPLE_EXPECTED
    # And through the CLI on stdin/stdout.
    repo = os.path.join(os.path.dirname(__file__), "..")
    proc = subprocess.run(
        [sys.executable, os.path.join(repo, "main.py")],
        input=SAMPLE_INPUT, capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == SAMPLE_EXPECTED
    print("sample: ok")


def test_generated():
    rng = random.Random(20261220)
    count = 0
    for n in range(4, 9):
        for trial in range(12):
            # Vary difficulty: from almost no givens to about half given.
            num_givens = rng.randrange(0, n * n // 2)
            num_constraints = rng.randrange(0, 2 * n * (n - 1) + 1)
            grid, constraints = make_puzzle(
                n, rng, num_givens, num_constraints)
            solved = main.solve_puzzle(n, grid, constraints)
            check_valid(n, grid, constraints, solved)
            count += 1
    print(f"generated: {count} puzzles (N=4..8) ok")


def test_multi_puzzle_text():
    # T > 1 through the text interface, puzzles in input order.
    rng = random.Random(7)
    puzzles = []
    lines = ["3"]
    for n in (4, 6, 8):
        grid, constraints = make_puzzle(n, rng, n, 3 * n)
        puzzles.append((n, grid, constraints))
        lines.append(f"{n} {len(constraints)}")
        for r in range(n):
            lines.append(" ".join(map(str, grid[r * n:(r + 1) * n])))
        for con in constraints:
            lines.append(" ".join(map(str, con)))
    out = main.solve_text("\n".join(lines) + "\n").strip().split("\n")
    pos = 0
    for n, grid, constraints in puzzles:
        solved = [list(map(int, out[pos + r].split())) for r in range(n)]
        pos += n
        check_valid(n, grid, constraints, solved)
    assert pos == len(out)
    print("multi-puzzle text: ok")


def test_timing():
    # Hard-ish batch: 32 puzzles of N=8 with few givens (4) and many
    # inequalities (40 each).  Must finish well under the 1.9s cap.
    rng = random.Random(20261220)
    puzzles = [make_puzzle(8, rng, 4, 40) for _ in range(32)]
    start = time.perf_counter()
    for grid, constraints in puzzles:
        solved = main.solve_puzzle(8, grid, constraints)
        check_valid(8, grid, constraints, solved)
    elapsed = time.perf_counter() - start
    print(f"timing: 32x N=8 (4 givens, 40 inequalities) "
          f"in {elapsed:.3f}s (cap 1.9s)")
    assert elapsed < 1.9, f"too slow: {elapsed:.3f}s"


if __name__ == "__main__":
    test_sample()
    test_generated()
    test_multi_puzzle_text()
    test_timing()
    print("all tests passed")
