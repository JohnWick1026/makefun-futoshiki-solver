#!/usr/bin/env python3
"""Futoshiki solver.

Contract: `python3 main.py <id>` reads /input/<id>.in and writes
/output/<id>.out.  With no argument it reads stdin and writes stdout
(local sample check).

Input: T, then per puzzle: N K, N rows of givens (0 = empty), then K
inequalities `r1 c1 r2 c2` meaning grid[r1][c1] < grid[r2][c2].
Output: the N solved rows per puzzle, space-separated, no separators
between puzzles.

Method: bitmask candidate domains per cell, constraint propagation
(singleton elimination over row/column peers, arc consistency for the
inequalities, hidden singles per row/column), and depth-first search
branching on the minimum-remaining-values cell.  If that search runs
long, it restarts after one probing pass (tentatively assigning every
candidate; assignments that contradict propagation are eliminated),
which cuts the heavy tail on near-minimal puzzles.
"""

import os
import sys

# Tables for masks over values 1..8 (bit v-1 set <=> value v possible).
POP = [bin(i).count("1") for i in range(256)]
# Lowest / highest possible value in a non-zero mask.
MINV = [0] * 256
MAXV = [0] * 256
for _m in range(1, 256):
    MINV[_m] = (_m & -_m).bit_length()
    MAXV[_m] = _m.bit_length()
# The value of a singleton mask.
SINGLE = [0] * 256
for _v in range(1, 9):
    SINGLE[1 << (_v - 1)] = _v


class Puzzle:
    __slots__ = (
        "n", "full", "peers", "succ", "pred", "units", "cell_units", "degree"
    )

    def __init__(self, n, inequalities):
        self.n = n
        self.full = (1 << n) - 1
        cells = n * n
        peers = [[] for _ in range(cells)]
        for r in range(n):
            base = r * n
            for c in range(n):
                i = base + c
                peers[i] = [base + cc for cc in range(n) if cc != c] + [
                    rr * n + c for rr in range(n) if rr != r
                ]
        self.peers = peers
        self.succ = [[] for _ in range(cells)]  # succ[i]: cells > i
        self.pred = [[] for _ in range(cells)]  # pred[i]: cells < i
        for a, b in inequalities:
            self.succ[a].append(b)
            self.pred[b].append(a)
        self.units = [[r * n + c for c in range(n)] for r in range(n)] + [
            [r * n + c for r in range(n)] for c in range(n)
        ]
        # Unit indices (row unit, column unit) for each cell.
        self.cell_units = [(i // n, n + i % n) for i in range(cells)]
        self.degree = [
            len(self.succ[i]) + len(self.pred[i]) for i in range(cells)
        ]


def propagate(pz, dom, queue):
    """Shrink domains in place. Return False on contradiction.

    `queue` holds cells whose domain just changed (initially: all cells).
    Only rows/columns containing a changed cell are rescanned for
    hidden singles; untouched units cannot gain one.
    """
    peers = pz.peers
    succ = pz.succ
    pred = pz.pred
    units = pz.units
    cell_units = pz.cell_units
    full = pz.full
    minv = MINV
    maxv = MAXV

    dirty = bytearray(2 * pz.n)
    dirty_list = []

    def mark(cell):
        for u in cell_units[cell]:
            if not dirty[u]:
                dirty[u] = 1
                dirty_list.append(u)

    for cell in queue:
        mark(cell)

    while True:
        while queue:
            i = queue.pop()
            d = dom[i]
            if d == 0:
                return False
            if d & (d - 1) == 0:  # singleton: clear value from peers
                nd_bit = ~d
                for j in peers[i]:
                    dj = dom[j]
                    if dj & d:
                        dj &= nd_bit
                        if dj == 0:
                            return False
                        dom[j] = dj
                        queue.append(j)
                        mark(j)
            # Inequality arc consistency: a < b keeps only a < max(b)
            # and b > min(a); extremes are all that matter for support.
            if succ[i]:
                forbidden = (1 << minv[d]) - 1  # values <= min(i)
                keep = ~forbidden
                for j in succ[i]:
                    dj = dom[j]
                    nj = dj & keep
                    if nj != dj:
                        if nj == 0:
                            return False
                        dom[j] = nj
                        queue.append(j)
                        mark(j)
            if pred[i]:
                keep = (1 << (maxv[d] - 1)) - 1  # values < max(i)
                for j in pred[i]:
                    dj = dom[j]
                    nj = dj & keep
                    if nj != dj:
                        if nj == 0:
                            return False
                        dom[j] = nj
                        queue.append(j)
                        mark(j)

        # Hidden singles: a value that fits in exactly one cell of a
        # row/column must go there.  Also catches a value with no home.
        scan = dirty_list[:]
        dirty_list.clear()
        for u in scan:
            dirty[u] = 0
        for u in scan:
            unit = units[u]
            once = 0
            twice = 0
            for i in unit:
                d = dom[i]
                twice |= once & d
                once |= d
            if once != full:
                return False
            hidden = once & ~twice
            while hidden:
                bit = hidden & -hidden
                hidden ^= bit
                for i in unit:
                    if dom[i] & bit:
                        if dom[i] != bit:
                            dom[i] = bit
                            queue.append(i)
                            mark(i)
                        break
        if not queue:
            return True


class _BudgetExceeded(Exception):
    pass


def search(pz, dom, budget=None):
    """Return a solved domain list, or None. `dom` must be propagated.

    With `budget`, raise _BudgetExceeded after that many search nodes
    instead of running to completion.
    """
    nodes = [0]

    def rec(dom):
        nodes[0] += 1
        if budget is not None and nodes[0] > budget:
            raise _BudgetExceeded
        # Minimum-remaining-values cell, degree as tie-break.
        best = -1
        best_pop = 9
        best_deg = -1
        degree = pz.degree
        pop = POP
        for i, d in enumerate(dom):
            p = pop[d]
            if 1 < p < best_pop or (p == best_pop and degree[i] > best_deg):
                best = i
                best_pop = p
                best_deg = degree[i]
        if best < 0:
            return dom
        d = dom[best]
        while d:
            bit = d & -d
            d ^= bit
            child = dom[:]
            child[best] = bit
            if propagate(pz, child, [best]):
                solved = rec(child)
                if solved is not None:
                    return solved
        return None

    return rec(dom)


def probe_once(pz, dom):
    """Eliminate candidates whose assignment contradicts propagation.

    One pass over all cells, shrinking `dom` in place (it must already
    be propagated).  Return False on contradiction.
    """
    for i in range(len(dom)):
        d = dom[i]
        if d & (d - 1) == 0:
            continue
        bits = []
        while d:
            bit = d & -d
            d ^= bit
            bits.append(bit)
        for bit in bits:
            if not dom[i] & bit:
                continue
            trial = dom[:]
            trial[i] = bit
            if not propagate(pz, trial, [i]):
                dom[i] &= ~bit
                if not dom[i] or not propagate(pz, dom, [i]):
                    return False
    return True


def solve_one(n, givens, inequalities):
    pz = Puzzle(n, inequalities)
    dom = [pz.full] * (n * n)
    for i, v in enumerate(givens):
        if v:
            dom[i] = 1 << (v - 1)
    if not propagate(pz, dom, list(range(n * n))):
        raise ValueError("unsolvable puzzle")
    try:
        solved = search(pz, dom, budget=80)
    except _BudgetExceeded:
        # Hard puzzle: probing is worth its cost here, and only here.
        if not probe_once(pz, dom):
            raise ValueError("unsolvable puzzle")
        solved = search(pz, dom)
    if solved is None:
        raise ValueError("unsolvable puzzle")
    return [SINGLE[d] for d in solved]


def solve_text(text):
    nums = list(map(int, text.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        cells = n * n
        givens = nums[pos:pos + cells]
        pos += cells
        inequalities = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            inequalities.append((r1 * n + c1, r2 * n + c2))
        grid = solve_one(n, givens, inequalities)
        for r in range(n):
            out_lines.append(" ".join(map(str, grid[r * n:(r + 1) * n])))
    return "\n".join(out_lines) + "\n"


def main(argv):
    if len(argv) > 1:
        ident = argv[1]
        with open(f"/input/{ident}.in", "r") as fh:
            text = fh.read()
        result = solve_text(text)
        os.makedirs("/output", exist_ok=True)
        with open(f"/output/{ident}.out", "w") as fh:
            fh.write(result)
    else:
        sys.stdout.write(solve_text(sys.stdin.read()))


if __name__ == "__main__":
    main(sys.argv)
