from __future__ import annotations
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

from z3 import Int, Distinct, Solver, Abs, sat


@dataclass
class CSPSolveResult:
    found: bool
    cols: Tuple[int, ...]
    time_sec: float


def solve_nqueens_z3(n: int) -> CSPSolveResult:
    t0 = time.perf_counter()
    Q = [Int(f"Q_{i}") for i in range(n)]
    s = Solver()

    # domain
    for i in range(n):
        s.add(Q[i] >= 0, Q[i] < n)

    # all columns different
    s.add(Distinct(Q))

    # diagonals
    for i in range(n):
        for j in range(i + 1, n):
            s.add(Abs(Q[i] - Q[j]) != Abs(i - j))

    ok = s.check() == sat
    t1 = time.perf_counter()

    if not ok:
        return CSPSolveResult(False, tuple(), t1 - t0)

    m = s.model()
    cols = tuple(m.evaluate(Q[i]).as_long() for i in range(n))
    return CSPSolveResult(True, cols, t1 - t0)
