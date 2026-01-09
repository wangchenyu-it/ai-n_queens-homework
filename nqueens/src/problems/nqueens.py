from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, List, Tuple


@dataclass(frozen=True)
class NQueensState:
    n: int
    cols: Tuple[int, ...]  # cols[row] = col index for row in [0..len(cols)-1]

    @property
    def row(self) -> int:
        return len(self.cols)


def is_goal(s: NQueensState) -> bool:
    return s.row == s.n


def _conflicts(cols: Tuple[int, ...], new_col: int) -> bool:
    new_row = len(cols)
    for r, c in enumerate(cols):
        if new_col == c:
            return True
        if abs(new_col - c) == abs(new_row - r):
            return True
    return False


def successors(s: NQueensState) -> Iterable[Tuple[NQueensState, int]]:
    # place a queen in the next row
    for c in range(s.n):
        if not _conflicts(s.cols, c):
            yield (NQueensState(s.n, s.cols + (c,)), 1)


def state_key(s: NQueensState):
    return s.cols  # tuple is hashable


# Heuristics
def h_remaining_rows(s: NQueensState) -> int:
    # baseline: steps left
    return s.n - s.row


def h_zero(s: NQueensState) -> int:
    return 0


def format_board(sol: NQueensState) -> str:
    n = sol.n
    board = []
    for r in range(n):
        row = ["." for _ in range(n)]
        row[sol.cols[r]] = "Q"
        board.append(" ".join(row))
    return "\n".join(board)
