from __future__ import annotations
import os
import pandas as pd
import matplotlib.pyplot as plt

from src.search.astar import astar
from src.problems.nqueens import (
    NQueensState, is_goal, successors, state_key,
    h_remaining_rows, h_zero, format_board
)
from src.solvers.csp_z3 import solve_nqueens_z3


def run_once(n: int, heuristic_name: str):
    start = NQueensState(n=n, cols=tuple())

    if heuristic_name == "remaining_rows":
        h = h_remaining_rows
    elif heuristic_name == "zero":
        h = h_zero
    else:
        raise ValueError("Unknown heuristic")

    res = astar(
        start_state=start,
        is_goal=is_goal,
        successors=successors,
        heuristic=h,
        state_key=state_key,
    )

    return {
        "n": n,
        "algo": f"astar_{heuristic_name}",
        "found": res.found,
        "time_sec": res.time_sec,
        "expanded": res.expanded,
        "generated": res.generated,
        "max_frontier": res.max_frontier,
        "solution_len": len(res.path[-1].cols) if res.found else 0,
    }, (res.path[-1] if res.found else None)


def run_csp(n: int):
    r = solve_nqueens_z3(n)
    return {
        "n": n,
        "algo": "csp_z3",
        "found": r.found,
        "time_sec": r.time_sec,
        "expanded": None,
        "generated": None,
        "max_frontier": None,
        "solution_len": len(r.cols) if r.found else 0,
    }, r.cols


def main():
    os.makedirs("out", exist_ok=True)

    rows = []
    sample_solution_printed = False

    for n in range(4, 14):
        print(f"\n===== n = {n} =====", flush=True)

        # ---------- A* with remaining_rows ----------
        print("Running A* (remaining_rows)...", flush=True)
        row, sol = run_once(n, "remaining_rows")
        rows.append(row)

        if sol is not None and (not sample_solution_printed):
            print(f"\nSample A* solution for n={n} (remaining_rows):")
            print(format_board(sol))
            sample_solution_printed = True

        # ---------- A* with zero heuristic ----------
        print("Running A* (zero)...", flush=True)
        row, sol = run_once(n, "zero")
        rows.append(row)

        # ---------- CSP (Z3) ----------
        print("Running CSP (Z3)...", flush=True)
        row, cols = run_csp(n)
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = "out/results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved results to {csv_path}")

    # Plot time
    for algo in df["algo"].unique():
        sub = df[df["algo"] == algo].sort_values("n")
        plt.figure()
        plt.plot(sub["n"], sub["time_sec"], marker="o")
        plt.title(f"Time vs n ({algo})")
        plt.xlabel("n")
        plt.ylabel("time (sec)")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"out/time_{algo}.png")
        plt.close()

    # Plot expanded nodes for A*
    for algo in ["astar_remaining_rows", "astar_zero"]:
        sub = df[df["algo"] == algo].sort_values("n")
        plt.figure()
        plt.plot(sub["n"], sub["expanded"], marker="o")
        plt.title(f"Expanded nodes vs n ({algo})")
        plt.xlabel("n")
        plt.ylabel("expanded")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"out/expanded_{algo}.png")
        plt.close()

    print("Plots saved to out/*.png")


if __name__ == "__main__":
    main()
