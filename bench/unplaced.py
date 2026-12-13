r"""
Diagnostic: how badly does greedy DSATUR fail, and on which instances?

The benchmark table reports feasibility as a yes/no, which cannot distinguish
"the greedy pass painted itself into a corner on 2 lectures out of 300" from
"something is structurally wrong with the parser or the domains". That is the
difference between an expected limitation and a defect, so it needs a number.

Run:  venv\Scripts\python.exe -m bench.unplaced
"""

from __future__ import annotations

import sys
from pathlib import Path

from core.itc import parse_itc
from core.validator import check_complete, validate
from solver.dsatur import solve_dsatur


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    directory = Path(argv[0]) if argv else Path("data/itc2007")

    paths = sorted(directory.glob("*.ctt"))
    if not paths:
        print(f"no .ctt files in {directory}")
        return 1

    print(f"{'file':<10} {'name':<12} {'lects':>6} {'unpl':>5} {'%':>6}  hard violations")
    print("-" * 64)

    worst: list[tuple[int, str]] = []

    for path in paths:
        instance = parse_itc(path)
        result = solve_dsatur(instance.problem)

        total = len(instance.problem.events)
        unplaced = total - len(result.assignment)

        # validate() covers the hard constraints on what WAS placed; completeness
        # is checked separately because solvers evaluate partial assignments.
        hard = validate(instance.problem, result.assignment).violations
        kinds = sorted({v.kind for v in hard})

        pct = 100.0 * unplaced / total if total else 0.0
        print(
            f"{path.stem:<10} {instance.name:<12} {total:>6} {unplaced:>5} "
            f"{pct:>5.1f}%  {', '.join(kinds) if kinds else '-'}"
        )

        if unplaced:
            worst.append((unplaced, path.stem))

    print("-" * 64)
    if worst:
        worst.sort(reverse=True)
        print("incomplete:", ", ".join(f"{name} ({n})" for n, name in worst))
        print(
            "\nIf these counts are small relative to the instance, greedy colouring "
            "is simply stuck:\nthe instances are known to be satisfiable, so a "
            "complete search should close them."
        )
    else:
        print("every instance fully placed")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())