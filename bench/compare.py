r"""
Head-to-head: greedy DSATUR against backtracking with MRV + forward checking.

This is the Phase 3 deliverable — not the solver, the measurement. It answers
the only question that matters about the phase: how many instances does adding
systematic search actually close, and at what cost in nodes and seconds.

Run:
    venv\Scripts\python.exe -m bench.compare
    venv\Scripts\python.exe -m bench.compare --dir data/synthetic
    venv\Scripts\python.exe -m bench.compare --timeout 60 --ab

--ab adds the propagation on/off comparison, which is the number that justifies
propagation existing. It is off by default because the no-propagation arm is
slow by construction: being slow is the result.

REPORTING PROTOCOL. comp11 and comp15 are excluded from the summary line, as
they are from every published CB-CTT result table: comp11 is trivial (optimum
0) and comp15 is byte-identical to comp03 apart from its name header. They are
still solved and still shown, marked with an asterisk, because hiding an
instance is worse than explaining why it does not count.
"""

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from core.itc import ItcInstance, parse_itc
from core.itc_cost import soft_cost
from core.validator import check_complete, validate
from solver.backtracking import solve_backtracking
from solver.conflict_graph import build_conflict_graph
from solver.dsatur import solve_dsatur

# Excluded from aggregate figures, for the reasons in the module docstring.
NOT_REPORTED = {"comp11", "comp15"}


@dataclass
class ComparisonRow:
    instance: str
    internal_name: str
    lectures: int
    greedy_placed: int
    greedy_cost: int
    greedy_seconds: float
    search_placed: int
    search_cost: int
    search_seconds: float
    nodes: int
    backtracks: int
    pruned: int
    exhausted: bool
    budget_hit: bool
    fell_back: bool

    @property
    def reported(self) -> bool:
        return self.instance not in NOT_REPORTED

    @property
    def closed(self) -> bool:
        """Did search finish an instance greedy could not?"""
        return self.greedy_placed < self.lectures and self.search_placed == self.lectures


def compare_instance(
    path: Path, instance: ItcInstance, timeout: float
) -> ComparisonRow:
    problem = instance.problem
    lectures = len(problem.events)

    # One graph, built once and handed to both solvers. Construction is not
    # what either algorithm is being measured on.
    graph = build_conflict_graph(problem)

    greedy = solve_dsatur(problem, graph=graph)
    _assert_legal(path.stem, "greedy", problem, greedy.assignment)

    search = solve_backtracking(
        problem, graph=graph, seed_from=greedy.assignment, time_budget=timeout
    )
    _assert_legal(path.stem, "search", problem, search.assignment)

    return ComparisonRow(
        instance=path.stem,
        internal_name=instance.name,
        lectures=lectures,
        greedy_placed=len(greedy.assignment),
        greedy_cost=soft_cost(instance, greedy.assignment).total,
        greedy_seconds=greedy.stats.elapsed_seconds,
        search_placed=len(search.assignment),
        search_cost=soft_cost(instance, search.assignment).total,
        search_seconds=search.stats.elapsed_seconds,
        nodes=search.stats.nodes_expanded,
        backtracks=search.stats.backtracks,
        pruned=search.stats.values_pruned,
        exhausted=search.stats.search_exhausted,
        budget_hit=search.stats.budget_exceeded,
        fell_back=search.stats.fell_back_to_seed,
    )


def _assert_legal(stem: str, label: str, problem, assignment) -> None:
    """
    A solver that returns an illegal timetable fast is worth nothing, so every
    row is validated before it is reported. Incompleteness is fine and expected;
    a hard violation is a bug and should stop the run.
    """
    violations = validate(problem, assignment).violations
    if violations:
        kinds = sorted({v.kind for v in violations})
        raise AssertionError(
            f"{stem}: {label} produced {len(violations)} hard violation(s): {kinds}"
        )


def format_markdown(rows: list[ComparisonRow]) -> str:
    head = (
        "| Instance | Lectures | Greedy placed | Search placed | Greedy cost "
        "| Search cost | Nodes | Backtracks | Pruned | Search time | Note |"
    )
    out = [head, "|" + "---|" * 11]
    for r in rows:
        if r.closed:
            note = "**closed**"
        elif r.fell_back:
            note = "fell back"
        elif r.exhausted:
            note = "proved exhausted"
        elif r.budget_hit:
            note = "budget hit"
        else:
            note = ""
        star = "" if r.reported else "*"
        out.append(
            f"| {r.instance}{star} | {r.lectures} | {r.greedy_placed} | {r.search_placed} "
            f"| {r.greedy_cost} | {r.search_cost} | {r.nodes:,} | {r.backtracks:,} "
            f"| {r.pruned:,} | {r.search_seconds:.2f}s | {note} |"
        )
    return "\n".join(out)


def summarise(rows: list[ComparisonRow]) -> str:
    reported = [r for r in rows if r.reported]
    if not reported:
        return "no reportable instances"

    g_complete = sum(1 for r in reported if r.greedy_placed == r.lectures)
    s_complete = sum(1 for r in reported if r.search_placed == r.lectures)
    closed = [r.instance for r in reported if r.closed]
    regressions = [r.instance for r in reported if r.search_placed < r.greedy_placed]

    # ----------------------------------------------------------------------
    # Name only the instances ACTUALLY held back. Printing the whole
    # NOT_REPORTED set regardless announced "excluded: comp11, comp15" on
    # a directory containing neither -- a line stating a fact that was not
    # true of that run, which is this project's own recurring slip wearing
    # the harness's clothes. On the real ITC directory both are present, so
    # the published figures are unchanged.
    # Derived from the row's OWN predicate, not from a second rule written here.
    # My first version matched NOT_REPORTED by prefix, which would also have held
    # back a "comp110" -- the same rule written twice, differently, which is how
    # the period-versus-atom adjacency bug reached two files.
    held_back = sorted(r.instance for r in rows if not r.reported)

    lines = [
        # The parenthesised + is NOT decoration. Written without it, the two
        # f-strings are implicitly concatenated and the conditional binds across
        # BOTH -- so with nothing held back the entire "reported instances" line
        # disappeared rather than just its parenthetical. Found by running it.
        f"reported instances      {len(reported)}"
        + (f"  (excluded: {', '.join(held_back)})" if held_back else ""),
        f"complete, greedy        {g_complete} / {len(reported)}",
        f"complete, with search   {s_complete} / {len(reported)}",
        f"newly closed            {len(closed)}" + (f"  -> {', '.join(closed)}" if closed else ""),
        f"total search time       {sum(r.search_seconds for r in reported):.1f}s",
        f"total nodes expanded    {sum(r.nodes for r in reported):,}",
    ]
    # This must always read zero. The seed fallback exists to guarantee it, and
    # a non-zero count means that guarantee has been broken.
    lines.append(f"regressions vs greedy   {len(regressions)}"
                 + (f"  -> {', '.join(regressions)}" if regressions else "  (as guaranteed)"))
    return "\n".join(lines)


def run_ab(path: Path, instance: ItcInstance, budget: int) -> str:
    """Propagation on vs off under an identical node budget."""
    problem = instance.problem
    graph = build_conflict_graph(problem)
    on = solve_backtracking(problem, graph=graph, propagation=True, node_budget=budget)
    off = solve_backtracking(problem, graph=graph, propagation=False, node_budget=budget)
    return (
        f"| {path.stem} | {len(problem.events)} "
        f"| {on.stats.nodes_expanded:,} | {len(on.assignment)} "
        f"| {off.stats.nodes_expanded:,} | {len(off.assignment)} |"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default="data/itc2007")
    parser.add_argument("--timeout", type=float, default=10.0,
                        help="wall-clock seconds per instance for the search")
    parser.add_argument("--ab", action="store_true",
                        help="also run the propagation on/off comparison")
    parser.add_argument("--ab-budget", type=int, default=200_000)
    args = parser.parse_args()

    directory = Path(args.dir)
    paths = sorted(directory.glob("*.ctt"))
    if not paths:
        print(f"no .ctt files in {directory}")
        return 1

    started = time.perf_counter()
    rows = []
    for path in paths:
        instance = parse_itc(path)
        print(f"  solving {path.stem} ...", end="", flush=True)
        row = compare_instance(path, instance, args.timeout)
        print(f" {row.search_placed}/{row.lectures}"
              f"{'  (closed)' if row.closed else ''}", flush=True)
        rows.append(row)

    print(f"\n=== {directory} ===\n")
    print(format_markdown(rows))
    print("\n" + summarise(rows))

    if args.ab:
        print(f"\n=== propagation on/off, {args.ab_budget:,} node budget each ===\n")
        print("| Instance | Lectures | Nodes (FC on) | Placed | Nodes (FC off) | Placed |")
        print("|" + "---|" * 6)
        for path in paths:
            print(run_ab(path, parse_itc(path), args.ab_budget), flush=True)

    print(f"\ntotal wall clock {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())