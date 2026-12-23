r"""
The full three-stage pipeline, measured stage by stage.

    DSATUR  ->  backtracking (MRV + forward checking)  ->  simulated annealing
    legal       complete                                   good

This is the table the README should carry, because it shows what each
algorithm contributes rather than only where the pipeline ends up. Phase 3's
finding — that search closes instances greedy cannot — and Phase 4's — that
annealing cuts soft cost on the ones that were already complete — are separate
claims, and only a per-stage table supports both.

Run:
    venv\Scripts\python.exe -m bench.pipeline
    venv\Scripts\python.exe -m bench.pipeline --anneal 60 --search 10
    venv\Scripts\python.exe -m bench.pipeline --only comp11

REPORTING PROTOCOL. comp11 and comp15 are excluded from the aggregate line, as
they are from every published CB-CTT table: comp11 is trivial (optimum 0) and
comp15 is byte-identical to comp03. They are still solved and still shown,
marked with an asterisk — comp11 especially, because a known optimum of 0 makes
it the sharpest available test of whether the move set works at all.

PUBLISHED BEST-KNOWN values are listed for the instances where the figure has
been confirmed against the ITC-2007 competition results. The gap column is
honest about the rest by leaving them blank rather than guessing.
"""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

from core.itc import ItcInstance, parse_itc
from core.itc_cost import soft_cost
from core.validator import check_complete, validate
from solver.annealing import solve_annealing
from solver.backtracking import solve_backtracking
from solver.conflict_graph import build_conflict_graph
from solver.dsatur import solve_dsatur

NOT_REPORTED = {"comp11", "comp15"}

# Current best-known upper bounds, confirmed against the CB-CTT survey
# (arXiv 2201.07525, Table 13) and the ITC-2007 lower-bounds literature.
# An asterisk in those sources marks a proven optimum.
#
# Deliberately partial. A blank gap column is better than a number we have not
# checked, and these are *current* best-knowns rather than the 2007 competition
# winner's scores — the winner took 51 on comp02 where the best known is now 24.
BEST_KNOWN: dict[str, int] = {
    "comp01": 5,      # proven optimal
    "comp02": 24,
    "comp03": 64,
    "comp04": 35,     # proven optimal
    "comp11": 0,      # proven optimal
}


@dataclass
class Row:
    instance: str
    lectures: int
    greedy_placed: int
    greedy_cost: int
    search_placed: int
    search_cost: int
    final_cost: int
    moves: int
    infeasible: int
    reheats: int
    anneal_seconds: float
    complete: bool

    @property
    def reported(self) -> bool:
        return self.instance not in NOT_REPORTED

    @property
    def cut_percent(self) -> float:
        if self.search_cost == 0:
            return 0.0
        return 100.0 * (self.search_cost - self.final_cost) / self.search_cost

    @property
    def gap(self) -> int | None:
        best = BEST_KNOWN.get(self.instance)
        if best is None or not self.complete:
            return None
        return self.final_cost - best


def run_instance(path: Path, instance: ItcInstance, search_s: float,
                 anneal_s: float, seed: int) -> Row:
    problem = instance.problem
    graph = build_conflict_graph(problem)

    greedy = solve_dsatur(problem, graph=graph)
    _check(path.stem, "greedy", problem, greedy.assignment)

    search = solve_backtracking(
        problem, graph=graph, seed_from=greedy.assignment, time_budget=search_s
    )
    _check(path.stem, "search", problem, search.assignment)

    annealed = solve_annealing(
        instance, search.assignment, seed=seed, time_budget=anneal_s
    )
    _check(path.stem, "annealing", problem, annealed.assignment)

    # Annealing must not drop a lecture. It only ever relocates, so this should
    # be impossible — which is exactly why it is worth asserting.
    if len(annealed.assignment) != len(search.assignment):
        raise AssertionError(
            f"{path.stem}: annealing changed the placed count "
            f"{len(search.assignment)} -> {len(annealed.assignment)}"
        )

    return Row(
        instance=path.stem,
        lectures=len(problem.events),
        greedy_placed=len(greedy.assignment),
        greedy_cost=soft_cost(instance, greedy.assignment).total,
        search_placed=len(search.assignment),
        search_cost=soft_cost(instance, search.assignment).total,
        final_cost=annealed.stats.best_total,
        moves=annealed.stats.moves_tried,
        infeasible=annealed.stats.moves_infeasible,
        reheats=annealed.stats.reheats,
        anneal_seconds=annealed.stats.elapsed_seconds,
        complete=not check_complete(problem, annealed.assignment),
    )


def _check(stem: str, label: str, problem, assignment) -> None:
    violations = validate(problem, assignment).violations
    if violations:
        kinds = sorted({v.kind for v in violations})
        raise AssertionError(f"{stem}: {label} produced hard violations: {kinds}")


def format_markdown(rows: list[Row]) -> str:
    out = [
        "| Instance | Lectures | Greedy | +Search | +Annealing | Cut | Best known "
        "| Gap | Moves | Infeasible | Time |",
        "|" + "---|" * 11,
    ]
    for r in rows:
        star = "" if r.reported else "*"
        placed = (
            f"{r.greedy_placed}/{r.lectures}"
            if r.greedy_placed < r.lectures
            else str(r.greedy_cost)
        )
        best = BEST_KNOWN.get(r.instance)
        out.append(
            f"| {r.instance}{star} | {r.lectures} | {placed} "
            f"| {r.search_cost}{'' if r.complete else ' (partial)'} "
            f"| **{r.final_cost}** | {r.cut_percent:.0f}% "
            f"| {best if best is not None else '—'} "
            f"| {r.gap if r.gap is not None else '—'} "
            f"| {r.moves:,} | {100.0*r.infeasible/max(1,r.moves):.0f}% "
            f"| {r.anneal_seconds:.0f}s |"
        )
    return "\n".join(out)


def summarise(rows: list[Row]) -> str:
    reported = [r for r in rows if r.reported]
    if not reported:
        return "no reportable instances"

    complete = [r for r in reported if r.complete]
    cuts = [r.cut_percent for r in complete if r.search_cost > 0]
    regressions = [r.instance for r in reported if r.final_cost > r.search_cost]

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
        f"complete timetables      {len(complete)} / {len(reported)}",
        f"mean soft-cost cut       {sum(cuts)/len(cuts):.1f}%" if cuts else "",
        f"best cut                 {max(cuts):.1f}%" if cuts else "",
        f"worst cut                {min(cuts):.1f}%" if cuts else "",
        f"total annealing time     {sum(r.anneal_seconds for r in reported):.0f}s",
        f"total moves tried        {sum(r.moves for r in reported):,}",
    ]
    # Annealing returns the best state it ever saw, so this must read zero.
    lines.append(
        f"cost regressions         {len(regressions)}"
        + (f"  -> {', '.join(regressions)}" if regressions else "  (as guaranteed)")
    )
    return "\n".join(line for line in lines if line)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default="data/itc2007")
    parser.add_argument("--search", type=float, default=10.0,
                        help="seconds per instance for backtracking")
    parser.add_argument("--anneal", type=float, default=30.0,
                        help="seconds per instance for annealing")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only", default=None,
                        help="run a single instance by stem, e.g. comp11")
    args = parser.parse_args()

    directory = Path(args.dir)
    paths = sorted(directory.glob("*.ctt"))
    if args.only:
        paths = [p for p in paths if p.stem == args.only]
    if not paths:
        print(f"no matching .ctt files in {directory}")
        return 1

    started = time.perf_counter()
    rows = []
    for path in paths:
        instance = parse_itc(path)
        print(f"  {path.stem} ...", end="", flush=True)
        row = run_instance(path, instance, args.search, args.anneal, args.seed)
        print(
            f" {row.search_cost} -> {row.final_cost}"
            f"{'' if row.complete else '  (incomplete)'}",
            flush=True,
        )
        rows.append(row)

    print(f"\n=== {directory} ===\n")
    print(format_markdown(rows))
    print("\n" + summarise(rows))
    print(f"\ntotal wall clock {time.perf_counter() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())