"""
Benchmark harness: run the solver across a set of instances and report.

Produces the table that goes in the README. Every column is something an
interviewer can ask about, so each is a measured quantity rather than an
adjective.

Run:
    venv\\Scripts\\python.exe -m bench.run
    venv\\Scripts\\python.exe -m bench.run --generate
    venv\\Scripts\\python.exe -m bench.run --dir data/itc2007
"""

import argparse
import csv
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from core.itc import ItcInstance, parse_itc
from core.itc_cost import soft_cost
from core.validator import check_complete, validate
from solver.conflict_graph import build_conflict_graph
from solver.dsatur import solve_dsatur


@dataclass
class BenchRow:
    instance: str
    courses: int
    lectures: int
    rooms: int
    periods: int
    curricula: int
    graph_edges: int
    graph_density: float
    placed: int
    unplaced: int
    unroomed: int
    hard_feasible: bool
    soft_total: int
    soft_capacity: int
    soft_min_days: int
    soft_compactness: int
    soft_stability: int
    legality_checks: int
    candidates_tried: int
    heap_pops: int
    stale_pops: int
    seconds: float


def benchmark_instance(instance: ItcInstance) -> BenchRow:
    problem = instance.problem
    graph = build_conflict_graph(problem)
    result = solve_dsatur(problem, graph=graph)

    validation = validate(problem, result.assignment)
    incomplete = check_complete(problem, result.assignment)
    cost = soft_cost(instance, result.assignment)

    return BenchRow(
        instance=instance.name,
        courses=len(instance.courses),
        lectures=len(problem.events),
        rooms=len(problem.rooms()),
        periods=problem.grid.total_atoms,
        curricula=len(instance.curricula),
        graph_edges=graph.num_edges,
        graph_density=round(graph.density(), 4),
        placed=result.stats.events_placed,
        unplaced=len(result.unplaced),
        unroomed=len(result.unroomed),
        hard_feasible=validation.is_feasible and not incomplete,
        soft_total=cost.total,
        soft_capacity=cost.room_capacity,
        soft_min_days=cost.min_working_days,
        soft_compactness=cost.curriculum_compactness,
        soft_stability=cost.room_stability,
        legality_checks=result.stats.legality_checks,
        candidates_tried=result.stats.atom_candidates_tried,
        heap_pops=result.stats.heap_pops,
        stale_pops=result.stats.stale_heap_pops,
        seconds=round(result.stats.elapsed_seconds, 4),
    )


def run_directory(directory: str | Path) -> list[BenchRow]:
    paths = sorted(Path(directory).glob("*.ctt"))
    rows = []
    for path in paths:
        try:
            instance = parse_itc(path)
        except Exception as exc:                      # noqa: BLE001
            print(f"  !! {path.name}: parse failed — {exc}", file=sys.stderr)
            continue
        rows.append(benchmark_instance(instance))
    return rows


def format_markdown(rows: list[BenchRow]) -> str:
    """Markdown table, ready to paste into the README."""
    if not rows:
        return "_no instances found_"

    header = (
        "| Instance | Lectures | Rooms | Edges | Density | Feasible | "
        "Soft cost | cap | days | compact | stab | Checks | Time (s) |"
    )
    divider = "|" + "---|" * 13
    lines = [header, divider]
    for r in rows:
        lines.append(
            f"| {r.instance} | {r.lectures} | {r.rooms} | {r.graph_edges} | "
            f"{r.graph_density} | {'yes' if r.hard_feasible else 'NO'} | "
            f"{r.soft_total} | {r.soft_capacity} | {r.soft_min_days} | "
            f"{r.soft_compactness} | {r.soft_stability} | "
            f"{r.legality_checks} | {r.seconds} |"
        )
    return "\n".join(lines)


def write_csv(rows: list[BenchRow], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0])))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the timetabling benchmark.")
    parser.add_argument(
        "--dir", default="data/itc2007", help="directory of .ctt instances"
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="write the synthetic scaling suite to data/synthetic first",
    )
    parser.add_argument("--csv", default="results/benchmark.csv")
    args = parser.parse_args()

    directories = []

    if args.generate:
        from bench.generate import write_scaling_suite

        written = write_scaling_suite("data/synthetic")
        print(f"generated {len(written)} synthetic instances in data/synthetic")
        directories.append("data/synthetic")

    if Path(args.dir).is_dir() and any(Path(args.dir).glob("*.ctt")):
        directories.append(args.dir)
    else:
        print(
            f"note: no .ctt files in {args.dir} — "
            "download the real ITC-2007 instances there to benchmark against "
            "published results.",
            file=sys.stderr,
        )

    if not directories:
        print("nothing to benchmark. Try --generate.", file=sys.stderr)
        return 1

    all_rows: list[BenchRow] = []
    for directory in directories:
        print(f"\n=== {directory} ===")
        rows = run_directory(directory)
        all_rows.extend(rows)
        print(format_markdown(rows))

    if all_rows:
        write_csv(all_rows, args.csv)
        print(f"\nwrote {args.csv}")

        infeasible = [r.instance for r in all_rows if not r.hard_feasible]
        if infeasible:
            print(f"NOT hard-feasible: {', '.join(infeasible)}")
        else:
            print(f"all {len(all_rows)} instances hard-feasible")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())