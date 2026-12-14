r"""
Minimal-conflict extraction, run and measured on real instances.

Two things at once, because they answer different questions:

  the EXPLANATION — what an administrator would actually be shown when a
  timetable cannot be built. This is the feature.

  the COMPARISON — deletion filtering against QuickXplain on the same conflict,
  counting feasibility checks. This is the evidence that the harder algorithm
  was worth writing. "QuickXplain is asymptotically better" is a claim;
  "QuickXplain used 15 checks where deletion filtering used 119" is a result.

Run:
    venv\Scripts\python.exe -m bench.explain --only comp01
    venv\Scripts\python.exe -m bench.explain --only comp01 --break-course
    venv\Scripts\python.exe -m bench.explain --granularity period

Most real competition instances are feasible, so running this on them reports
"no conflict" — correct but undramatic. `--break-course` makes one teacher
unavailable for the entire week while leaving their course on the timetable,
which is both a realistic administrative mistake and a conflict small enough
that a person can act on it.
"""

import argparse
import time
from pathlib import Path

from core.constraints import extract_unavailability
from core.itc import parse_itc
from solver.mus import FeasibilityOracle, deletion_mus, quickxplain, verify_minimal


def break_one_course(path: Path, course_id: str | None = None) -> str:
    """
    Return the instance text with one course barred from the entire week.

    Chosen over a random scatter of extra bans because it mirrors something
    that actually happens — a teacher goes on leave, their availability is
    zeroed, and nobody removes their course — and because the resulting
    conflict is small, which is what makes an explanation useful.
    """
    text = path.read_text(encoding="utf-8")
    instance = parse_itc(path)
    grid = instance.problem.grid
    target = course_id or sorted(instance.courses)[0]

    extra = [
        f"{target} {d} {p}"
        for d in range(grid.days)
        for p in range(grid.atoms_per_day)
    ]

    out, inserted = [], False
    for line in text.splitlines():
        if line.startswith("Constraints:"):
            out.append(f"Constraints: {int(line.split()[1]) + len(extra)}")
            continue
        if line.strip() == "END." and not inserted:
            out.extend(extra)
            out.append("")
            inserted = True
        out.append(line)
    return "\n".join(out)


def report(instance, granularity: str, budget: float) -> None:
    constraints = extract_unavailability(instance, granularity=granularity)
    print(f"  {len(constraints)} relaxable constraints at '{granularity}' granularity")

    rows = []
    for algorithm in (deletion_mus, quickxplain):
        oracle = FeasibilityOracle(instance, constraints, time_budget=budget)
        result = algorithm(oracle, constraints)
        infeasible, minimal = verify_minimal(oracle, result.core)
        rows.append((result, infeasible, minimal))

    print()
    print("  | Algorithm | Core | Feasibility checks | Cache hits | Time | Verified |")
    print("  |---|---|---|---|---|---|")
    for result, infeasible, minimal in rows:
        verified = (
            "infeasible + minimal"
            if infeasible and minimal
            else "n/a" if not result.core
            else f"infeasible={infeasible} minimal={minimal}"
        )
        print(
            f"  | {result.algorithm} | {len(result.core)} | {result.oracle_calls} "
            f"| {result.cache_hits} | {result.seconds:.2f}s | {verified} |"
        )

    deletion, quick = rows[0][0], rows[1][0]
    if quick.oracle_calls and deletion.oracle_calls > quick.oracle_calls:
        print(
            f"\n  QuickXplain used {deletion.oracle_calls / quick.oracle_calls:.1f}x "
            f"fewer feasibility checks."
        )
    if set(deletion.ids) != set(quick.ids):
        print("\n  NOTE: the two algorithms returned different cores. Both can be "
              "valid — an instance may contain several unrelated minimal conflicts.")

    print(f"\n  --- explanation ---")
    for line in quick.explain().splitlines():
        print(f"  {line}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default="data/itc2007")
    parser.add_argument("--only", default=None, help="instance stem, e.g. comp01")
    parser.add_argument("--granularity", default="day", choices=("day", "period"))
    parser.add_argument("--budget", type=float, default=2.0,
                        help="seconds per feasibility check")
    parser.add_argument("--break-course", action="store_true",
                        help="bar one course from the whole week first")
    parser.add_argument("--course", default=None, help="which course to break")
    args = parser.parse_args()

    directory = Path(args.dir)
    paths = sorted(directory.glob("*.ctt"))
    if args.only:
        paths = [p for p in paths if p.stem == args.only]
    if not paths:
        print(f"no matching .ctt files in {directory}")
        return 1

    started = time.perf_counter()
    for path in paths:
        print(f"\n=== {path.stem}"
              f"{'  (one course barred all week)' if args.break_course else ''} ===")
        if args.break_course:
            from core.itc import parse_itc_text
            instance = parse_itc_text(break_one_course(path, args.course))
        else:
            instance = parse_itc(path)
        report(instance, args.granularity, args.budget)

    print(f"\ntotal wall clock {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())