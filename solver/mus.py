"""
Minimal conflict extraction: deletion filtering and QuickXplain.

THE PROBLEM. An administrator presses Generate and gets INFEASIBLE. That word
is useless — it says a timetable does not exist without saying which of two
hundred requests made it impossible, and with no idea what to renegotiate the
only option is to start deleting constraints at random.

A MINIMAL UNSATISFIABLE SUBSET (MUS) answers it properly. Given a set C of
relaxable constraints whose conjunction is infeasible, a MUS is a subset S that
is still infeasible, and *minimal*: dropping any single element of S restores
feasibility. So every element of S is genuinely load-bearing — there is no
padding, and a human can act on any one of them.

Note what minimal does not mean. A MUS is not the smallest possible conflict,
and an instance can have several unrelated ones. Finding the smallest is a
harder problem (MinUS) and is not what this returns; claiming otherwise would
be wrong, and the distinction is exactly the kind of thing an interviewer
checks.

TWO ALGORITHMS, BENCHMARKED AGAINST EACH OTHER.

  deletion filtering — walk C once, and for each constraint ask whether the
  rest is still infeasible without it. If it is, that constraint was not
  needed. Exactly |C| feasibility checks, and the simplest correct thing that
  works. It is the baseline the other one has to beat.

  QuickXplain (Junker, 2004) — divide and conquer. Split C in half; a conflict
  confined to one half means the other half can be discarded wholesale rather
  than one element at a time. Costs O(|S| log(|C|/|S|)) checks instead of |C|,
  which matters because a real conflict is usually two or three constraints out
  of hundreds — precisely the case where halving wins.

Both are implemented, both are measured, and `MusResult.oracle_calls` is what
the comparison rests on. Reporting that QuickXplain used a fraction of the
checks is worth more than asserting that it is asymptotically better.

THE ORACLE IS THE EXPENSIVE PART. Every question is a complete timetabling
solve, so results are cached by constraint subset: the two algorithms revisit
overlapping subsets constantly, and a cache hit is free where a miss is a
search. `cache_hits` is instrumented so the saving is measured, not assumed.

AND THE ORACLE CAN BE UNSURE. Deciding infeasibility is exponential in the
worst case, so a bounded search has three outcomes, not two: feasible,
proven infeasible, or out of budget. Treating "out of budget" as "infeasible"
would silently produce a wrong explanation — the single most damaging failure
mode here, because a confident wrong diagnosis is worse than none. So UNKNOWN
is propagated, counted, and the result is flagged `approximate`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum

from core.constraints import RelaxableConstraint, problem_with
from core.itc import ItcInstance
from solver.backtracking import solve_backtracking
from solver.dsatur import solve_dsatur


class Verdict(Enum):
    FEASIBLE = "feasible"
    INFEASIBLE = "infeasible"
    UNKNOWN = "unknown"


@dataclass
class OracleStats:
    calls: int = 0
    cache_hits: int = 0
    unknown: int = 0
    seconds: float = 0.0


class FeasibilityOracle:
    """
    "With exactly these constraints active, can every lecture be placed?"

    Answers with the Phase 2 and 3 solvers: greedy first because it is
    milliseconds and settles most questions outright, then systematic search
    for the rest. Only the search can prove infeasibility, and only within its
    budget — beyond it the honest answer is UNKNOWN.
    """

    def __init__(
        self,
        instance: ItcInstance,
        constraints: list[RelaxableConstraint],
        *,
        node_budget: int = 200_000,
        time_budget: float = 2.0,
    ) -> None:
        self.instance = instance
        self.constraints = constraints
        self.node_budget = node_budget
        self.time_budget = time_budget
        self.stats = OracleStats()
        self._cache: dict[frozenset[str], Verdict] = {}

    def check(self, active_ids) -> Verdict:
        key = frozenset(active_ids)
        cached = self._cache.get(key)
        if cached is not None:
            self.stats.cache_hits += 1
            return cached

        started = time.perf_counter()
        verdict = self._solve(key)
        self.stats.calls += 1
        self.stats.seconds += time.perf_counter() - started
        if verdict is Verdict.UNKNOWN:
            self.stats.unknown += 1

        self._cache[key] = verdict
        return verdict

    def is_infeasible(self, active_ids) -> bool:
        """
        Convenience for the search loops, which only branch on "still broken?".

        UNKNOWN is deliberately treated as NOT infeasible here. That makes the
        algorithms keep constraints they cannot prove unnecessary, so an
        uncertain answer yields a conflict set that may be too large rather
        than one that is wrong. Over-reporting is recoverable; a confidently
        wrong culprit is not.
        """
        return self.check(active_ids) is Verdict.INFEASIBLE

    def _solve(self, active_ids: frozenset[str]) -> Verdict:
        problem = problem_with(self.instance, self.constraints, active_ids)

        # Fast path: an event with no legal period at all cannot be placed, and
        # no amount of search changes that. Cheap and certain.
        grid = problem.grid
        for event in problem.events.values():
            if not event.feasible_starts(grid):
                return Verdict.INFEASIBLE

        greedy = solve_dsatur(problem)
        if greedy.is_complete:
            return Verdict.FEASIBLE

        search = solve_backtracking(
            problem,
            seed_from=greedy.assignment,
            node_budget=self.node_budget,
            time_budget=self.time_budget,
        )
        if search.is_complete:
            return Verdict.FEASIBLE
        if search.stats.search_exhausted:
            return Verdict.INFEASIBLE
        return Verdict.UNKNOWN


@dataclass
class MusResult:
    algorithm: str
    core: list[RelaxableConstraint] = field(default_factory=list)
    oracle_calls: int = 0
    cache_hits: int = 0
    unknown_answers: int = 0
    seconds: float = 0.0
    status: str = "conflict"   # conflict | satisfiable | structural | undecided
    approximate: bool = False

    @property
    def ids(self) -> list[str]:
        return [c.id for c in self.core]

    def explain(self) -> str:
        """
        The deterministic explanation. Phase 7b's LLM layer renders this into
        something a principal would read; everything factual in it comes from
        here, so the explanation can be checked against the core in code.
        """
        if self.status == "satisfiable":
            return "No conflict: a timetable exists with every request honoured."
        if self.status == "undecided":
            return (
                "Could not determine whether these requests can all be met "
                "within the time allowed. This is not a verdict either way — "
                "deciding infeasibility is exponential in the worst case, and "
                "this instance exceeded the budget. Raising the solver's "
                "budget may settle it."
            )
        if self.status == "structural":
            return (
                "Infeasible even with every negotiable request dropped. The "
                "institution itself is over-subscribed — there are not enough "
                "room-periods, or a course needs more distinct days than exist. "
                "No constraint can be relaxed to fix this."
            )

        lines = [
            f"These {len(self.core)} requests cannot all be met at once:",
            *(f"  - {c.description}" for c in self.core),
            "",
            "Dropping any single one of them makes the timetable possible, so "
            "only one needs to be renegotiated.",
        ]
        if self.approximate:
            lines.append(
                "\nNote: the feasibility check ran out of budget on "
                f"{self.unknown_answers} question(s), so this set may contain "
                "requests that are not strictly necessary."
            )
        return "\n".join(lines)


def _prologue(oracle: FeasibilityOracle, constraints, algorithm: str):
    """
    The two checks every conflict search must do before searching.

    Asking them once up front, rather than letting the recursion discover them,
    keeps both algorithms honest about which of the three answers they are
    giving: there is no conflict, the conflict is structural, or there is a
    relaxable conflict worth locating.
    """
    all_ids = frozenset(c.id for c in constraints)

    full = oracle.check(all_ids)
    if full is Verdict.FEASIBLE:
        return MusResult(algorithm=algorithm, status="satisfiable")
    if full is Verdict.UNKNOWN:
        # We could not decide the question we were asked, so we certainly
        # cannot name a culprit. Saying "no conflict" here — which is what
        # treating UNKNOWN as feasible would do — would be a confident wrong
        # answer, the one outcome worse than admitting ignorance.
        return MusResult(
            algorithm=algorithm,
            status="undecided",
            unknown_answers=1,
            approximate=True,
        )

    if oracle.is_infeasible(frozenset()):
        return MusResult(algorithm=algorithm, status="structural")

    return None


def deletion_mus(
    oracle: FeasibilityOracle, constraints: list[RelaxableConstraint]
) -> MusResult:
    """
    Baseline: one pass, one feasibility check per constraint.

    Invariant: `keep` is always infeasible. A constraint is dropped only when
    the remainder is *still* infeasible without it, which is what makes the
    final set minimal — every survivor has a witness that removing it helps.
    """
    started = time.perf_counter()
    before = (oracle.stats.calls, oracle.stats.cache_hits, oracle.stats.unknown)

    early = _prologue(oracle, constraints, "deletion")
    if early is not None:
        early.oracle_calls = oracle.stats.calls - before[0]
        early.cache_hits = oracle.stats.cache_hits - before[1]
        early.seconds = time.perf_counter() - started
        return early

    keep = {c.id for c in constraints}
    for constraint in constraints:
        trial = keep - {constraint.id}
        if oracle.is_infeasible(trial):
            keep = trial

    unknown = oracle.stats.unknown - before[2]
    return MusResult(
        algorithm="deletion",
        core=[c for c in constraints if c.id in keep],
        oracle_calls=oracle.stats.calls - before[0],
        cache_hits=oracle.stats.cache_hits - before[1],
        unknown_answers=unknown,
        seconds=time.perf_counter() - started,
        approximate=unknown > 0,
    )


def quickxplain(
    oracle: FeasibilityOracle, constraints: list[RelaxableConstraint]
) -> MusResult:
    """
    Junker's QuickXplain: divide and conquer over the constraint set.

    The idea in one sentence: if the first half of C is already infeasible on
    its own, nothing in the second half is part of this conflict, so discard
    all of it in a single check rather than |C2| of them.

    QX(background, delta, candidates) returns the part of `candidates` that the
    conflict needs, given that `background` is already active. `delta` records
    what was just added to the background — if nothing was added, the previous
    feasibility answer still holds and the check can be skipped, which is where
    a surprising share of the saving comes from.
    """
    started = time.perf_counter()
    before = (oracle.stats.calls, oracle.stats.cache_hits, oracle.stats.unknown)

    early = _prologue(oracle, constraints, "quickxplain")
    if early is not None:
        early.oracle_calls = oracle.stats.calls - before[0]
        early.cache_hits = oracle.stats.cache_hits - before[1]
        early.seconds = time.perf_counter() - started
        return early

    by_id = {c.id: c for c in constraints}

    def qx(background: frozenset[str], delta: bool, candidates: list[str]) -> list[str]:
        if delta and oracle.is_infeasible(background):
            # The background alone already conflicts; none of `candidates`
            # is needed. This is the line that discards half the set at once.
            return []
        if len(candidates) == 1:
            return list(candidates)

        middle = len(candidates) // 2
        first, second = candidates[:middle], candidates[middle:]

        # What `second` contributes, given all of `first` is active.
        d1 = qx(background | set(first), bool(first), second)
        # What `first` contributes, given only d1 of `second` is active.
        d2 = qx(background | set(d1), bool(d1), first)
        return d1 + d2

    core_ids = qx(frozenset(), False, [c.id for c in constraints])

    unknown = oracle.stats.unknown - before[2]
    return MusResult(
        algorithm="quickxplain",
        core=[by_id[i] for i in core_ids],
        oracle_calls=oracle.stats.calls - before[0],
        cache_hits=oracle.stats.cache_hits - before[1],
        unknown_answers=unknown,
        seconds=time.perf_counter() - started,
        approximate=unknown > 0,
    )


def verify_minimal(
    oracle: FeasibilityOracle, core: list[RelaxableConstraint]
) -> tuple[bool, bool]:
    """
    Check the two properties a MUS must have, independently of how it was found.

    Returns (is_infeasible, is_minimal). Worth having as a separate function
    because both algorithms should produce a set satisfying both, and a test
    that only compares the two outputs would pass happily if they were wrong in
    the same way.
    """
    ids = frozenset(c.id for c in core)
    if not ids:
        return False, False

    infeasible = oracle.is_infeasible(ids)
    minimal = all(not oracle.is_infeasible(ids - {c.id}) for c in core)
    return infeasible, minimal