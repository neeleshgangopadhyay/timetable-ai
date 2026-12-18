"""
Solving as a background job (Phase 8).

WHY THIS EXISTS AT ALL. Rule 1 in the build log, written in Session 2 and
confirmed by every phase since: **solving must not be a blocking HTTP request.**
Construction is milliseconds, but the backtracking search is allowed 10 seconds
and returns nothing at all on comp05 after 60, and annealing deliberately spends
its entire budget because stopping early means a worse timetable. Render's free
tier — and most hosts — kill a request long before that. So `POST /solve`
returns a job id immediately and the client polls.

WHY A THREAD AND NOT A QUEUE. A thread is the right answer at this scale and
the wrong one at any real scale, and it is worth being precise about which.

  - The solver is pure Python and CPU-bound, so a thread buys no parallelism:
    the GIL means one solve saturates one core whatever we do. What it buys is
    RESPONSIVENESS — the request returns at once and the event loop stays free
    to answer polls, because CPython switches threads every few milliseconds.
  - A process pool would give true parallelism, at the cost of pickling the
    Problem across the boundary, a shared structure for progress, and a second
    copy of the instance in memory. On a 512 MB free tier that is a poor trade
    for a demo that runs one solve at a time.
  - Celery or RQ would be correct for many concurrent users, and would also
    mean a Redis instance, a worker dyno and a second thing that can be down.

So: one thread per job, a hard cap on how many run at once, and this paragraph
in the file so the choice reads as a decision rather than an oversight.

WHAT BREAKS, stated plainly. Jobs live in memory, so a restart loses them and
the client must resubmit. A job is seconds to a minute, the free tier restarts
on deploy and after idling, and persisting them would mean a database whose only
purpose is surviving an event the user barely notices. Accepted, and documented.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable

from core.model import Assignment, Problem
from core.validator import check_complete, validate
from solver.backtracking import solve_backtracking
from solver.dsatur import solve_dsatur

QUEUED = "queued"
RUNNING = "running"
DONE = "done"
FAILED = "failed"


@dataclass
class Stage:
    """One pipeline step, and what it actually achieved."""

    name: str
    ran: bool = False
    skipped_because: str = ""
    placed: int = 0
    total: int = 0
    soft_cost: int | None = None
    seconds: float = 0.0
    detail: str = ""

    @property
    def complete(self) -> bool:
        return self.total > 0 and self.placed == self.total


@dataclass
class Job:
    """
    A solve in flight, or finished.

    `stages` is the honest record of what ran. A pipeline that silently skips
    its best stage and returns a worse timetable is indistinguishable from one
    that ran properly and found nothing better, which is exactly the confusion
    this field exists to prevent.
    """

    id: str
    status: str = QUEUED
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    stages: list[Stage] = field(default_factory=list)
    assignment: Assignment = field(default_factory=dict)
    unplaced: list[str] = field(default_factory=list)
    hard_violations: list[str] = field(default_factory=list)
    error: str = ""

    @property
    def seconds(self) -> float:
        if self.started_at is None:
            return 0.0
        return (self.finished_at or time.time()) - self.started_at

    def public(self) -> dict:
        """What a polling client sees. Never the raw assignment — that is a
        separate, larger response the client fetches once the job is done."""
        return {
            "id": self.id,
            "status": self.status,
            "seconds": round(self.seconds, 2),
            "stages": [
                {
                    "name": s.name,
                    "ran": s.ran,
                    "skipped_because": s.skipped_because,
                    "placed": s.placed,
                    "total": s.total,
                    "soft_cost": s.soft_cost,
                    "seconds": round(s.seconds, 2),
                    "detail": s.detail,
                }
                for s in self.stages
            ],
            "placed": len(self.assignment),
            "unplaced": len(self.unplaced),
            "hard_violations": len(self.hard_violations),
            "error": self.error,
        }


def _soft_cost_for(instance) -> Callable[[Assignment], int] | None:
    """
    A soft-cost function for this instance, or None if there is not one yet.

    The ITC cost function reads `courses`, `curricula` and `course_of_event`,
    which only the ITC adapter supplies. A native institution has the same four
    quantities conceptually — room fit, how many days a subject is spread over,
    how compact a group's day is, whether a subject keeps one room — but not
    under those names, so neither the cost nor the annealing that optimises it
    can run on it yet.

    Returning None rather than raising, or worse silently scoring zero, is the
    point: the caller records WHY a stage did not run, and the client is told.
    """
    required = ("courses", "curricula", "course_of_event")
    if not all(hasattr(instance, name) for name in required):
        return None

    from core.itc_cost import soft_cost

    return lambda assignment: soft_cost(instance, assignment).total


def run_pipeline(
    instance,
    *,
    search_budget: float = 10.0,
    anneal_budget: float = 20.0,
    seed: int = 0,
    job: Job | None = None,
) -> Job:
    """
    Construction, then complete search, then soft-cost improvement.

    Each stage seeds the next, which is the arrangement every phase has relied
    on: DSATUR's colouring is worth roughly 10x in search nodes, and annealing
    needs a hard-feasible assignment to start from because it preserves
    feasibility rather than creating it.

    Budgets are always finite. comp05 proves an unbounded search never returns.
    """
    job = job or Job(id=uuid.uuid4().hex)
    job.status = RUNNING
    job.started_at = time.time()

    try:
        # Reading the instance is INSIDE the try. A malformed instance must fail
        # the job, not the worker thread: an exception escaping a thread is
        # swallowed by the runtime, the job sits at RUNNING for ever, and the
        # client polls until it gives up. Caught by test_jobs.py.
        problem: Problem = instance.problem
        total = len(problem.events)
        cost_of = _soft_cost_for(instance)

        # --- 1. construction -------------------------------------------------
        started = time.perf_counter()
        greedy = solve_dsatur(problem)
        stage = Stage(
            name="construction",
            ran=True,
            placed=len(greedy.assignment),
            total=total,
            seconds=time.perf_counter() - started,
            detail="DSATUR colouring with best-fit room matching",
        )
        if cost_of:
            stage.soft_cost = cost_of(greedy.assignment)
        job.stages.append(stage)
        best = greedy.assignment
        unplaced = list(greedy.unplaced)

        # --- 2. complete search, only if construction left something out -----
        if greedy.unplaced:
            started = time.perf_counter()
            searched = solve_backtracking(
                problem,
                graph=greedy.graph,
                seed_from=greedy.assignment,
                time_budget=search_budget,
            )
            stage = Stage(
                name="search",
                ran=True,
                placed=len(searched.assignment),
                total=total,
                seconds=time.perf_counter() - started,
                detail=(
                    f"MRV + forward checking; {searched.stats.nodes_expanded} nodes, "
                    f"{searched.stats.backtracks} backtracks"
                ),
            )
            if cost_of:
                stage.soft_cost = cost_of(searched.assignment)
            job.stages.append(stage)
            # The Phase 3 guarantee: never return less than the seed.
            if len(searched.assignment) >= len(best):
                best = searched.assignment
                unplaced = list(searched.unplaced)
        else:
            job.stages.append(
                Stage(
                    name="search",
                    ran=False,
                    skipped_because="construction already placed everything",
                    placed=len(best),
                    total=total,
                )
            )

        # --- 3. soft-cost improvement ----------------------------------------
        if cost_of is None:
            job.stages.append(
                Stage(
                    name="improvement",
                    ran=False,
                    skipped_because=(
                        "no soft-cost function for this instance type, so there "
                        "is nothing to optimise against"
                    ),
                    placed=len(best),
                    total=total,
                )
            )
        elif unplaced:
            job.stages.append(
                Stage(
                    name="improvement",
                    ran=False,
                    skipped_because=(
                        "the timetable is incomplete; annealing preserves "
                        "feasibility but cannot create it"
                    ),
                    placed=len(best),
                    total=total,
                )
            )
        else:
            from solver.annealing import solve_annealing

            started = time.perf_counter()
            improved = solve_annealing(
                instance, best, seed=seed, time_budget=anneal_budget
            )
            job.stages.append(
                Stage(
                    name="improvement",
                    ran=True,
                    placed=len(improved.assignment),
                    total=total,
                    soft_cost=improved.stats.best_total,
                    seconds=time.perf_counter() - started,
                    detail=(
                        f"simulated annealing; {improved.stats.moves_tried} moves, "
                        f"{improved.stats.initial_total} -> "
                        f"{improved.stats.best_total}"
                    ),
                )
            )
            best = improved.assignment

        job.assignment = best
        job.unplaced = unplaced

        # Always validate what is about to be handed out. A hard violation
        # reaching a user is the one failure this project treats as fatal.
        report = validate(problem, best)
        job.hard_violations = [str(v) for v in report.violations]
        job.status = DONE

    except Exception as exc:                      # noqa: BLE001 - reported, not swallowed
        job.status = FAILED
        job.error = f"{type(exc).__name__}: {exc}"

    job.finished_at = time.time()
    return job


@dataclass
class JobStore:
    """
    Jobs in flight, with a cap on how many run at once.

    The cap is the whole point. Without it, a dozen clicks on "generate" start a
    dozen CPU-bound solves on one free-tier core, every one of them slows the
    others, and the polling endpoint stops answering — a self-inflicted denial
    of service from a button.
    """

    max_concurrent: int = 1
    jobs: dict[str, Job] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def running(self) -> int:
        return sum(1 for j in self.jobs.values() if j.status in (QUEUED, RUNNING))

    def submit(self, instance, **budgets) -> Job:
        with self._lock:
            if self.running() >= self.max_concurrent:
                raise RuntimeError(
                    f"a solve is already running ({self.running()} of "
                    f"{self.max_concurrent}); wait for it to finish"
                )
            job = Job(id=uuid.uuid4().hex)
            self.jobs[job.id] = job

        thread = threading.Thread(
            target=run_pipeline,
            args=(instance,),
            kwargs={**budgets, "job": job},
            daemon=True,
            name=f"solve-{job.id[:8]}",
        )
        thread.start()
        return job

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def forget_older_than(self, seconds: float) -> int:
        """
        Drop finished jobs past their useful life.

        Without this the dict grows for the lifetime of the process. A finished
        job is interesting for as long as a client might still poll it, which is
        a minute, not a day.
        """
        cutoff = time.time() - seconds
        with self._lock:
            stale = [
                job_id
                for job_id, job in self.jobs.items()
                if job.status in (DONE, FAILED)
                and (job.finished_at or 0) < cutoff
            ]
            for job_id in stale:
                del self.jobs[job_id]
        return len(stale)