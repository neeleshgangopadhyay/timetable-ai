"""
Solving as a background job (Phase 8).

Two claims this file defends.

**The pipeline is honest about what it did.** Every stage records whether it
ran and, if not, why. A pipeline that silently skips its best stage and hands
back a worse timetable looks exactly like one that ran properly and found
nothing better, which is the single most expensive confusion this layer can
create. It was a live one when this file was written: annealing could not run on
a native institution at all, and the stage reporting is what made that visible
rather than leaving schools quietly unoptimised. The native soft cost has since
closed the gap, and test_improvement_now_runs_on_a_native_institution is the
replacement for the test that recorded it.

**A solve never blocks a request, and never runs unbounded.** comp05 proves an
unbounded search never returns; a free-tier host kills the request long before
that.
"""

import time

from core.itc import parse_itc_text
from core.schema import parse_institution
from api.jobs import DONE, FAILED, Job, JobStore, Stage, run_pipeline
from tests.test_parse import SCHOOL
from tests.test_native_conflicts import ITC_TOY


def stage_named(job: Job, name: str) -> Stage:
    return next(s for s in job.stages if s.name == name)


# --- the honest record ----------------------------------------------------


def test_every_stage_is_accounted_for_whether_or_not_it_ran():
    """Three stages reported every time, even when two were skipped."""
    job = run_pipeline(parse_institution(SCHOOL), anneal_budget=0.2)
    assert [s.name for s in job.stages] == ["construction", "search", "improvement"]


def test_a_skipped_stage_always_carries_a_reason():
    """
    A stage that did not run with an empty reason is indistinguishable from a
    stage that ran and achieved nothing.
    """
    for instance in (parse_institution(SCHOOL), parse_itc_text(ITC_TOY)):
        job = run_pipeline(instance, anneal_budget=0.2)
        for stage in job.stages:
            if not stage.ran:
                assert stage.skipped_because, f"{stage.name} skipped without a reason"


def test_improvement_now_runs_on_a_native_institution():
    """
    **THE REPLACEMENT FOR THE TEST THAT WAS SUPPOSED TO FAIL.**

    Written at Step 8.1 asserting the opposite: that improvement was SKIPPED on
    a school, because solve_annealing read instance.courses, .curricula and
    .course_of_event and a school supplied none of them. The note on it said it
    should fail once the native soft cost landed, and that is exactly how the
    gap was closed -- the whole suite went red on this one test and nothing
    else, which is a far louder signal than a comment saying the same thing,
    because a comment cannot interrupt anybody.
    """
    job = run_pipeline(parse_institution(SCHOOL), anneal_budget=0.3)
    improvement = stage_named(job, "improvement")

    assert improvement.ran is True
    assert improvement.skipped_because == ""
    assert improvement.soft_cost is not None


def test_improvement_runs_on_an_itc_instance():
    """The same code path, with the adapter that does supply a cost function."""
    job = run_pipeline(parse_itc_text(ITC_TOY), anneal_budget=0.3)
    improvement = stage_named(job, "improvement")

    assert improvement.ran is True
    assert improvement.soft_cost is not None


def test_search_is_skipped_when_construction_already_finished():
    job = run_pipeline(parse_itc_text(ITC_TOY), anneal_budget=0.2)
    search = stage_named(job, "search")

    assert search.ran is False
    assert "already placed everything" in search.skipped_because


def test_construction_always_runs():
    job = run_pipeline(parse_institution(SCHOOL), anneal_budget=0.2)
    construction = stage_named(job, "construction")

    assert construction.ran is True
    assert construction.total == len(parse_institution(SCHOOL).problem.events)


# --- what comes out -------------------------------------------------------


def test_the_result_is_validated_before_it_is_handed_over():
    """
    A hard violation reaching a user is the one failure this project treats as
    fatal, so validate() runs on every job regardless of which stages ran.
    """
    for instance in (parse_institution(SCHOOL), parse_itc_text(ITC_TOY)):
        job = run_pipeline(instance, anneal_budget=0.2)
        assert job.status == DONE
        assert job.hard_violations == []


def test_a_broken_instance_fails_the_job_rather_than_the_process():
    """
    A solver exception must land in job.error, not propagate out of a worker
    thread where nothing is waiting to catch it.
    """
    class Broken:
        problem = None

    job = run_pipeline(Broken())
    assert job.status == FAILED
    assert job.error
    assert job.finished_at is not None


def test_the_public_view_omits_the_assignment():
    """
    Polling must stay cheap. The timetable itself is a separate, larger
    response fetched once, not re-sent on every poll.
    """
    job = run_pipeline(parse_itc_text(ITC_TOY), anneal_budget=0.2)
    public = job.public()

    assert "assignment" not in public
    assert public["placed"] == len(job.assignment)
    assert public["status"] == DONE


def test_timings_are_recorded_per_stage_and_overall():
    job = run_pipeline(parse_itc_text(ITC_TOY), anneal_budget=0.3)
    assert job.seconds > 0
    assert stage_named(job, "construction").seconds > 0


# --- the store ------------------------------------------------------------


def test_a_submitted_job_is_retrievable_by_id():
    store = JobStore()
    job = store.submit(parse_institution(SCHOOL), anneal_budget=0.2)
    assert store.get(job.id) is job
    assert store.get("not-a-job-id") is None


def test_only_one_solve_runs_at_a_time():
    """
    THE CAP. Without it, a dozen clicks on "generate" start a dozen CPU-bound
    solves on one free-tier core; each slows the others and the polling endpoint
    stops answering. A self-inflicted denial of service from a button.

    The job here is given a long budget specifically so it is still running when
    the second submit arrives.
    """
    store = JobStore(max_concurrent=1)

    # A job placed in the store directly, rather than a real solve raced against
    # the clock. The toy instance finishes in milliseconds, so timing-based
    # versions of this test pass or fail depending on scheduler luck, which is
    # worse than no test: it would go green while the cap was broken.
    occupant = Job(id="already-running")
    occupant.status = "running"
    store.jobs[occupant.id] = occupant

    refused = False
    try:
        store.submit(parse_itc_text(ITC_TOY))
    except RuntimeError as exc:
        refused = True
        assert "already running" in str(exc)
    assert refused, "the second solve was allowed to start"
    assert len(store.jobs) == 1, "the refused job must not be left in the store"


def test_a_finished_job_frees_the_slot():
    store = JobStore(max_concurrent=1)
    job = store.submit(parse_itc_text(ITC_TOY), anneal_budget=0.2)

    deadline = time.time() + 10
    while store.get(job.id).status not in (DONE, FAILED) and time.time() < deadline:
        time.sleep(0.02)

    assert store.running() == 0
    store.submit(parse_itc_text(ITC_TOY), anneal_budget=0.2)


def test_finished_jobs_are_forgotten_but_running_ones_are_not():
    """
    Without eviction the dict grows for the life of the process. A finished job
    is interesting only for as long as a client might still poll it.
    """
    store = JobStore(max_concurrent=2)
    finished = run_pipeline(parse_itc_text(ITC_TOY), anneal_budget=0.2)
    finished.finished_at = time.time() - 3600
    store.jobs[finished.id] = finished

    live = Job(id="still-going")
    live.status = "running"
    store.jobs[live.id] = live

    assert store.forget_older_than(60) == 1
    assert store.get(finished.id) is None
    assert store.get(live.id) is live


def test_the_solve_does_not_block_the_caller():
    """
    The whole reason this module exists: submit() returns while the solve is
    still running, so the request can answer immediately and the client polls.
    """
    store = JobStore()
    started = time.perf_counter()
    job = store.submit(parse_itc_text(ITC_TOY), anneal_budget=3.0)
    elapsed = time.perf_counter() - started

    assert elapsed < 1.0, f"submit blocked for {elapsed:.2f}s"
    assert job.status in ("queued", "running", DONE)