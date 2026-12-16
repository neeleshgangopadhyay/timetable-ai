"""
Phase 6's conflict machinery running on a native institution (Phase 7a.3a).

This file exists because wiring the two together found a defect that **failed
silently**, which is the worst kind this project has produced so far.

`problem_with` rebuilds each event's domain from the constraints currently in
force. Two assumptions in it were true for ITC-2007 and false here:

  1. "every atom is a legal start" — true for ITC, where a lecture occupies one
     period and any period will do. False for the native schema, where a start
     must be a period boundary whose whole span clears the breaks and the tail
     of a short day. Rebuilding from all atoms re-admitted mid-period and
     break-atom starts, so the oracle would have called impossible timetables
     possible.

  2. "an event's subject is the thing constraints are keyed by" — true for ITC,
     where both are the course. False here: constraints are keyed by PERSON, so
     that an explanation can name a teacher rather than a subject code, while
     events belong to activities. The join silently matched nothing, the search
     found no constraints to drop, and a week with its only teacher barred from
     every day came back `satisfiable`.

Neither raised. Both produced a confident wrong answer, which is precisely the
failure Phase 6's four-status design exists to prevent — and it reappeared one
layer down, in the plumbing rather than the algorithm.
"""

import json

import pytest

from core.constraints import problem_with
from core.itc import parse_itc_text
from core.schema import parse_institution
from solver.mus import FeasibilityOracle, deletion_mus, quickxplain, verify_minimal
from tests.test_intervals import TINY


def _school(constraints: list[dict]) -> dict:
    data = json.loads(json.dumps(TINY))
    data["constraints"] = constraints
    return data


MONDAY_OFF = {
    "id": "c-mon",
    "kind": "unavailable",
    "person": "p1",
    "days": ["Mon"],
    "strength": "hard",
    "stated": "R. Sharma cannot teach Monday",
}
TUESDAY_OFF = {
    "id": "c-tue",
    "kind": "unavailable",
    "person": "p1",
    "days": ["Tue"],
    "strength": "hard",
    "stated": "R. Sharma cannot teach Tuesday",
}


# --- the two silent failures ---------------------------------------------------


def test_a_week_with_no_teaching_time_left_is_a_conflict_not_satisfiable():
    """
    THE REGRESSION TEST. TINY has one teacher, one activity needing two
    sessions, and two days. Bar that teacher from both days and no timetable
    exists — there is nowhere at all to put either session.

    Before the event-to-person join was added this returned `satisfiable` after
    a single feasibility check, because the constraints were keyed by person and
    the events by activity, so nothing matched and the search had nothing to
    drop. An administrator would have been told their request was harmless while
    it made the week impossible.
    """
    inst = parse_institution(_school([MONDAY_OFF, TUESDAY_OFF]))
    oracle = FeasibilityOracle(inst, list(inst.constraints))
    result = quickxplain(oracle, list(inst.constraints))

    assert result.status == "conflict"
    assert {c.id for c in result.core} == {"c-mon", "c-tue"}


def test_rebuilding_domains_never_re_admits_a_closed_atom():
    """
    THE OTHER ONE. The native domain for a session is period STARTS whose span
    is clear — [0, 2, 5, 7, ...] on this grid, not every atom. Rebuilding from
    "all atoms in the week" would hand back starts at atom 1 (mid-period) and
    atom 4 (a closed break atom), and the oracle would then answer about a
    looser problem than the one the user posed.
    """
    inst = parse_institution(_school([]))
    rebuilt = problem_with(inst, [], set())

    for event_id, event in rebuilt.events.items():
        assert event.allowed_atoms is not None
        assert not (set(event.allowed_atoms) & inst.closed_atoms), event_id
        assert set(event.allowed_atoms) <= set(inst.baseline_atoms[event_id])


def test_the_baseline_is_exactly_the_unconstrained_domain():
    inst = parse_institution(_school([]))
    rebuilt = problem_with(inst, [], set())

    for event_id, event in rebuilt.events.items():
        assert set(event.allowed_atoms) == set(inst.baseline_atoms[event_id])


# --- the chain behaving correctly ------------------------------------------------


def test_one_day_off_is_satisfiable():
    """
    The other half of the regression: a correct `satisfiable` has to still be
    reachable, or the fix would just have inverted the bug. Four periods on
    Tuesday is ample for two sessions.
    """
    inst = parse_institution(_school([MONDAY_OFF]))
    oracle = FeasibilityOracle(inst, list(inst.constraints))
    result = quickxplain(oracle, list(inst.constraints))

    assert result.status == "satisfiable"
    assert result.core == []


def test_no_constraints_at_all_is_satisfiable():
    inst = parse_institution(_school([]))
    oracle = FeasibilityOracle(inst, [])
    assert quickxplain(oracle, []).status == "satisfiable"


def test_the_core_is_verified_minimal_independently_of_how_it_was_found():
    """
    Same discipline as Phase 6: two algorithms agreeing is not evidence when
    they could be wrong the same way, so the properties are re-checked from
    scratch against the oracle.
    """
    inst = parse_institution(_school([MONDAY_OFF, TUESDAY_OFF]))
    oracle = FeasibilityOracle(inst, list(inst.constraints))
    result = quickxplain(oracle, list(inst.constraints))

    infeasible, minimal = verify_minimal(oracle, result.core)
    assert infeasible
    assert minimal


def test_both_extraction_algorithms_agree_on_the_native_instance():
    inst = parse_institution(_school([MONDAY_OFF, TUESDAY_OFF]))

    by_quickxplain = quickxplain(
        FeasibilityOracle(inst, list(inst.constraints)), list(inst.constraints)
    )
    by_deletion = deletion_mus(
        FeasibilityOracle(inst, list(inst.constraints)), list(inst.constraints)
    )

    assert by_quickxplain.status == by_deletion.status == "conflict"
    assert {c.id for c in by_quickxplain.core} == {c.id for c in by_deletion.core}


def test_the_explanation_uses_the_words_the_teacher_actually_typed():
    """
    The whole point of carrying `stated` through the schema. A conflict report
    naming {c-mon, c-tue} is a bug tracker; one naming "R. Sharma cannot teach
    Monday" is something an administrator can act on without a lookup table.
    """
    inst = parse_institution(_school([MONDAY_OFF, TUESDAY_OFF]))
    oracle = FeasibilityOracle(inst, list(inst.constraints))
    text = quickxplain(oracle, list(inst.constraints)).explain()

    assert "R. Sharma cannot teach Monday" in text
    assert "R. Sharma cannot teach Tuesday" in text
    assert "c-mon" not in text


def test_a_pinned_block_is_governed_by_no_relaxable_constraint():
    """
    A fixed block belongs to no activity and no teacher's request, so it must
    keep its single pinned atom through every rebuild. An event in none of the
    subject maps has to pass through untouched rather than being handed the
    whole week.
    """
    data = _school([MONDAY_OFF])
    data["fixed_blocks"] = [
        {"id": "f1", "name": "Assembly", "day": "Mon", "period": 1, "groups": ["g1"]}
    ]
    inst = parse_institution(data)
    rebuilt = problem_with(inst, list(inst.constraints), {"c-mon"})

    pinned = inst.problem.events["fixed:f1"].pinned_atom
    assert set(rebuilt.events["fixed:f1"].allowed_atoms) == {pinned}


# --- ITC must be completely unaffected ---------------------------------------------


ITC_TOY = """Name: Toy
Courses: 2
Rooms: 1
Days: 1
Periods_per_day: 2
Curricula: 1
Constraints: 0

COURSES:
A T1 1 1 10
B T2 1 1 10

ROOMS:
R1 100

CURRICULA:
Cur1 2 A B

UNAVAILABILITY_CONSTRAINTS:

END.
"""


def test_an_itc_instance_with_no_baseline_still_gets_every_atom():
    """
    `baseline_atoms` is optional, and its absence must mean exactly what it
    meant before it existed: any atom is a legal start. If this drifts, every
    published benchmark figure drifts with it.
    """
    instance = parse_itc_text(ITC_TOY)
    assert not hasattr(instance, "baseline_atoms")

    rebuilt = problem_with(instance, [], set())
    every_atom = set(range(instance.problem.grid.total_atoms))
    for event in rebuilt.events.values():
        assert set(event.allowed_atoms) == every_atom