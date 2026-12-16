"""
Tests for run merging and constraint coalescing (Phase 7a.2).

Two matter more than the rest:

test_periods_either_side_of_a_break_merge_into_one_run — merging has to happen
in PERIOD space, not atom space. Two periods either side of lunch are adjacent
to a human but not adjacent as atoms, because the break atoms sit between them.
Merge in atom space and every lunch break in the week splits a run in two.

test_a_subsumed_request_is_folded_into_the_one_that_contains_it — "I can't do
Fridays" plus "I can't do Friday afternoons" is one request typed twice. Leave
both and a minimal conflict names two requests where there is one, so the
administrator renegotiates a constraint whose removal changes nothing.
"""

import pytest

from core.constraints import RelaxableConstraint
from core.intervals import (
    DayRun,
    coalesce_constraints,
    describe_atoms,
    merge_runs,
    period_of_atom,
    to_day_runs,
)
from core.schema import parse_institution

# Two days, four 40-minute periods each, a 20-minute break after period 2.
# The atom is therefore gcd(40, 20) = 20 minutes, a period is two atoms, and the
# break is one closed atom sitting between periods 2 and 3.
#
#   period:   1     2    brk   3     4
#   atom:   0  1  2  3    4   5  6  7  8
TINY = {
    "institution": {"name": "Tiny", "type": "school"},
    "grid": {
        "day_start": "09:00",
        "period_minutes": 40,
        "days": [{"name": "Mon", "periods": 4}, {"name": "Tue", "periods": 4}],
        "breaks": [{"after_period": 2, "minutes": 20}],
    },
    "people": [{"id": "p1", "name": "R. Sharma", "roles": ["teacher"]}],
    "rooms": [{"id": "r1", "name": "Room 1", "kind": "classroom", "capacity": 40}],
    "groups": [{"id": "g1", "name": "Class 1", "size": 30}],
    "activities": [
        {
            "id": "a1",
            "subject": "Maths",
            "teacher": "p1",
            "group": "g1",
            "sessions": 2,
            "duration_periods": 1,
        }
    ],
}


def _tiny():
    inst = parse_institution(TINY)
    return inst, inst.problem.grid, inst.period_starts


def _constraint(cid: str, subject: str, atoms, text: str = "") -> RelaxableConstraint:
    return RelaxableConstraint(
        id=cid,
        kind="unavailability",
        description=text or cid,
        course_id=subject,
        forbidden_atoms=frozenset(atoms),
    )


# --- run merging ---------------------------------------------------------------


def test_an_empty_set_has_no_runs():
    assert merge_runs(set()) == []


def test_a_single_atom_is_a_one_long_run():
    assert merge_runs({7}) == [(7, 7)]


def test_adjacent_atoms_collapse_into_one_run():
    assert merge_runs({3, 4, 5, 6}) == [(3, 6)]


def test_a_gap_starts_a_new_run():
    assert merge_runs({1, 2, 5, 6, 9}) == [(1, 2), (5, 6), (9, 9)]


def test_order_and_duplication_in_the_input_do_not_matter():
    assert merge_runs({9, 1, 6, 2, 5}) == merge_runs([1, 2, 5, 6, 9])


# --- atoms to periods -------------------------------------------------------------


def test_every_atom_of_a_period_maps_to_that_period():
    """A period is two atoms here, so an atom mid-period still belongs to it."""
    _, grid, starts = _tiny()
    assert period_of_atom(0, grid, starts) == 1
    assert period_of_atom(1, grid, starts) == 1
    assert period_of_atom(2, grid, starts) == 2
    assert period_of_atom(3, grid, starts) == 2


def test_a_break_atom_belongs_to_no_period():
    """Which is exactly what None means — not period zero, not a guess."""
    _, grid, starts = _tiny()
    assert period_of_atom(4, grid, starts) is None


def test_periods_after_a_break_are_numbered_correctly():
    _, grid, starts = _tiny()
    assert period_of_atom(5, grid, starts) == 3
    assert period_of_atom(7, grid, starts) == 4


def test_the_second_day_numbers_its_periods_from_one_again():
    inst, grid, starts = _tiny()
    monday_first = starts[0][0]
    tuesday_first = starts[1][0]
    assert monday_first != tuesday_first
    assert period_of_atom(tuesday_first, grid, starts) == 1


# --- day runs -----------------------------------------------------------------------


def test_periods_either_side_of_a_break_merge_into_one_run():
    """
    THE ONE THAT JUSTIFIES WORKING IN PERIOD SPACE. Periods 2 and 3 are
    separated by a closed break atom, so in atom space they are not adjacent and
    would be reported as two runs. To a human they are one stretch of the
    morning. Merging after mapping to periods gets this right; merging before
    would split a run at every break in the week.
    """
    _, grid, starts = _tiny()
    atoms = {2, 3, 5, 6}             # periods 2 and 3, break atom 4 untouched
    assert to_day_runs(atoms, grid, starts) == [
        DayRun(day=0, first_period=2, last_period=3)
    ]


def test_closed_atoms_in_the_input_are_ignored_rather_than_breaking_the_run():
    _, grid, starts = _tiny()
    assert to_day_runs({2, 3, 4, 5, 6}, grid, starts) == [
        DayRun(day=0, first_period=2, last_period=3)
    ]


def test_runs_are_reported_per_day_in_day_order():
    inst, grid, starts = _tiny()
    atoms = set(grid.day_atoms(1)) | {0, 1}
    runs = to_day_runs(atoms, grid, starts)
    assert runs[0] == DayRun(day=0, first_period=1, last_period=1)
    assert runs[-1] == DayRun(day=1, first_period=1, last_period=4)


def test_a_genuine_gap_still_produces_two_runs():
    _, grid, starts = _tiny()
    atoms = {0, 1, 7, 8}             # periods 1 and 4, nothing between
    assert to_day_runs(atoms, grid, starts) == [
        DayRun(day=0, first_period=1, last_period=1),
        DayRun(day=0, first_period=4, last_period=4),
    ]


# --- descriptions ----------------------------------------------------------------------


def test_a_whole_day_is_described_as_all_day():
    """
    "Friday all day" is a sentence an administrator can act on; "Friday periods
    1-8" is one they have to decode first.
    """
    inst, grid, starts = _tiny()
    names = [d.name for d in inst.days]
    totals = {i: d.periods for i, d in enumerate(inst.days)}
    text = describe_atoms(set(grid.day_atoms(0)), grid, starts, names, totals)
    assert text == "Mon all day"


def test_a_single_period_is_described_in_the_singular():
    inst, grid, starts = _tiny()
    names = [d.name for d in inst.days]
    assert describe_atoms({0, 1}, grid, starts, names) == "Mon period 1"


def test_several_days_are_joined():
    inst, grid, starts = _tiny()
    names = [d.name for d in inst.days]
    tuesday_period_one = starts[1][0]
    text = describe_atoms({0, 1, 2, 3, tuesday_period_one}, grid, starts, names)
    assert text.startswith("Mon periods 1-2")
    assert "Tue period 1" in text


def test_an_atom_outside_the_grid_raises_rather_than_being_skipped():
    """
    Deliberate, and the same principle as Event.occupied_atoms raising instead
    of truncating. An atom index past the end of the week means the caller is
    holding a set built against a DIFFERENT grid — a week that has since been
    reconfigured, say. Returning None there would make a grid mismatch
    invisible and quietly describe the wrong days; the same reason Phase 6
    refuses to report "don't know" as "no".
    """
    _, grid, starts = _tiny()
    with pytest.raises(ValueError, match="out of range"):
        period_of_atom(grid.total_atoms, grid, starts)


def test_atoms_that_are_all_closed_describe_as_no_teaching_time():
    _, grid, starts = _tiny()
    assert describe_atoms({4}, grid, starts) == "no teaching time"


def test_missing_day_names_fall_back_without_crashing():
    _, grid, starts = _tiny()
    assert describe_atoms({0, 1}, grid, starts) == "day 0 period 1"


# --- coalescing ---------------------------------------------------------------------------


def test_nothing_to_merge_leaves_everything_alone():
    constraints = [
        _constraint("c1", "p1", {0, 1}),
        _constraint("c2", "p1", {7, 8}),
    ]
    result = coalesce_constraints(constraints)
    assert len(result.constraints) == 2
    assert not result.changed


def test_a_subsumed_request_is_folded_into_the_one_that_contains_it():
    """
    THE OTHER IMPORTANT ONE. "I can't do Mondays" plus "I can't do Monday
    afternoons" is one request typed twice. Keep both and a minimal conflict
    lists two requests where there is one, so the administrator renegotiates a
    constraint whose removal changes nothing and concludes the tool is broken.
    """
    whole_day = _constraint("c1", "p1", range(0, 9), "cannot teach Monday")
    afternoon = _constraint("c2", "p1", {7, 8}, "cannot teach Monday afternoon")

    result = coalesce_constraints([whole_day, afternoon])

    assert len(result.constraints) == 1
    survivor = result.constraints[0]
    assert survivor.id == "c1"
    assert {7, 8} <= survivor.forbidden_atoms
    assert result.absorbed == (("c2", "c1"),)


def test_the_bigger_request_survives_regardless_of_input_order():
    whole_day = _constraint("c1", "p1", range(0, 9))
    afternoon = _constraint("c2", "p1", {7, 8})
    for order in ([whole_day, afternoon], [afternoon, whole_day]):
        result = coalesce_constraints(order)
        assert [c.id for c in result.constraints] == ["c1"]


def test_a_partial_overlap_unions_both_and_keeps_both_statements():
    """
    When the newcomer is not a pure subset the surviving wording has to admit it
    covers more now — silently widening someone's stated unavailability without
    saying so is worse than keeping two constraints.
    """
    morning = _constraint("c1", "p1", {0, 1, 2, 3}, "cannot teach Monday morning")
    midday = _constraint("c2", "p1", {3, 5, 6}, "cannot teach around lunch")

    result = coalesce_constraints([morning, midday])

    assert len(result.constraints) == 1
    survivor = result.constraints[0]
    assert survivor.forbidden_atoms == frozenset({0, 1, 2, 3, 5, 6})
    assert "morning" in survivor.description
    assert "lunch" in survivor.description


def test_adjacent_requests_merge_even_though_the_sets_are_disjoint():
    """
    "Periods 1-2" and "periods 3-4" are one stretch to a human. Testing only
    intersection would leave them as two.
    """
    first = _constraint("c1", "p1", {0, 1, 2, 3})
    second = _constraint("c2", "p1", {4, 5, 6})
    result = coalesce_constraints([first, second])
    assert len(result.constraints) == 1


def test_requests_for_different_people_are_never_merged():
    """
    Two teachers both unavailable on Monday are two separate things to
    renegotiate with two separate people, however identical their atom sets.
    """
    sharma = _constraint("c1", "p1", range(0, 9), "Sharma cannot teach Monday")
    nair = _constraint("c2", "p2", range(0, 9), "Nair cannot teach Monday")

    result = coalesce_constraints([sharma, nair])

    assert len(result.constraints) == 2
    assert not result.changed
    assert {c.course_id for c in result.constraints} == {"p1", "p2"}


def test_three_requests_collapse_to_one_and_report_both_absorptions():
    whole = _constraint("c1", "p1", range(0, 9))
    part_a = _constraint("c2", "p1", {0, 1})
    part_b = _constraint("c3", "p1", {7, 8})

    result = coalesce_constraints([whole, part_a, part_b])

    assert len(result.constraints) == 1
    assert sorted(result.absorbed) == [("c2", "c1"), ("c3", "c1")]


def test_coalescing_never_loses_a_forbidden_atom():
    """
    The safety property: merging may reduce the number of constraints but must
    never reduce what is forbidden, or a request would be silently relaxed.
    """
    constraints = [
        _constraint("c1", "p1", {0, 1, 2}),
        _constraint("c2", "p1", {2, 3}),
        _constraint("c3", "p1", {7, 8}),
        _constraint("c4", "p2", {0, 1}),
    ]
    before = {c.course_id: set() for c in constraints}
    for c in constraints:
        before[c.course_id] |= set(c.forbidden_atoms)

    result = coalesce_constraints(constraints)

    after = {c.course_id: set() for c in result.constraints}
    for c in result.constraints:
        after[c.course_id] |= set(c.forbidden_atoms)

    assert after == before


def test_an_empty_list_coalesces_to_nothing():
    result = coalesce_constraints([])
    assert result.constraints == ()
    assert not result.changed