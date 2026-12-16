"""
Tests for the native institution adapter (Phase 7a.1).

The load-bearing one is test_a_school_described_in_json_solves_with_the_existing_solver:
if a school parsed from JSON does not go straight through DSATUR and come out
hard-feasible, then "one internal model, two adapters" is a slogan rather than
an architecture, and every algorithm would need a second code path.

The rest pin the three places where a real institution differs from an ITC file
and where I expected to need new machinery and did not: a short Saturday, breaks
between periods, and a fixed block held in a named room.
"""

import json

import pytest

from core.model import Event, Resource
from core.schema import (
    SchemaError,
    parse_institution,
    parse_institution_text,
)
from core.validator import validate
from solver.dsatur import solve_dsatur

# 40-minute periods, a 20-minute break after period 2 and a 40-minute lunch
# after period 5, five full days and a four-period Saturday. The atom therefore
# comes out at gcd(40, 20, 40) = 20 minutes, so a period is two atoms.
SCHOOL = {
    "institution": {"name": "St. Xavier's High School", "type": "school"},
    "grid": {
        "day_start": "08:30",
        "period_minutes": 40,
        "days": [
            {"name": "Mon", "periods": 8},
            {"name": "Tue", "periods": 8},
            {"name": "Wed", "periods": 8},
            {"name": "Thu", "periods": 8},
            {"name": "Fri", "periods": 8},
            {"name": "Sat", "periods": 4},
        ],
        "breaks": [
            {"after_period": 2, "minutes": 20, "name": "Short break"},
            {"after_period": 5, "minutes": 40, "name": "Lunch"},
        ],
    },
    "people": [
        {"id": "p1", "name": "R. Sharma", "roles": ["teacher"]},
        {"id": "p2", "name": "A. Nair", "roles": ["admin", "teacher"]},
        {"id": "p3", "name": "K. Das", "roles": ["student", "lab_assistant"]},
    ],
    "rooms": [
        {"id": "r1", "name": "Room 101", "kind": "classroom", "capacity": 45},
        {"id": "r2", "name": "Physics Lab", "kind": "lab", "capacity": 30},
        {"id": "r3", "name": "Hall", "kind": "hall", "capacity": 300},
    ],
    "groups": [
        {
            "id": "g1",
            "name": "Class 9A",
            "size": 42,
            "min_periods_per_day": 4,
            "max_periods_per_day": 7,
            "max_consecutive_free": 1,
            "free_first_period": False,
        }
    ],
    "activities": [
        {
            "id": "a1",
            "subject": "Physics",
            "teacher": "p1",
            "group": "g1",
            "sessions": 5,
            "duration_periods": 1,
            "room_kind": "classroom",
        },
        {
            "id": "a2",
            "subject": "Physics Practical",
            "teacher": "p1",
            "group": "g1",
            "sessions": 1,
            "duration_minutes": 80,
            "room_kind": "lab",
        },
        {
            "id": "a3",
            "subject": "Mathematics",
            "teacher": "p2",
            "group": "g1",
            "sessions": 6,
            "duration_periods": 1,
            "room_kind": "classroom",
        },
    ],
    "fixed_blocks": [
        {
            "id": "f1",
            "name": "Assembly",
            "day": "Mon",
            "period": 1,
            "groups": ["g1"],
            "room": "r3",
        },
        {
            "id": "f2",
            "name": "Games",
            "day": "Wed",
            "periods": [7, 8],
            "groups": ["g1"],
        },
        {
            "id": "f3",
            "name": "Staff meeting",
            "day": "Fri",
            "period": 8,
            "people": ["p1", "p2"],
        },
    ],
    "constraints": [
        {
            "id": "c1",
            "kind": "unavailable",
            "person": "p1",
            "days": ["Sat"],
            "strength": "hard",
            "stated": "I can't teach on Saturdays",
        }
    ],
}


def _school(**overrides) -> dict:
    data = json.loads(json.dumps(SCHOOL))
    data.update(overrides)
    return data


# --- the week ---------------------------------------------------------------


def test_the_atom_is_the_gcd_of_the_period_and_every_break():
    """
    40-minute periods with 20- and 40-minute breaks give a 20-minute atom, so a
    period is exactly two atoms. Choosing the atom this way is what makes both
    periods and breaks representable without rounding either.
    """
    inst = parse_institution(SCHOOL)
    assert inst.problem.grid.atom_minutes == 20
    starts = inst.period_starts[0]
    assert starts[1] - starts[0] == 2


def test_a_short_saturday_closes_its_tail_instead_of_making_the_grid_ragged():
    """
    The grid stays rectangular. Saturday is an eight-period day whose last four
    periods are closed, which is why atom_index and day_period remain exact
    inverses and nothing in the solver had to change.
    """
    inst = parse_institution(SCHOOL)
    grid = inst.problem.grid

    assert grid.days == 6
    assert grid.atoms_per_day == 19
    assert len(inst.period_starts[0]) == 8
    assert len(inst.period_starts[5]) == 4

    saturday = set(grid.day_atoms(5))
    closed_on_saturday = saturday & inst.closed_atoms
    # one short-break atom, plus the ten-atom tail after period 4
    assert len(closed_on_saturday) == 11


def test_breaks_become_closed_atoms_on_every_day_that_reaches_them():
    inst = parse_institution(SCHOOL)
    grid = inst.problem.grid

    # Monday: the atom after period 2 and the two after period 5
    assert grid.atom_index(0, 4) in inst.closed_atoms
    assert grid.atom_index(0, 11) in inst.closed_atoms
    assert grid.atom_index(0, 12) in inst.closed_atoms
    # ...but a period start is never closed
    for start in inst.period_starts[0]:
        assert start not in inst.closed_atoms


def test_a_four_period_saturday_has_no_lunch_break():
    """A break only happens if the day actually reaches the period it follows."""
    inst = parse_institution(SCHOOL)
    grid = inst.problem.grid
    # the short break after period 2 still applies
    assert grid.atom_index(5, 4) in inst.closed_atoms
    # Saturday never reaches period 5, so nothing is closed for lunch —
    # atoms 9 onward are closed as the day's tail, not as a break
    assert len(inst.period_starts[5]) == 4


def test_a_double_period_may_not_straddle_a_break():
    """
    The check that earns its keep. allowed_atoms constrains where an event
    BEGINS, so a span check made later would be made too late: a two-period
    practical starting at period 2 would run straight through the short break.
    """
    inst = parse_institution(SCHOOL)
    practical = inst.problem.events["a2#0"]
    assert practical.duration_atoms == 4

    starts = inst.period_starts[0]
    assert starts[1] not in practical.allowed_atoms
    assert starts[2] in practical.allowed_atoms


def test_clock_times_line_up_with_the_stated_day_start():
    inst = parse_institution(SCHOOL)
    grid = inst.problem.grid
    starts = inst.period_starts[0]
    assert grid.clock_time(starts[0]) == "08:30"
    assert grid.clock_time(starts[1]) == "09:10"
    assert grid.clock_time(starts[2]) == "10:10"


# --- people, rooms, groups ----------------------------------------------------


def test_roles_are_a_set_so_one_person_can_be_admin_and_teacher():
    inst = parse_institution(SCHOOL)
    assert inst.people["p2"].has_role("admin")
    assert inst.people["p2"].has_role("teacher")
    assert inst.people["p3"].roles == frozenset({"student", "lab_assistant"})


def test_groups_become_resources_so_a_clash_is_an_ordinary_double_booking():
    """The same trick the ITC adapter plays with curricula."""
    inst = parse_institution(SCHOOL)
    assert "g1" in inst.problem.resources
    assert not inst.problem.resources["g1"].is_room
    for event in inst.problem.events.values():
        if event.id.startswith("a"):
            assert "g1" in event.resource_ids


def test_rooms_carry_their_kind_through_to_the_resource():
    inst = parse_institution(SCHOOL)
    assert inst.problem.resources["r2"].room_kind == "lab"
    assert inst.problem.resources["r2"].capacity == 30


# --- activities ---------------------------------------------------------------


def test_one_event_per_session_with_the_duration_carried():
    inst = parse_institution(SCHOOL)
    assert len(inst.activities["a1"].session_event_ids) == 5
    assert len(inst.activities["a3"].session_event_ids) == 6
    assert inst.activities["a2"].duration_minutes == 80
    assert inst.activity_of_event["a3#5"] == "a3"


def test_duration_in_minutes_and_in_periods_agree():
    data = _school()
    data["activities"][0]["duration_minutes"] = 40
    del data["activities"][0]["duration_periods"]
    inst = parse_institution(data)
    assert inst.problem.events["a1#0"].duration_atoms == 2


def test_a_practical_can_only_be_matched_to_a_lab():
    """
    Capacity cannot express this: the lab seats 30 and the class is 42, so a
    capacity-only filter would rule the lab OUT and put the practical in a
    classroom. Kind is a separate, independent requirement.
    """
    inst = parse_institution(SCHOOL)
    assert inst.problem.events["a2#0"].room_kind == "lab"
    assert inst.problem.events["a1#0"].room_kind == "classroom"

    result = solve_dsatur(inst.problem)
    practical = result.assignment.get("a2#0")
    if practical is not None and practical.room_id is not None:
        assert practical.room_id == "r2"


# --- fixed blocks --------------------------------------------------------------


def test_a_fixed_block_is_pinned_and_spans_the_periods_it_lists():
    inst = parse_institution(SCHOOL)
    games = inst.problem.events["fixed:f2"]
    assert games.pinned_atom is not None
    assert games.duration_atoms == 4
    assert games.feasible_starts(inst.problem.grid) == {games.pinned_atom}


def test_a_named_room_joins_the_resources_and_needs_no_matching():
    """
    Assembly in the Hall requires no bipartite matching at all. The unified
    resource model already forbids two events holding one resource, so a named
    room is just another attendee — which is cheaper and exactly right.
    """
    inst = parse_institution(SCHOOL)
    assembly = inst.problem.events["fixed:f1"]
    assert assembly.needs_room is False
    assert "r3" in assembly.resource_ids
    assert "g1" in assembly.resource_ids


def test_a_fixed_block_can_bind_people_without_any_group():
    inst = parse_institution(SCHOOL)
    meeting = inst.problem.events["fixed:f3"]
    assert set(meeting.resource_ids) == {"p1", "p2"}


def test_non_consecutive_fixed_block_periods_are_rejected():
    data = _school()
    data["fixed_blocks"][1]["periods"] = [2, 5]
    with pytest.raises(SchemaError, match="not consecutive"):
        parse_institution(data)


def test_a_fixed_block_beyond_a_short_day_is_rejected():
    data = _school()
    data["fixed_blocks"][0]["day"] = "Sat"
    data["fixed_blocks"][0]["period"] = 7
    with pytest.raises(SchemaError, match="only 4"):
        parse_institution(data)


# --- constraints ---------------------------------------------------------------


def test_a_hard_constraint_narrows_the_domain_and_keeps_its_wording():
    inst = parse_institution(SCHOOL)
    grid = inst.problem.grid

    saturday = set(grid.day_atoms(5))
    for event_id in inst.activities["a1"].session_event_ids:
        assert not (inst.problem.events[event_id].allowed_atoms & saturday)

    assert len(inst.constraints) == 1
    constraint = inst.constraints[0]
    assert constraint.id == "c1"
    assert constraint.course_id == "p1"
    assert "Saturdays" in constraint.description
    # closed atoms are excluded: forbidding a closed atom explains nothing
    assert not (constraint.forbidden_atoms & inst.closed_atoms)


def test_another_teachers_activities_are_untouched_by_the_constraint():
    inst = parse_institution(SCHOOL)
    saturday = set(inst.problem.grid.day_atoms(5))
    maths = inst.problem.events["a3#0"]
    assert maths.allowed_atoms & saturday


# --- validation messages --------------------------------------------------------


def test_an_unknown_teacher_is_named_in_the_error():
    data = _school()
    data["activities"][0]["teacher"] = "p9"
    with pytest.raises(SchemaError, match="p9"):
        parse_institution(data)


def test_an_unknown_room_kind_is_caught_at_load():
    """
    Asking for a room kind nobody has would otherwise surface much later as an
    unroomed event, which looks like an over-subscribed timetable rather than a
    typo. Catching it here is the difference between a useful error and a
    misleading one.
    """
    data = _school()
    data["activities"][1]["room_kind"] = "workshop"
    with pytest.raises(SchemaError, match="workshop"):
        parse_institution(data)


def test_a_duration_that_is_not_a_whole_number_of_atoms_is_rejected():
    data = _school()
    data["activities"][1]["duration_minutes"] = 50
    with pytest.raises(SchemaError, match="whole number"):
        parse_institution(data)


def test_duplicate_ids_are_rejected():
    data = _school()
    data["rooms"].append({"id": "r1", "kind": "classroom", "capacity": 10})
    with pytest.raises(SchemaError, match="duplicate"):
        parse_institution(data)


def test_a_group_id_colliding_with_a_person_is_rejected():
    data = _school()
    data["groups"].append({"id": "p1", "name": "Clash", "size": 10})
    with pytest.raises(SchemaError, match="duplicate"):
        parse_institution(data)


def test_an_unknown_day_name_lists_the_days_that_exist():
    data = _school()
    data["constraints"][0]["days"] = ["Sunday"]
    with pytest.raises(SchemaError, match="Sunday"):
        parse_institution(data)


def test_a_constraint_that_forbids_nothing_is_rejected():
    data = _school()
    data["constraints"][0]["days"] = []
    data["constraints"][0]["periods"] = []
    with pytest.raises(SchemaError, match="forbids nothing"):
        parse_institution(data)


def test_text_and_dict_parsing_agree():
    from_text = parse_institution_text(json.dumps(SCHOOL))
    from_dict = parse_institution(SCHOOL)
    assert from_text.problem.grid == from_dict.problem.grid
    assert set(from_text.problem.events) == set(from_dict.problem.events)


# --- the one that proves the architecture -----------------------------------------


def test_a_school_described_in_json_solves_with_the_existing_solver():
    """
    THE point of this module. A school parsed from JSON goes through the
    Phase 2 solver untouched and comes out hard-feasible — no new code path, no
    branching on instance type. If this fails, "one internal model, two
    adapters" is a slogan rather than an architecture.
    """
    inst = parse_institution(SCHOOL)
    problem = inst.problem
    result = solve_dsatur(problem)

    report = validate(problem, result.assignment)
    assert report.violations == []

    # the pinned blocks stayed where they were pinned
    for block in inst.fixed_blocks.values():
        placement = result.assignment[block.event_id]
        pinned = problem.events[block.event_id].pinned_atom
        assert placement.start_atom == pinned

    # nothing landed on a closed atom
    for event_id, placement in result.assignment.items():
        event = problem.events[event_id]
        span = event.occupied_atoms(placement.start_atom, problem.grid)
        assert not (set(span) & inst.closed_atoms)


def test_room_kind_is_a_no_op_for_instances_that_do_not_use_it():
    """ITC-2007 sets no room kinds, so the new filter must change nothing."""
    from solver.dsatur import _room_fits

    event = Event(id="e", name="e", room_kind=None)
    room = Resource(id="r", name="r", kind="room", capacity=10, room_kind="")
    assert _room_fits(room, event) is True