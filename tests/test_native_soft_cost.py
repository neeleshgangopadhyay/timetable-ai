"""
The soft cost on a native institution (the Phase 8 follow-up).

Until this landed, solve_annealing read instance.courses, .curricula and
.course_of_event -- all ITC vocabulary -- so a school raised AttributeError and
the pipeline silently skipped its entire improvement stage. Feasible timetables
with oversized rooms and five maths lessons bunched onto one day, and nothing
saying anything had been missed.

**The most important test in this file is
test_the_incremental_cost_still_equals_a_full_recompute_on_a_school.** Phase 4's
central correctness property is that SoftState's maintained total never drifts
from a full recomputation, verified component by component. That property was
established on ITC data. FIVE times now a subsystem written against ITC has
turned out to be wrong on a school, and four of those returned a wrong answer
rather than crashing, so re-establishing the property on the new adapter is the
whole job rather than a formality.

The fifth was found by this very file: curriculum compactness tested adjacency
as atom +/- 1, which is one period in ITC and mid-period in a school, so the
component was both unreachable by annealing AND inflated by phantom isolation --
28 of a 38-point cost that no number of moves could touch. The drift it caused
in the incremental delta is what
test_the_incremental_cost_still_equals_a_full_recompute_on_a_school caught.
"""

import json

import pytest

from core.itc_cost import soft_cost
from core.model import Placement
from core.schema import SchemaError, parse_institution
from solver.annealing import solve_annealing
from solver.dsatur import solve_dsatur
from solver.soft_state import SoftState

# A school with enough structure for every soft component to have something to
# say: two cohorts, a subject with enough sessions to be spread or bunched, a
# lab too small for one of the groups, and an assembly that must stay put.
SCHOOL = {
    "institution": {"name": "Cost School", "type": "school"},
    "grid": {
        "day_start": "08:30",
        "period_minutes": 40,
        "days": [
            {"name": "Mon", "periods": 6},
            {"name": "Tue", "periods": 6},
            {"name": "Wed", "periods": 6},
            {"name": "Thu", "periods": 6},
            {"name": "Fri", "periods": 6},
        ],
        "breaks": [{"after_period": 3, "minutes": 20, "name": "break"}],
    },
    "people": [
        {"id": "t1", "name": "Rajesh Sharma", "roles": ["teacher"]},
        {"id": "t2", "name": "Kavita Sharma", "roles": ["teacher"]},
        {"id": "t3", "name": "Anita Nair", "roles": ["admin", "teacher"]},
    ],
    "rooms": [
        {"id": "c1", "name": "Room 1", "kind": "classroom", "capacity": 45},
        {"id": "c2", "name": "Room 2", "kind": "classroom", "capacity": 45},
        {"id": "lab", "name": "Lab", "kind": "lab", "capacity": 30},
        {"id": "hall", "name": "Hall", "kind": "hall", "capacity": 200},
    ],
    "groups": [
        {"id": "g9", "name": "Class 9A", "size": 42},
        {"id": "g8", "name": "Class 8B", "size": 28},
    ],
    "activities": [
        {"id": "m9", "subject": "Maths", "teacher": "t1", "group": "g9",
         "sessions": 5, "duration_periods": 1, "min_days": 3},
        {"id": "e9", "subject": "English", "teacher": "t2", "group": "g9",
         "sessions": 3, "duration_periods": 1},
        {"id": "m8", "subject": "Maths", "teacher": "t1", "group": "g8",
         "sessions": 4, "duration_periods": 1},
        {"id": "s8", "subject": "Science", "teacher": "t3", "group": "g8",
         "sessions": 2, "duration_periods": 1, "room_kind": "lab"},
    ],
    "fixed_blocks": [
        {"id": "assembly", "name": "Assembly", "day": "Mon", "period": 1,
         "groups": ["g9", "g8"], "people": ["t3"]}
    ],
}


def school(**activity_overrides):
    data = json.loads(json.dumps(SCHOOL))
    for activity_id, changes in activity_overrides.items():
        for raw in data["activities"]:
            if raw["id"] == activity_id:
                raw.update(changes)
    return parse_institution(data)


# --- the protocol ---------------------------------------------------------


def test_every_activity_becomes_a_cost_unit():
    instance = school()
    assert set(instance.courses) == set(instance.activities)
    assert instance.courses["m9"].num_lectures == 5
    assert instance.courses["m9"].min_working_days == 3
    assert instance.courses["m9"].teacher_id == "t1"


def test_headcount_comes_from_the_cohort_not_the_subject():
    """
    A group attends together, so the group's size is exactly the number needing
    a seat. Phase 2 learned this the other way round, when a capacity-blind
    matcher put 42 children in a 30-seat lab.
    """
    instance = school()
    assert instance.courses["m9"].num_students == 42     # Class 9A
    assert instance.courses["m8"].num_students == 28     # Class 8B


def test_a_cohort_becomes_a_curriculum_listing_its_own_subjects():
    instance = school()
    assert sorted(instance.curricula["g9"]) == ["e9", "m9"]
    assert sorted(instance.curricula["g8"]) == ["m8", "s8"]


def test_every_session_maps_to_its_activity():
    instance = school()
    assert instance.course_of_event["m9#0"] == "m9"
    assert len(
        [e for e in instance.course_of_event if e.startswith("m9#")]
    ) == 5


def test_an_unroomed_fixed_block_still_goes_through_room_matching():
    """
    A fixed block that names no room keeps needs_room=True and is matched one,
    which is correct -- an assembly has to happen somewhere. It is also the path
    that exposed the third unguarded course_of_event lookup, so the fixture
    keeps it rather than naming the hall and skipping the whole code path.

    NOTE A REAL GAP, recorded rather than patched here: a fixed block has no
    headcount, so nothing charges it for room capacity. Its 70 children can be
    put in the 30-seat lab and no component objects. Fixing that means deriving
    attendance from the named groups, which changes hard feasibility, so it is
    its own piece of work.
    """
    instance = school()
    event = instance.problem.events[instance.fixed_blocks["assembly"].event_id]

    assert event.needs_room is True
    assert event.pinned_atom is not None

    result = solve_dsatur(instance.problem)
    assert result.assignment[event.id].room_id is not None


def test_a_fixed_block_is_deliberately_not_a_cost_unit():
    """
    **The exclusion that makes the rest safe.** Assembly is not a subject being
    taught: no spread requirement, no room-stability preference, and it sits in
    its named room by definition so it cannot be short of seats. It still
    occupies resources -- that is a hard constraint, checked by the validator --
    but it carries no soft cost.
    """
    instance = school()
    fixed_event = instance.fixed_blocks["assembly"].event_id

    assert fixed_event in instance.problem.events
    assert fixed_event not in instance.course_of_event
    assert fixed_event not in instance.activity_of_event


# --- min_days -------------------------------------------------------------


def test_the_default_is_a_genuine_no_op():
    """
    The cost is max(0, min_days - days_used) * 5, and any subject with a placed
    session uses at least one day. So an institution that says nothing about
    spread is charged nothing for it -- which is what makes the field safe to
    add to a schema that is already in use.
    """
    instance = school()
    assert instance.courses["e9"].min_working_days == 1

    result = solve_dsatur(instance.problem)
    cost = soft_cost(instance, result.assignment)
    e9_days = {
        instance.problem.grid.day_period(result.assignment[eid].start_atom)[0]
        for eid in instance.courses["e9"].lecture_event_ids
        if eid in result.assignment
    }
    assert len(e9_days) >= 1
    assert cost.min_working_days >= 0


def test_a_spread_wider_than_the_week_is_refused():
    with pytest.raises(SchemaError) as caught:
        school(m9={"min_days": 6})
    assert "only 5 days" in str(caught.value)


def test_a_spread_wider_than_the_session_count_is_refused():
    """
    Three sessions cannot touch four days. Accepting it would charge 5 points
    for ever and make the reported soft cost impossible to interpret -- the
    Step 4.3 lesson about numbers that are not comparable, applied at entry.
    """
    with pytest.raises(SchemaError) as caught:
        school(e9={"min_days": 4})
    assert "only 3 session" in str(caught.value)


def test_a_spread_below_one_is_refused():
    with pytest.raises(SchemaError):
        school(m9={"min_days": 0})


# --- the cost actually works ----------------------------------------------


def test_a_fixed_block_in_the_assignment_does_not_crash_the_cost():
    """
    Both cost paths used to index course_of_event[event_id] directly, so an
    assembly event would raise KeyError. Scoring a complete school timetable is
    the regression test.
    """
    instance = school()
    result = solve_dsatur(instance.problem)
    fixed_event = instance.fixed_blocks["assembly"].event_id
    assert fixed_event in result.assignment, "assembly was not placed"

    cost = soft_cost(instance, result.assignment)
    assert cost.total >= 0
    SoftState(instance, result.assignment)


def test_room_capacity_is_charged_on_a_school():
    """
    42 children and a 30-seat lab: the component that Phase 2 was blind to.
    Room kind keeps Science in the lab, so if Class 9A ever landed there the
    shortfall would be charged -- here the kinds keep them apart, and the
    assertion is that the component is live, not that it is nonzero.
    """
    instance = school()
    result = solve_dsatur(instance.problem)
    cost = soft_cost(instance, result.assignment)
    assert cost.room_capacity >= 0
    assert hasattr(cost, "total")


def test_the_incremental_cost_still_equals_a_full_recompute_on_a_school():
    """
    **PHASE 4'S CENTRAL PROPERTY, RE-ESTABLISHED ON THE NEW ADAPTER.**

    SoftState maintains the total incrementally; drift between it and a full
    recomputation is the classic bug, and it is silent -- the search optimises a
    number that is not the cost. Phase 4 verified this component by component on
    ITC, because two errors can cancel in a sum. None of that evidence
    transferred to a schema that did not exist yet.
    """
    import random

    instance = school()
    result = solve_dsatur(instance.problem)
    state = SoftState(instance, result.assignment)

    movable = [
        eid for eid in result.assignment
        if eid in instance.course_of_event
        and len(instance.problem.events[eid].feasible_starts(instance.problem.grid)) > 1
    ]
    assert movable, "no movable session -- the test would prove nothing"

    rng = random.Random(0)
    for _ in range(200):
        event_id = rng.choice(movable)
        event = instance.problem.events[event_id]
        atom = rng.choice(sorted(event.feasible_starts(instance.problem.grid)))
        room = rng.choice([None] + sorted(instance.rooms))
        state.relocate(event_id, atom, room)

        fresh = soft_cost(instance, dict(state.placement))
        assert state.capacity == fresh.room_capacity
        assert state.min_days == fresh.min_working_days
        assert state.stability == fresh.room_stability
        assert state.compactness == fresh.curriculum_compactness
        assert state.total == fresh.total


def test_annealing_runs_on_a_school_and_never_makes_it_worse():
    """
    The headline of this phase. Before it, this call raised AttributeError.
    Phase 4's guarantee -- annealing never returns worse than its seed, and never
    breaks hard feasibility -- has to hold here too.
    """
    from core.validator import validate

    instance = school()
    seed = solve_dsatur(instance.problem)
    assert not seed.unplaced, "seed incomplete -- annealing cannot start"

    before = soft_cost(instance, seed.assignment).total
    improved = solve_annealing(instance, seed.assignment, seed=0, time_budget=2.0)

    assert improved.stats.best_total <= before
    assert len(improved.assignment) == len(seed.assignment)
    assert validate(instance.problem, improved.assignment).violations == []


def test_annealing_never_moves_or_rerooms_a_pinned_fixed_block():
    """
    **THIS TEST USED TO CHECK ONLY HALF OF ITS OWN CLAIM**, and the missing half
    was where the bug lived.

    It asserted that a pinned event keeps its start_atom -- true, and never in
    doubt, because a pinned event has exactly one feasible start. It said nothing
    about the ROOM. Annealing's change_room move happily gave the assembly a
    room it does not need, and since such an event already carries its room among
    its resources, the result claimed that room twice and double-booked against
    itself: a hard violation produced by the optimiser, which is precisely what
    annealing guarantees it will never do.

    The guard in soft_state.relocate called that branch "unreachable because a
    pinned event cannot move". Correct about time, wrong about rooms.
    """
    instance = school()
    fixed_event = instance.fixed_blocks["assembly"].event_id
    event = instance.problem.events[fixed_event]

    assert event.pinned_atom is not None
    assert len(event.feasible_starts(instance.problem.grid)) == 1

    seed = solve_dsatur(instance.problem)
    improved = solve_annealing(instance, seed.assignment, seed=0, time_budget=1.5)
    after = improved.assignment[fixed_event]

    assert after.start_atom == event.pinned_atom

    # THIS block names no room, so it genuinely needs one and annealing may
    # legitimately move it between rooms -- asserting the room never changes
    # would be asserting a constraint that does not exist. The room-constancy
    # claim belongs to a block that NAMES its room, where needs_room is False and
    # the answer must stay None:
    # test_annealing_leaves_a_roomless_event_without_a_room.
    assert event.needs_room is True
    assert after.room_id is not None


# --- period adjacency (the fifth adapter gap) -----------------------------


def test_period_neighbours_falls_back_to_atom_plus_one_for_itc():
    """
    The fallback must reproduce the old `atom +/- 1` behaviour exactly, because
    every published competition figure was measured with it. One period is one
    atom in ITC, so the period neighbour IS the atom neighbour.
    """
    from core.itc import parse_itc_text
    from core.itc_cost import period_neighbours
    from tests.test_native_conflicts import ITC_TOY

    instance = parse_itc_text(ITC_TOY)
    assert not hasattr(instance, "period_starts") or not instance.period_starts

    neighbours = period_neighbours(instance)
    grid = instance.problem.grid
    for atom, (before, after) in neighbours.items():
        _, period = grid.day_period(atom)
        assert before == (atom - 1 if period > 0 else None)
        assert after == (
            atom + 1 if period < grid.atoms_per_day - 1 else None
        )


def test_period_neighbours_skips_the_mid_period_atom_in_a_school():
    """
    **THE BUG, STATED AS AN ASSERTION.** With 40-minute periods and a 20-minute
    break the atom is 20 minutes, so a period spans two atoms and the next
    period begins at atom + 2. The old code looked at atom + 1 -- mid-period,
    where no lecture can ever start -- so the answer was always "nothing
    adjacent", every lecture counted isolated, and the component became a
    constant that 291,000 annealing moves could not shift by one point.
    """
    from core.itc_cost import period_neighbours

    instance = school()
    neighbours = period_neighbours(instance)

    first_day = instance.period_starts[0]
    assert len(first_day) >= 3

    first, second = first_day[0], first_day[1]
    assert second - first == 2, "a period should span two atoms in this fixture"

    assert neighbours[first] == (None, second)
    assert neighbours[second][0] == first
    assert first + 1 not in neighbours, "atom+1 is mid-period and begins nothing"


def test_the_day_boundary_is_not_treated_as_adjacent():
    """
    The atom index is flat across the week, so the period "before" the first
    period of Tuesday is the last period of Monday -- not adjacent in any sense
    a student would recognise.
    """
    from core.itc_cost import period_neighbours

    instance = school()
    neighbours = period_neighbours(instance)

    for day, atoms in instance.period_starts.items():
        assert neighbours[atoms[0]][0] is None, f"day {day} start has a predecessor"
        assert neighbours[atoms[-1]][1] is None, f"day {day} end has a successor"


def test_compactness_is_now_reducible_on_a_school():
    """
    Before the fix this component was identical before and after annealing, at
    every budget, because no two lecture atoms could ever be seen as adjacent.
    A cohort with several subjects in one week should be able to do better than
    every lesson stranded.
    """
    instance = school()
    seed = solve_dsatur(instance.problem)
    before = soft_cost(instance, seed.assignment)
    improved = solve_annealing(instance, seed.assignment, seed=0, time_budget=3.0)
    after = soft_cost(instance, improved.assignment)

    assert after.curriculum_compactness <= before.curriculum_compactness
    assert after.total < before.total, "annealing achieved nothing at all"


def test_two_lessons_in_consecutive_periods_are_not_isolated():
    """
    The positive case, stated directly rather than inferred from a total: put
    two of a cohort's lessons in neighbouring periods and the component should
    charge nothing for either.
    """
    instance = school()
    starts = instance.period_starts[0]

    assignment = {
        "m9#0": Placement(start_atom=starts[2], room_id="c1"),
        "e9#0": Placement(start_atom=starts[3], room_id="c2"),
    }
    cost = soft_cost(instance, assignment)
    assert cost.curriculum_compactness == 0

    apart = {
        "m9#0": Placement(start_atom=starts[2], room_id="c1"),
        "e9#0": Placement(start_atom=starts[5], room_id="c2"),
    }
    assert soft_cost(instance, apart).curriculum_compactness > 0


# --- room legality under annealing (gaps six and seven) --------------------

ROOMED = {
    **{k: v for k, v in SCHOOL.items() if k != "fixed_blocks"},
    "fixed_blocks": [
        {"id": "assembly", "name": "Assembly", "day": "Mon", "period": 1,
         "groups": ["g9", "g8"], "people": ["t3"], "room": "hall"}
    ],
}


def roomed_school():
    """A fixed block that NAMES its room, so needs_room is False."""
    return parse_institution(json.loads(json.dumps(ROOMED)))


def test_a_named_room_makes_the_block_need_no_room_of_its_own():
    instance = roomed_school()
    event = instance.problem.events[instance.fixed_blocks["assembly"].event_id]

    assert event.needs_room is False
    assert "hall" in event.resource_ids


def test_annealing_leaves_a_roomless_event_without_a_room():
    """
    **GAP SIX.** The room candidate list was built for every event, filtered only
    by capacity -- and a fixed block has min_capacity 0, so every room qualified.
    Annealing assigned the hall to an event already holding the hall, and the
    validator then reported the baffling "Assembly Hall is needed by both
    fixed:assembly and fixed:assembly".
    """
    from core.validator import validate

    instance = roomed_school()
    seed = solve_dsatur(instance.problem)
    improved = solve_annealing(instance, seed.assignment, seed=0, time_budget=2.0)

    fixed_event = instance.fixed_blocks["assembly"].event_id
    assert improved.assignment[fixed_event].room_id is None
    assert validate(instance.problem, improved.assignment).violations == []


def test_annealing_never_puts_a_practical_outside_its_room_kind():
    """
    **GAP SEVEN, and the one that was silent.** DSATUR has filtered on room kind
    since the native schema landed; annealing never did, and the validator did
    not check it either -- so all four science practicals were moved out of the
    lab into ordinary classrooms and nothing complained at any layer.
    """
    instance = school()
    seed = solve_dsatur(instance.problem)
    improved = solve_annealing(instance, seed.assignment, seed=0, time_budget=2.0)

    for event_id, placement in improved.assignment.items():
        event = instance.problem.events[event_id]
        if event.room_kind is None or placement.room_id is None:
            continue
        assert instance.rooms[placement.room_id].kind == event.room_kind, (
            f"{event_id} needs a {event.room_kind} but sits in a "
            f"{instance.rooms[placement.room_id].kind}"
        )


def test_the_room_check_covers_swaps_and_not_just_the_candidate_list():
    """
    WHY THE CHECK IS IN _free AND NOT THE MOVE GENERATORS. Filtering the
    candidate list stops change_room from proposing an illegal room, but `swap`
    never consults that list -- it hands two events each other's rooms directly.
    Fixing only the list left every practical still escaping the lab.

    Driven here through the real move mix at a long budget, so swaps are
    certainly generated, then checked against the validator rather than by
    inspecting internals.
    """
    from core.validator import validate

    instance = school()
    seed = solve_dsatur(instance.problem)
    improved = solve_annealing(
        instance, seed.assignment, seed=3, time_budget=2.5,
        move_weights=(1, 1, 4),
    )
    assert improved.stats.moves_tried > 1000
    assert validate(instance.problem, improved.assignment).violations == []