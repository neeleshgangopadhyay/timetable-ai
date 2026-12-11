"""
Tests use a hand-written instance in the documented ITC-2007 format, so the
parser can be tested with no downloads. Real competition instances go in
data/itc2007/ later for the benchmark harness.
"""

from core.itc import parse_itc_text
from core.itc_cost import soft_cost
from core.model import Placement
from core.validator import validate

TOY = """Name: ToyExample
Courses: 4
Rooms: 2
Days: 5
Periods_per_day: 4
Curricula: 2
Constraints: 4

COURSES:
SceCosC Ocra 3 3 30
ArcTec Indaco 3 2 42
TecCos Rosa 5 4 40
Geotec Scarlatti 5 4 18

ROOMS:
A 32
B 50

CURRICULA:
Cur1 3 SceCosC ArcTec TecCos
Cur2 2 TecCos Geotec

UNAVAILABILITY_CONSTRAINTS:
TecCos 2 0
TecCos 2 1
ArcTec 4 0
ArcTec 4 1

END.
"""


def test_parses_header_and_grid():
    inst = parse_itc_text(TOY)
    assert inst.name == "ToyExample"
    assert inst.problem.grid.days == 5
    assert inst.problem.grid.atoms_per_day == 4
    assert inst.problem.grid.total_atoms == 20


def test_one_event_per_lecture():
    inst = parse_itc_text(TOY)
    # 3 + 3 + 5 + 5 = 16 lectures
    assert len(inst.problem.events) == 16
    assert len(inst.courses["TecCos"].lecture_event_ids) == 5


def test_rooms_and_capacities():
    inst = parse_itc_text(TOY)
    rooms = {r.id: r.capacity for r in inst.problem.rooms()}
    assert rooms == {"A": 32, "B": 50}


def test_curricula_become_resources():
    """So that curriculum clashes are ordinary double-bookings."""
    inst = parse_itc_text(TOY)
    assert "Cur1" in inst.problem.resources
    event = inst.problem.events["TecCos#0"]
    # TecCos is in both curricula, taught by Rosa
    assert set(event.resource_ids) == {"Rosa", "Cur1", "Cur2"}


def test_unavailability_removes_atoms():
    inst = parse_itc_text(TOY)
    grid = inst.problem.grid
    blocked = {grid.atom_index(2, 0), grid.atom_index(2, 1)}
    allowed = inst.problem.events["TecCos#0"].allowed_atoms
    assert blocked.isdisjoint(allowed)
    assert len(allowed) == grid.total_atoms - 2


def test_room_capacity_is_soft_not_hard():
    """ArcTec has 42 students; room A holds 32. That's a soft penalty, not a violation."""
    inst = parse_itc_text(TOY)
    assignment = {"ArcTec#0": Placement(0, "A")}
    result = validate(inst.problem, assignment)
    assert not any(v.kind == "room" for v in result.violations)
    assert soft_cost(inst, assignment).room_capacity == 42 - 32


def test_min_working_days_penalty():
    """SceCosC needs 3 working days; putting all 3 lectures on day 0 costs 2 x 5."""
    inst = parse_itc_text(TOY)
    assignment = {
        "SceCosC#0": Placement(0, "B"),
        "SceCosC#1": Placement(1, "B"),
        "SceCosC#2": Placement(2, "B"),
    }
    assert soft_cost(inst, assignment).min_working_days == 2 * 5


def test_room_stability_penalty():
    """Three lectures across two rooms = 1 extra room = 1 point."""
    inst = parse_itc_text(TOY)
    assignment = {
        "SceCosC#0": Placement(0, "A"),
        "SceCosC#1": Placement(4, "A"),
        "SceCosC#2": Placement(8, "B"),
    }
    assert soft_cost(inst, assignment).room_stability == 1


def test_isolated_lecture_costs_two():
    """A single lecture alone on its day is isolated for both its curricula."""
    inst = parse_itc_text(TOY)
    assignment = {"SceCosC#0": Placement(0, "B")}   # day 0, period 0, Cur1 only
    assert soft_cost(inst, assignment).curriculum_compactness == 2


def test_adjacent_lectures_are_not_isolated():
    inst = parse_itc_text(TOY)
    assignment = {
        "SceCosC#0": Placement(0, "B"),   # day 0 period 0, Cur1
        "ArcTec#0": Placement(1, "A"),    # day 0 period 1, Cur1 — adjacent
    }
    assert soft_cost(inst, assignment).curriculum_compactness == 0