from core.model import Event, Placement, Problem, Resource, TimeGrid
from core.validator import check_complete, validate


def make_problem() -> Problem:
    grid = TimeGrid(days=5, atoms_per_day=24)
    resources = {
        "sharma": Resource(id="sharma", name="Dr Sharma"),
        "cs3a": Resource(id="cs3a", name="CS Year 3 Section A"),
        "lab1": Resource(id="lab1", name="Lab-1", kind="room", capacity=30),
        "lab2": Resource(id="lab2", name="Lab-2", kind="room", capacity=20),
    }
    events = {
        "dbms": Event(
            id="dbms", name="DBMS", duration_atoms=2,
            resource_ids=["sharma", "cs3a"], min_capacity=25,
        ),
        "os": Event(
            id="os", name="Operating Systems", duration_atoms=2,
            resource_ids=["sharma", "cs3a"], min_capacity=25,
        ),
    }
    return Problem(grid=grid, resources=resources, events=events)


def test_clean_assignment_is_feasible():
    problem = make_problem()
    assignment = {
        "dbms": Placement(0, "lab1"),
        "os": Placement(2, "lab1"),
    }
    result = validate(problem, assignment)
    assert result.is_feasible, result.violations


def test_detects_teacher_double_booking():
    problem = make_problem()
    assignment = {
        "dbms": Placement(0, "lab1"),
        "os": Placement(1, "lab2"),       # overlaps atom 1, same teacher
    }
    result = validate(problem, assignment)
    kinds = {v.kind for v in result.violations}
    assert "double_booking" in kinds


def test_detects_room_too_small():
    problem = make_problem()
    assignment = {
        "dbms": Placement(0, "lab2"),     # capacity 20 < required 25
        "os": Placement(2, "lab1"),
    }
    result = validate(problem, assignment)
    assert any(v.kind == "room" for v in result.violations)


def test_detects_missing_room():
    problem = make_problem()
    assignment = {"dbms": Placement(0), "os": Placement(2, "lab1")}
    result = validate(problem, assignment)
    assert any(v.kind == "room" for v in result.violations)


def test_detects_pin_violation():
    problem = make_problem()
    problem.events["nap"] = Event(
        id="nap", name="Rest", duration_atoms=2,
        resource_ids=["cs3a"], pinned_atom=20, needs_room=False,
    )
    assignment = {
        "dbms": Placement(0, "lab1"),
        "os": Placement(2, "lab1"),
        "nap": Placement(18),             # wrong place
    }
    result = validate(problem, assignment)
    assert any(v.kind == "pinned" for v in result.violations)


def test_detects_day_spill():
    problem = make_problem()
    assignment = {
        "dbms": Placement(23, "lab1"),    # needs atoms 23 and 24 -> off the day
        "os": Placement(0, "lab1"),
    }
    result = validate(problem, assignment)
    assert any(v.kind == "day_spill" for v in result.violations)


def test_partial_assignment_is_not_a_violation():
    """Solvers evaluate partial assignments constantly; validate() must allow them."""
    problem = make_problem()
    result = validate(problem, {"dbms": Placement(0, "lab1")})
    assert result.is_feasible


def test_check_complete_flags_missing_events():
    problem = make_problem()
    violations = check_complete(problem, {"dbms": Placement(0, "lab1")})
    assert len(violations) == 1
    assert violations[0].kind == "incomplete"
    assert "os" in violations[0].detail


def test_check_complete_passes_when_all_placed():
    problem = make_problem()
    assignment = {"dbms": Placement(0, "lab1"), "os": Placement(2, "lab1")}
    assert check_complete(problem, assignment) == []