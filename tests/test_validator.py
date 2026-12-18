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


# --- room kind and the self-clash (added after annealing broke both) --------


def test_a_room_of_the_wrong_kind_is_a_hard_violation():
    """
    The schema calls room kind a hard requirement -- it refuses an activity whose
    kind no room provides -- but until annealing was caught moving every science
    practical out of the lab, only DSATUR enforced it. That made the rule a
    property of one code path rather than of the model, so any other mover could
    break it silently. Checked here instead, where every path is checked.
    """
    grid = TimeGrid(days=1, atoms_per_day=2)
    lab = Resource(id="lab", name="Lab", kind="room", capacity=30, room_kind="lab")
    classroom = Resource(
        id="c1", name="Room 1", kind="room", capacity=40, room_kind="classroom"
    )
    practical = Event(
        id="p", name="Practical", duration_atoms=1, resource_ids=["g"],
        needs_room=True, room_kind="lab",
    )
    group = Resource(id="g", name="Class", kind="person")
    problem = Problem(
        grid=grid,
        resources={"lab": lab, "c1": classroom, "g": group},
        events={"p": practical},
    )

    ok = validate(problem, {"p": Placement(start_atom=0, room_id="lab")})
    assert ok.violations == []

    wrong = validate(problem, {"p": Placement(start_atom=0, room_id="c1")})
    assert len(wrong.violations) == 1
    assert wrong.violations[0].kind == "room"
    assert "needs a lab" in wrong.violations[0].detail


def test_an_event_needing_no_room_must_not_be_assigned_one():
    """
    An event with needs_room=False already carries its room among its resources
    -- assembly in the hall. Assigning it one as well makes it claim that room
    twice and double-book against ITSELF, which surfaced downstream as the
    baffling "Assembly Hall is needed by both fixed:assembly and
    fixed:assembly". Reported here as what it actually is.
    """
    grid = TimeGrid(days=1, atoms_per_day=2)
    hall = Resource(id="hall", name="Hall", kind="room", capacity=300, room_kind="hall")
    group = Resource(id="g", name="Class", kind="person")
    assembly = Event(
        id="a", name="Assembly", duration_atoms=1,
        resource_ids=["g", "hall"], needs_room=False,
    )
    problem = Problem(
        grid=grid, resources={"hall": hall, "g": group}, events={"a": assembly}
    )

    ok = validate(problem, {"a": Placement(start_atom=0, room_id=None)})
    assert ok.violations == []

    doubled = validate(problem, {"a": Placement(start_atom=0, room_id="hall")})
    kinds = [v.kind for v in doubled.violations]
    assert "room" in kinds
    assert any("needs no room of its own" in v.detail for v in doubled.violations)


def test_room_kind_is_a_no_op_when_the_event_states_none():
    """ITC sets room_kind to None on every event, and None means no requirement."""
    grid = TimeGrid(days=1, atoms_per_day=2)
    room = Resource(id="r", name="R", kind="room", capacity=40, room_kind="classroom")
    group = Resource(id="g", name="Class", kind="person")
    lecture = Event(
        id="l", name="Lecture", duration_atoms=1, resource_ids=["g"], needs_room=True
    )
    problem = Problem(
        grid=grid, resources={"r": room, "g": group}, events={"l": lecture}
    )

    assert validate(problem, {"l": Placement(start_atom=0, room_id="r")}).violations == []