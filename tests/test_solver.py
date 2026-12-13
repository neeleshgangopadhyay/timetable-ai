from core.itc import parse_itc_text
from core.itc_cost import soft_cost
from core.model import Event, Problem, Resource, TimeGrid
from core.validator import check_complete, validate
from solver.conflict_graph import build_conflict_graph
from solver.dsatur import solve_dsatur
from solver.matching import max_bipartite_matching
from tests.test_itc import TOY


# --- conflict graph ---

def test_shared_teacher_creates_edge():
    problem = Problem(
        grid=TimeGrid(days=1, atoms_per_day=4),
        resources={"t1": Resource(id="t1", name="T1")},
        events={
            "a": Event(id="a", name="A", resource_ids=["t1"]),
            "b": Event(id="b", name="B", resource_ids=["t1"]),
            "c": Event(id="c", name="C", resource_ids=[]),
        },
    )
    graph = build_conflict_graph(problem)
    assert graph.neighbours("a") == {"b"}
    assert graph.neighbours("c") == set()
    assert graph.num_edges == 1


def test_rooms_are_not_in_the_conflict_graph():
    """Two events both needing 'a room' don't conflict — that's a counting problem."""
    problem = Problem(
        grid=TimeGrid(days=1, atoms_per_day=4),
        resources={"r1": Resource(id="r1", name="R1", kind="room", capacity=30)},
        events={
            "a": Event(id="a", name="A", needs_room=True),
            "b": Event(id="b", name="B", needs_room=True),
        },
    )
    assert build_conflict_graph(problem).num_edges == 0


def test_itc_graph_connects_curriculum_members():
    inst = parse_itc_text(TOY)
    graph = build_conflict_graph(inst.problem)
    # TecCos shares Cur1 with SceCosC and ArcTec, Cur2 with Geotec
    neighbours = graph.neighbours("TecCos#0")
    assert "SceCosC#0" in neighbours
    assert "Geotec#0" in neighbours
    # and its own sibling lectures, via the shared teacher
    assert "TecCos#1" in neighbours


# --- matching ---

def test_matching_finds_perfect_assignment():
    matching, _ = max_bipartite_matching(
        ["e1", "e2"], {"e1": ["A", "B"], "e2": ["A"]}
    )
    assert matching["e2"] == "A"
    assert matching["e1"] == "B"


def test_matching_reports_unmatched_when_oversubscribed():
    matching, _ = max_bipartite_matching(
        ["e1", "e2"], {"e1": ["A"], "e2": ["A"]}
    )
    assert len(matching) == 1


def test_matching_augments_through_an_occupied_room():
    """e1 grabs A greedily, then e2 forces it to move to B."""
    matching, paths = max_bipartite_matching(
        ["e1", "e2"], {"e1": ["A", "B"], "e2": ["A"]}
    )
    assert len(matching) == 2
    assert paths == 2


# --- room preference ---

def test_big_class_gets_the_big_room():
    """Cardinality matching alone would pick arbitrarily; ordering must prefer fit."""
    problem = Problem(
        grid=TimeGrid(days=1, atoms_per_day=2),
        resources={
            "small": Resource(id="small", name="Small", kind="room", capacity=20),
            "big": Resource(id="big", name="Big", kind="room", capacity=50),
        },
        events={
            "lecture": Event(
                id="lecture", name="Big lecture",
                needs_room=True, expected_attendance=40,
            ),
        },
    )
    result = solve_dsatur(problem)
    assert result.assignment["lecture"].room_id == "big"


def test_snuggest_fitting_room_is_preferred():
    """A 15-person class should not take the 50-seat room if a 20-seat one fits."""
    problem = Problem(
        grid=TimeGrid(days=1, atoms_per_day=2),
        resources={
            "small": Resource(id="small", name="Small", kind="room", capacity=20),
            "big": Resource(id="big", name="Big", kind="room", capacity=50),
        },
        events={
            "tutorial": Event(
                id="tutorial", name="Tutorial",
                needs_room=True, expected_attendance=15,
            ),
        },
    )
    result = solve_dsatur(problem)
    assert result.assignment["tutorial"].room_id == "small"


# --- end to end ---

def test_solves_toy_instance_feasibly():
    inst = parse_itc_text(TOY)
    result = solve_dsatur(inst.problem)

    assert result.unplaced == [], f"unplaced: {result.unplaced}"
    assert result.unroomed == [], f"unroomed: {result.unroomed}"
    assert check_complete(inst.problem, result.assignment) == []

    validation = validate(inst.problem, result.assignment)
    assert validation.is_feasible, [v.detail for v in validation.violations]


def test_solution_respects_unavailability():
    inst = parse_itc_text(TOY)
    grid = inst.problem.grid
    blocked = {grid.atom_index(2, 0), grid.atom_index(2, 1)}
    result = solve_dsatur(inst.problem)
    for eid, placement in result.assignment.items():
        if eid.startswith("TecCos"):
            assert placement.start_atom not in blocked


def test_solver_is_deterministic():
    """Benchmarking is meaningless if the same input gives different answers."""
    inst = parse_itc_text(TOY)
    a = solve_dsatur(inst.problem).assignment
    b = solve_dsatur(parse_itc_text(TOY).problem).assignment
    assert {k: (v.start_atom, v.room_id) for k, v in a.items()} == {
        k: (v.start_atom, v.room_id) for k, v in b.items()
    }


def test_stats_are_populated():
    inst = parse_itc_text(TOY)
    stats = solve_dsatur(inst.problem).stats
    assert stats.events_placed == 16
    assert stats.legality_checks > 0
    assert stats.matching_calls > 0
    assert stats.elapsed_seconds >= 0


def test_soft_cost_is_computable_on_the_solution():
    """Phase 4 will try to reduce this; for now just confirm it's a real number."""
    inst = parse_itc_text(TOY)
    result = solve_dsatur(inst.problem)
    cost = soft_cost(inst, result.assignment)
    assert cost.total >= 0
    print(f"\nDSATUR soft cost on ToyExample: {cost}")