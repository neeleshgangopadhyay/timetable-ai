"""
Tests for constraint propagation and backtracking search (Phase 3).

Two of these are the point of the whole phase and are worth reading first:
test_greedy_trap_is_solved_by_backtracking shows an instance DSATUR cannot
solve and MRV solves without a single backtrack, and
test_forward_checking_decides_whether_a_real_instance_solves is the A/B
measurement that justifies propagation existing at all.
"""

from core.itc import parse_itc_text
from core.model import Event, TimeGrid
from core.validator import check_complete, validate
from solver.backtracking import solve_backtracking
from solver.dsatur import solve_dsatur
from solver.propagation import DomainStore, initial_domains, overlapping_starts

# Alpha is free all day, Beta cannot take the last period, Gamma can only take
# the first. The single solution is Gamma=0, Beta=1, Alpha=2. DSATUR orders by
# saturation degree, which ignores how many values a variable has left, so it
# strands one of them. MRV orders by exactly that, so it takes Gamma first and
# the rest follows with no search.
#
# Phase 7a added unit propagation to DSATUR (singleton domains are coloured
# before any heuristic choice), which moved the casualty from Gamma to Beta:
# Gamma=0 is now forced correctly, Alpha still grabs period 1 ahead of Beta,
# and Beta is stranded instead. The trap is unchanged — saturation ordering
# still diverges from MRV for every domain larger than one — so this is a
# sharper illustration of the Phase 3 point, not a weaker one. Unit propagation
# is a floor, not a substitute for MRV.
GREEDY_TRAP = """Name: GreedyTrap
Courses: 3
Rooms: 1
Days: 1
Periods_per_day: 3
Curricula: 1
Constraints: 3

COURSES:
Alpha T1 1 1 10
Beta T2 1 1 10
Gamma T3 1 1 10

ROOMS:
R1 100

CURRICULA:
Cur1 3 Alpha Beta Gamma

UNAVAILABILITY_CONSTRAINTS:
Beta 0 2
Gamma 0 1
Gamma 0 2

END.
"""

# Seven mutually-conflicting courses on seven periods, with each course barred
# from one more period than the last. The only solution is the reverse
# permutation. Forward checking collapses it to one forced move per course;
# without it, every course re-discovers the clashes by trial.
LADDER = """Name: Ladder
Courses: 7
Rooms: 2
Days: 1
Periods_per_day: 7
Curricula: 1
Constraints: 21

COURSES:
C1 T1 1 1 10
C2 T2 1 1 10
C3 T3 1 1 10
C4 T4 1 1 10
C5 T5 1 1 10
C6 T6 1 1 10
C7 T7 1 1 10

ROOMS:
R1 100
R2 100

CURRICULA:
Cur1 7 C1 C2 C3 C4 C5 C6 C7

UNAVAILABILITY_CONSTRAINTS:
C2 0 6
C3 0 5
C3 0 6
C4 0 4
C4 0 5
C4 0 6
C5 0 3
C5 0 4
C5 0 5
C5 0 6
C6 0 2
C6 0 3
C6 0 4
C6 0 5
C6 0 6
C7 0 1
C7 0 2
C7 0 3
C7 0 4
C7 0 5
C7 0 6

END.
"""


# --- DomainStore -----------------------------------------------------------


def test_undo_restores_exactly_what_was_removed():
    store = DomainStore(domains={"a": {1, 2, 3}, "b": {4, 5}})
    mark = store.mark()
    store.remove("a", 2)
    store.remove("b", 4)
    assert store.domains == {"a": {1, 3}, "b": {5}}
    store.undo_to(mark)
    assert store.domains == {"a": {1, 2, 3}, "b": {4, 5}}


def test_nested_marks_unwind_independently():
    store = DomainStore(domains={"a": {1, 2, 3, 4}})
    outer = store.mark()
    store.remove("a", 1)
    inner = store.mark()
    store.remove("a", 2)
    store.remove("a", 3)
    store.undo_to(inner)
    assert store.domains["a"] == {2, 3, 4}
    store.undo_to(outer)
    assert store.domains["a"] == {1, 2, 3, 4}


def test_remove_reports_wipeout():
    store = DomainStore(domains={"a": {1}})
    assert store.remove("a", 1) is False
    assert store.domains["a"] == set()


def test_removing_an_absent_value_is_not_trailed():
    """
    Otherwise undo would insert a value a shallower frame had legitimately
    removed, silently widening a domain and letting the search return an
    assignment that violates a constraint it had already ruled out.
    """
    store = DomainStore(domains={"a": {1, 2}})
    store.remove("a", 1)
    mark = store.mark()
    store.remove("a", 1)          # already gone
    assert store.mark() == mark   # nothing recorded
    store.undo_to(mark)
    assert store.domains["a"] == {2}


# --- overlap arithmetic ----------------------------------------------------


def test_single_atom_events_overlap_only_on_the_same_atom():
    grid = TimeGrid(days=1, atoms_per_day=8)
    one = Event(id="x", name="x", duration_atoms=1)
    assert overlapping_starts([3], one, grid) == {3}


def test_longer_events_also_collide_when_they_start_earlier():
    """A 3-atom event starting at 1, 2 or 3 all cover atom 3."""
    grid = TimeGrid(days=1, atoms_per_day=8)
    three = Event(id="x", name="x", duration_atoms=3)
    assert overlapping_starts([3], three, grid) == {1, 2, 3}


def test_initial_domains_apply_pins_and_day_tails():
    grid = TimeGrid(days=2, atoms_per_day=4)
    from core.model import Problem

    problem = Problem(
        grid=grid,
        events={
            "pinned": Event(id="pinned", name="nap", pinned_atom=5),
            "long": Event(id="long", name="lab", duration_atoms=3),
        },
    )
    store = initial_domains(problem)
    assert store.domains["pinned"] == {5}
    # A 3-atom event cannot start in the last two atoms of either day.
    assert store.domains["long"] == {0, 1, 4, 5}


# --- the phase's reason for existing ---------------------------------------


def test_greedy_trap_defeats_dsatur():
    """
    Asserts the PROPERTY — one event stranded — rather than which one.

    The original version asserted `== ["Gamma#0"]`, which pinned an ordering
    artifact instead of the finding. When Phase 7a gave DSATUR unit
    propagation the casualty moved to Beta and this test failed, despite the
    behaviour under test being completely unchanged: greedy still cannot place
    all three, and backtracking still can. A test that breaks when the thing it
    describes has not changed is testing the wrong thing.
    """
    problem = parse_itc_text(GREEDY_TRAP).problem
    result = solve_dsatur(problem)
    assert len(result.unplaced) == 1, result.unplaced
    assert len(result.assignment) == 2
    # whichever one it is, it is not the forced singleton — that must be placed
    assert "Gamma#0" not in result.unplaced


def test_greedy_trap_is_solved_by_backtracking():
    problem = parse_itc_text(GREEDY_TRAP).problem
    result = solve_backtracking(problem)
    assert result.is_complete
    assert not validate(problem, result.assignment).violations
    assert not check_complete(problem, result.assignment)
    starts = {eid: p.start_atom for eid, p in result.assignment.items()}
    assert starts == {"Gamma#0": 0, "Beta#0": 1, "Alpha#0": 2}
    # MRV alone determines the order here, so no value is ever retracted.
    assert result.stats.backtracks == 0


def test_ladder_needs_no_search_at_all_with_propagation():
    """
    Every move on the ladder is forced once propagation runs: one node per
    event, nothing retracted. Without propagation the search still solves it,
    because least-loaded-atom value ordering happens to try the right period
    first here — which is why the harder measurement below uses a real instance.
    """
    problem = parse_itc_text(LADDER).problem
    result = solve_backtracking(problem, propagation=True)

    assert result.is_complete
    assert result.stats.nodes_expanded == len(problem.events)
    assert result.stats.backtracks == 0
    assert result.stats.values_pruned > 0
    assert result.stats.propagation_calls == len(problem.events)


def test_forward_checking_decides_whether_a_real_instance_solves():
    """
    THE A/B MEASUREMENT, in its strongest form: identical search, identical
    node budget, propagation the only difference — and it is the difference
    between solving the instance and not solving it.

    The instance comes from the project's own generator at a fixed seed, so
    this is a real search over ~60 lectures rather than a contrived ladder,
    and it needs no data files.
    """
    from bench.generate import generate_ctt

    text = generate_ctt(
        name="ab_test",
        num_courses=20,
        num_rooms=5,
        days=5,
        periods_per_day=6,
        num_curricula=10,
        seed=0,
    )
    problem = parse_itc_text(text).problem
    budget = 20_000

    on = solve_backtracking(problem, propagation=True, node_budget=budget)
    off = solve_backtracking(problem, propagation=False, node_budget=budget)

    assert on.is_complete, "propagation should place every lecture"
    assert on.stats.nodes_expanded < len(problem.events) * 2
    assert on.stats.values_pruned > 0

    assert not off.is_complete, "without propagation the same budget is not enough"
    assert off.stats.budget_exceeded
    assert off.stats.values_pruned == 0


# --- robustness ------------------------------------------------------------


def test_result_never_contains_hard_violations():
    problem = parse_itc_text(GREEDY_TRAP).problem
    for propagation in (True, False):
        result = solve_backtracking(problem, propagation=propagation)
        assert not validate(problem, result.assignment).violations


def test_search_never_returns_worse_than_its_seed():
    """
    The guarantee that makes this phase safe to run unconditionally: a search
    cut off by its budget must not hand back less than the greedy assignment it
    started from.
    """
    problem = parse_itc_text(GREEDY_TRAP).problem
    greedy = solve_dsatur(problem)
    result = solve_backtracking(
        problem, seed_from=greedy.assignment, node_budget=1, time_budget=0.0
    )
    assert len(result.assignment) >= len(greedy.assignment)


def test_budget_is_respected():
    problem = parse_itc_text(LADDER).problem
    result = solve_backtracking(problem, node_budget=2)
    assert result.stats.budget_exceeded
    assert result.stats.nodes_expanded <= 3


UNSATISFIABLE = """Name: Unsatisfiable
Courses: 2
Rooms: 1
Days: 1
Periods_per_day: 1
Curricula: 1
Constraints: 0

COURSES:
Solo T1 1 1 10
Duo T2 1 1 10

ROOMS:
R1 100

CURRICULA:
Cur1 2 Solo Duo

UNAVAILABILITY_CONSTRAINTS:

END.
"""


def test_unsatisfiable_instance_is_reported_not_hidden():
    """
    Two courses in one curriculum, one period to share. No solution exists.
    The search must exhaust and say so, rather than returning an assignment
    that quietly breaks a hard constraint.
    """
    problem = parse_itc_text(UNSATISFIABLE).problem
    result = solve_backtracking(problem)

    assert not result.is_complete
    assert result.stats.search_exhausted, "a 2-variable space should be proved, not timed out"
    assert not result.stats.budget_exceeded
    assert not validate(problem, result.assignment).violations


def test_event_with_an_empty_domain_does_not_block_the_rest():
    """
    An event barred from every period is an over-constrained input, not a
    search failure. The rest must still be placed — that partial answer is
    what Phase 6 needs in order to explain which constraint caused it.
    """
    blocked = GREEDY_TRAP.replace(
        "Constraints: 3",
        "Constraints: 6",
    ).replace(
        "Gamma 0 2\n",
        "Gamma 0 2\nAlpha 0 0\nAlpha 0 1\nAlpha 0 2\n",
    )
    problem = parse_itc_text(blocked).problem
    result = solve_backtracking(problem)
    assert "Alpha#0" in result.unplaced
    assert result.stats.impossible_events == 1
    assert "Gamma#0" in result.assignment
    assert not validate(problem, result.assignment).violations