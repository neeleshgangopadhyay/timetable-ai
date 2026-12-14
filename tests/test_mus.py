"""
Tests for relaxable constraints and minimal-conflict extraction (Phase 6).

The phase's done-criteria is test_planted_conflict_is_found_exactly: a conflict
put into an instance deliberately must come back out with nothing extra
attached. A conflict report padded with innocent constraints is worse than no
report, because it sends someone to renegotiate with the wrong person.

test_minimality_is_verified_independently matters nearly as much. Both
algorithms agreeing proves nothing if they are wrong in the same way, so the
two MUS properties are checked directly against the oracle rather than by
comparing the algorithms to each other.
"""

from bench.generate import generate_ctt
from core.constraints import extract_unavailability, problem_with
from core.itc import parse_itc_text
from solver.mus import (
    FeasibilityOracle,
    Verdict,
    deletion_mus,
    quickxplain,
    verify_minimal,
)
from tests.test_itc import TOY

# Course A needs three distinct periods. Barring periods 2 and 3 leaves two, so
# those two bans together are the conflict. The ban on B is a decoy: B shares
# no teacher and no curriculum with A, so it cannot possibly be implicated.
PLANTED = """Name: PlantedConflict
Courses: 2
Rooms: 2
Days: 1
Periods_per_day: 4
Curricula: 1
Constraints: 3

COURSES:
A T1 3 1 10
B T2 1 1 10

ROOMS:
R1 100
R2 100

CURRICULA:
Cur1 1 A

UNAVAILABILITY_CONSTRAINTS:
A 0 2
A 0 3
B 0 0

END.
"""

# Three lectures of one course, two room-periods in the whole week. No request
# can be relaxed to fix this — the institution is simply too small.
STRUCTURAL = """Name: Structural
Courses: 1
Rooms: 1
Days: 1
Periods_per_day: 2
Curricula: 1
Constraints: 0

COURSES:
A T1 3 1 10

ROOMS:
R1 100

CURRICULA:
Cur1 1 A

UNAVAILABILITY_CONSTRAINTS:

END.
"""


def _bar_entirely(text: str, course_id: str, days: int, periods: int) -> str:
    """Append unavailability lines covering every slot for one course."""
    extra = [f"{course_id} {d} {p}" for d in range(days) for p in range(periods)]
    out, added = [], False
    for line in text.splitlines():
        if line.startswith("Constraints:"):
            out.append(f"Constraints: {int(line.split()[1]) + len(extra)}")
            continue
        if line == "END." and not added:
            out.extend(extra)
            out.append("")
            added = True
        out.append(line)
    return "\n".join(out)


def _week_long_conflict(days: int = 5, periods: int = 6):
    """
    A realistic small conflict inside a large constraint set: one teacher
    declares themselves unavailable every day of the week, while their course
    is still on the timetable. Five day-long requests, any one of which could
    be dropped.
    """
    base = generate_ctt(
        name="big", num_courses=30, num_rooms=8, days=days,
        periods_per_day=periods, num_curricula=15,
        unavailability_rate=0.25, seed=11,
    )
    target = sorted(parse_itc_text(base).courses)[0]
    return parse_itc_text(_bar_entirely(base, target, days, periods)), target


# --- constraint extraction -------------------------------------------------


def test_period_granularity_recovers_every_original_line():
    """The toy instance declares 4 unavailability lines; 4 must come back."""
    instance = parse_itc_text(TOY)
    constraints = extract_unavailability(instance, granularity="period")
    assert len(constraints) == 4
    assert all(len(c.forbidden_atoms) == 1 for c in constraints)


def test_day_granularity_groups_a_course_s_bans_by_day():
    """Four single-slot bans across two courses on one day each become two."""
    instance = parse_itc_text(TOY)
    constraints = extract_unavailability(instance, granularity="day")
    assert len(constraints) == 2
    assert all(len(c.forbidden_atoms) == 2 for c in constraints)
    assert {c.course_id for c in constraints} == {"ArcTec", "TecCos"}


def test_rebuilding_with_all_constraints_reproduces_the_parsed_problem():
    """
    The round-trip that everything else depends on: if reconstruction did not
    reproduce the original domains, every feasibility answer would be about a
    different problem than the one the user posed.
    """
    instance = parse_itc_text(TOY)
    constraints = extract_unavailability(instance, granularity="period")
    rebuilt = problem_with(instance, constraints, {c.id for c in constraints})

    grid = instance.problem.grid
    for event_id, original in instance.problem.events.items():
        assert rebuilt.events[event_id].feasible_starts(grid) == original.feasible_starts(grid)


def test_rebuilding_with_none_active_widens_every_domain():
    instance = parse_itc_text(TOY)
    constraints = extract_unavailability(instance, granularity="period")
    relaxed = problem_with(instance, constraints, set())

    grid = instance.problem.grid
    assert len(relaxed.events["TecCos#0"].feasible_starts(grid)) > len(
        instance.problem.events["TecCos#0"].feasible_starts(grid)
    )


def test_unknown_granularity_is_rejected():
    instance = parse_itc_text(TOY)
    try:
        extract_unavailability(instance, granularity="fortnight")
    except ValueError as exc:
        assert "granularity" in str(exc)
    else:
        raise AssertionError("expected ValueError")


# --- the phase's done-criteria ---------------------------------------------


def test_planted_conflict_is_found_exactly():
    """Both algorithms must return the two planted bans and not the decoy."""
    instance = parse_itc_text(PLANTED)
    constraints = extract_unavailability(instance, granularity="period")
    expected = {"unavail:A:0:2", "unavail:A:0:3"}

    for algorithm in (deletion_mus, quickxplain):
        oracle = FeasibilityOracle(instance, constraints)
        result = algorithm(oracle, constraints)
        assert result.status == "conflict"
        assert set(result.ids) == expected, f"{result.algorithm}: {result.ids}"
        assert not result.approximate


def test_minimality_is_verified_independently():
    """
    Checked against the oracle, not against the other algorithm. Two algorithms
    agreeing is not evidence when they could be wrong the same way.
    """
    instance = parse_itc_text(PLANTED)
    constraints = extract_unavailability(instance, granularity="period")

    for algorithm in (deletion_mus, quickxplain):
        oracle = FeasibilityOracle(instance, constraints)
        result = algorithm(oracle, constraints)
        infeasible, minimal = verify_minimal(oracle, result.core)
        assert infeasible, f"{result.algorithm}: core is not actually infeasible"
        assert minimal, f"{result.algorithm}: core is not minimal"


def test_quickxplain_needs_far_fewer_feasibility_checks():
    """
    The measurement that justifies implementing the harder algorithm. Deletion
    filtering costs one check per constraint; QuickXplain discards whole halves
    at once, which pays off exactly when the conflict is small relative to the
    set — the normal case.
    """
    instance, _ = _week_long_conflict()
    constraints = extract_unavailability(instance, granularity="day")
    assert len(constraints) > 100

    deletion = deletion_mus(FeasibilityOracle(instance, constraints), constraints)
    quick = quickxplain(FeasibilityOracle(instance, constraints), constraints)

    assert deletion.status == quick.status == "conflict"
    assert len(deletion.core) == len(quick.core)
    assert set(deletion.ids) == set(quick.ids)
    assert quick.oracle_calls * 3 < deletion.oracle_calls


def test_a_week_long_conflict_names_only_the_course_responsible():
    """The explanation must be actionable: one course, five day-long requests."""
    instance, target = _week_long_conflict()
    constraints = extract_unavailability(instance, granularity="day")
    result = quickxplain(FeasibilityOracle(instance, constraints), constraints)

    assert len(result.core) == 5
    assert {c.course_id for c in result.core} == {target}
    assert "cannot all be met at once" in result.explain()


# --- the three answers that are not a conflict -----------------------------


def test_a_satisfiable_instance_reports_no_conflict():
    instance = parse_itc_text(TOY)
    constraints = extract_unavailability(instance)
    result = quickxplain(FeasibilityOracle(instance, constraints), constraints)

    assert result.status == "satisfiable"
    assert result.core == []
    assert "No conflict" in result.explain()


def test_structural_infeasibility_is_named_as_such():
    """
    Relaxing requests cannot create room-periods that do not exist. Reporting a
    constraint as the culprit here would send someone to renegotiate something
    that was never the problem.
    """
    instance = parse_itc_text(STRUCTURAL)
    constraints = extract_unavailability(instance)
    result = quickxplain(FeasibilityOracle(instance, constraints), constraints)

    assert result.status == "structural"
    assert result.core == []
    assert "over-subscribed" in result.explain()


def test_an_undecidable_instance_is_not_reported_as_satisfiable():
    """
    The failure mode that would do real damage. Deciding infeasibility is
    exponential, so a bounded oracle sometimes cannot answer — and treating
    "I ran out of time" as "there is no conflict" is a confident wrong answer.
    """
    text = generate_ctt(
        name="hard", num_courses=20, num_rooms=6, days=5, periods_per_day=6,
        num_curricula=10, unavailability_rate=0.40, seed=5,
    )
    instance = parse_itc_text(text)
    constraints = extract_unavailability(instance, granularity="day")

    oracle = FeasibilityOracle(instance, constraints, node_budget=500, time_budget=0.2)
    assert oracle.check(frozenset(c.id for c in constraints)) is Verdict.UNKNOWN

    result = quickxplain(oracle, constraints)
    assert result.status == "undecided"
    assert result.approximate
    assert "not a verdict either way" in result.explain()


# --- the oracle ------------------------------------------------------------


def test_the_oracle_caches_repeated_questions():
    """
    Both algorithms revisit overlapping subsets constantly, and every miss is a
    full timetabling solve. Without the cache the comparison between them would
    be measuring repeated work rather than algorithmic difference.
    """
    instance = parse_itc_text(PLANTED)
    constraints = extract_unavailability(instance, granularity="period")
    oracle = FeasibilityOracle(instance, constraints)

    ids = frozenset(c.id for c in constraints)
    first = oracle.check(ids)
    calls_after_first = oracle.stats.calls
    second = oracle.check(ids)

    assert first is second
    assert oracle.stats.calls == calls_after_first
    assert oracle.stats.cache_hits == 1


def test_an_empty_domain_is_recognised_without_searching():
    """A lecture with no legal period needs no search to rule out."""
    instance, _ = _week_long_conflict()
    constraints = extract_unavailability(instance, granularity="day")
    oracle = FeasibilityOracle(instance, constraints)

    assert oracle.check(frozenset(c.id for c in constraints)) is Verdict.INFEASIBLE
    assert oracle.stats.seconds < 0.5