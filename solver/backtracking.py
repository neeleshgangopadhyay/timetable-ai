"""
Backtracking search with MRV variable ordering and forward checking.

WHY THIS PHASE EXISTS. DSATUR places every lecture on 9 of the 21 ITC-2007
instances and gets within 1-9 lectures on the other 12, with zero hard
violations anywhere. Those instances are all known to be satisfiable, so the
shortfall is not difficulty — it is that a greedy pass cannot revisit an early
choice that later turns out to have been wrong. Backtracking can.

THE THREE PIECES, AND WHAT EACH IS FOR:

  MRV (minimum remaining values) — always branch on the most constrained
  event. Fail-first: if some event has only two legal atoms left, finding that
  out now costs 2 branches, whereas finding out after assigning fifty other
  events costs exploring everything in between. MRV also gives unit propagation
  for free, since a domain of size 1 is always selected first and offers
  exactly one branch.

  Forward checking — see solver/propagation.py. Removes dead values at the
  moment of assignment rather than at the moment of use.

  A trail — undo by replaying recorded removals, never by copying domains.
  Copying 400 sets at every node is what makes a textbook implementation
  unusable at this size.

ITERATIVE, NOT RECURSIVE. The natural form of this algorithm is recursive, and
it reads better that way, but the recursion depth equals the number of events —
up to 434 on comp07 — against CPython's default limit of 1000 once interpreter
frames are counted. Raising the limit globally to make a solver fit is the kind
of thing that works until an instance is slightly larger. The explicit stack
below is a few lines more and has no depth ceiling.

ALWAYS RETURNS SOMETHING. Search is bounded by node and wall-clock budgets, and
the deepest assignment reached is kept. On timeout the caller gets that partial
result rather than nothing, so a benchmark row always exists. A solver that
hangs is worse than one that reports an honest "incomplete".
"""

import time

from core.model import Assignment, Placement, Problem
from solver.conflict_graph import ConflictGraph, build_conflict_graph
from solver.dsatur import SolveResult, SolveStats, _assign_rooms
from solver.propagation import (
    DomainStore,
    forward_check,
    initial_domains,
    overlapping_starts,
    room_matching_feasible,
)


class _Frame:
    """One decision level: an event, the values left to try, and the undo mark."""

    __slots__ = ("event_id", "values", "index", "domain_mark", "assign_mark")

    def __init__(self, event_id, values, domain_mark, assign_mark):
        self.event_id = event_id
        self.values = values
        self.index = 0
        self.domain_mark = domain_mark
        self.assign_mark = assign_mark


def solve_backtracking(
    problem: Problem,
    graph: ConflictGraph | None = None,
    *,
    propagation: bool = True,
    check_room_matching: bool = False,
    seed_from: Assignment | None = None,
    node_budget: int = 2_000_000,
    time_budget: float = 10.0,
) -> SolveResult:
    """
    Assign a start atom to every event, then assign rooms.

    propagation         forward checking on/off. Off leaves plain chronological
                        backtracking with a consistency test at assignment —
                        the control arm for the nodes-explored comparison.
    check_room_matching the Hall-type room propagator. Off by default; see
                        solver/propagation.py for the measured reason.
    seed_from           an existing assignment (normally DSATUR's) used as a
                        value-ordering hint: each event tries its greedy atom
                        first. Search then begins in the neighbourhood of the
                        greedy answer and repairs it, instead of starting blind.
    node_budget         maximum value-assignments attempted.
    time_budget         wall-clock seconds.
    """
    started = time.perf_counter()
    stats = SolveStats()
    grid = problem.grid

    if graph is None:
        graph = build_conflict_graph(problem)

    store: DomainStore = initial_domains(problem)
    num_rooms = len(problem.rooms())

    assignment: dict[str, int] = {}          # event_id -> start atom
    assign_order: list[str] = []             # for trail-based undo
    busy: dict[tuple[str, int], str] = {}
    room_load: dict[int, int] = {}

    best: dict[str, int] = {}                # deepest partial assignment seen

    # Any event whose domain is empty before search begins is unplaceable from
    # the data alone — an over-constrained input, not a search failure. It is
    # set aside so the rest can still be solved, which is what makes the
    # Phase 6 conflict explanation possible rather than just reporting failure.
    impossible = [eid for eid in problem.events if store.size(eid) == 0]
    searchable = [eid for eid in problem.events if store.size(eid) > 0]

    def occupied_of(event_id: str, start: int) -> list[int] | None:
        try:
            return problem.events[event_id].occupied_atoms(start, grid)
        except ValueError:
            return None

    def consistent(event_id: str, start: int) -> bool:
        """Resource clash and room-count test against the busy map."""
        stats.legality_checks += 1
        event = problem.events[event_id]
        occupied = occupied_of(event_id, start)
        if occupied is None:
            return False
        for atom in occupied:
            if event.needs_room and room_load.get(atom, 0) >= num_rooms:
                return False
            for resource_id in event.resource_ids:
                if (resource_id, atom) in busy:
                    return False
        return True

    def commit(event_id: str, start: int, occupied: list[int]) -> None:
        event = problem.events[event_id]
        for atom in occupied:
            for resource_id in event.resource_ids:
                busy[(resource_id, atom)] = event_id
            if event.needs_room:
                room_load[atom] = room_load.get(atom, 0) + 1
        assignment[event_id] = start
        assign_order.append(event_id)

    def unassign_to(mark: int) -> None:
        while len(assign_order) > mark:
            event_id = assign_order.pop()
            start = assignment.pop(event_id)
            event = problem.events[event_id]
            for atom in event.occupied_atoms(start, grid):
                for resource_id in event.resource_ids:
                    busy.pop((resource_id, atom), None)
                if event.needs_room:
                    room_load[atom] -= 1

    def select_unassigned() -> str | None:
        """
        MRV, breaking ties on conflict-graph degree, then id.

        Linear in the number of unassigned events. A heap would be asymptotically
        better but domains change constantly, so entries go stale on nearly every
        propagation — the same lazy-deletion overhead DSATUR pays, for a scan
        that is already cheap at a few hundred events. Measure before optimising.
        """
        best_id, best_key = None, None
        for event_id in searchable:
            if event_id in assignment:
                continue
            key = (store.size(event_id), -graph.degree(event_id), event_id)
            if best_key is None or key < best_key:
                best_id, best_key = event_id, key
        return best_id

    def order_values(event_id: str) -> list[int]:
        """
        Least-loaded atom first, seeded atom first of all when one is supplied.

        Spreading events across atoms keeps the room bound away from saturation
        and, on ITC data, incidentally helps MinimumWorkingDays by not stacking
        a course onto one day. The seed term is what turns this from a blind
        search into a repair of the greedy solution.
        """
        hint = None
        if seed_from is not None and event_id in seed_from:
            hint = seed_from[event_id].start_atom
        return sorted(
            store.domains[event_id],
            key=lambda atom: (atom != hint, room_load.get(atom, 0), atom),
        )

    def try_value(event_id: str, start: int) -> bool:
        """Assign, then propagate. False means the caller must undo."""
        occupied = occupied_of(event_id, start)
        if occupied is None or not consistent(event_id, start):
            return False
        commit(event_id, start, occupied)

        if check_room_matching and not room_matching_feasible(
            problem, assignment, occupied
        ):
            return False

        if propagation and not forward_check(
            problem, store, graph, assignment, event_id, occupied,
            room_load, num_rooms, stats,
        ):
            return False
        return True

    # ------------------------------------------------------------------
    # The search loop.
    #
    # Outer: pick the next variable and push a frame.
    # Inner: find a value for the deepest frame, popping frames whose values
    #        are exhausted. Re-entering a frame always undoes first, so a frame
    #        is tried from exactly the state that existed before it assigned
    #        anything — which is what makes the trail marks correct.
    # ------------------------------------------------------------------
    total = len(searchable)
    exhausted = False
    out_of_budget = False
    frames: list[_Frame] = []

    while True:
        if len(assignment) > len(best):
            best = dict(assignment)
        if len(assignment) == total:
            break

        if stats.nodes_expanded >= node_budget:
            out_of_budget = True
            break
        if time.perf_counter() - started > time_budget:
            out_of_budget = True
            break

        event_id = select_unassigned()
        if event_id is None:
            break

        frames.append(
            _Frame(event_id, order_values(event_id), store.mark(), len(assign_order))
        )

        advanced = False
        while frames:
            frame = frames[-1]
            unassign_to(frame.assign_mark)
            store.undo_to(frame.domain_mark)

            while frame.index < len(frame.values):
                value = frame.values[frame.index]
                frame.index += 1
                stats.nodes_expanded += 1
                if try_value(frame.event_id, value):
                    advanced = True
                    break
                unassign_to(frame.assign_mark)
                store.undo_to(frame.domain_mark)

            if advanced:
                break

            frames.pop()
            stats.backtracks += 1

            if stats.nodes_expanded >= node_budget:
                out_of_budget = True
                break
            if time.perf_counter() - started > time_budget:
                out_of_budget = True
                break

        if out_of_budget:
            break
        if not advanced and not frames:
            exhausted = True
            break

    # On a budget stop, the live assignment may be mid-backtrack and shallower
    # than the deepest point reached, so report the deepest.
    final = assignment if len(assignment) >= len(best) else best

    # NEVER RETURN A WORSE ANSWER THAN THE STARTING POINT.
    #
    # Found by measurement, not by reasoning: on an over-constrained instance
    # the search burned its whole budget and came back with 26 of 38 events
    # placed, where the greedy pass it started from had placed 36. Handing that
    # back would make running this phase a regression on exactly the instances
    # it exists to improve. Systematic search explores depth-first, so the
    # deepest point it reaches is not bounded below by the seed's depth.
    #
    # The seed is assumed hard-feasible — it is the caller's own solver output,
    # already run through the validator. This does not re-check it, because the
    # caller is better placed to do that once than this function is to do it
    # on every call.
    if seed_from is not None and len(seed_from) > len(final):
        final = {eid: pl.start_atom for eid, pl in seed_from.items()}
        stats.fell_back_to_seed = True

    placed: Assignment = {
        eid: Placement(start_atom=start) for eid, start in final.items()
    }
    unplaced = [eid for eid in problem.events if eid not in placed]

    stats.events_placed = len(placed)
    stats.events_unplaced = len(unplaced)
    stats.search_exhausted = exhausted
    stats.budget_exceeded = out_of_budget
    stats.impossible_events = len(impossible)

    unroomed = _assign_rooms(problem, placed, stats)
    stats.elapsed_seconds = time.perf_counter() - started

    return SolveResult(
        assignment=placed,
        unplaced=unplaced,
        unroomed=unroomed,
        stats=stats,
        graph=graph,
    )