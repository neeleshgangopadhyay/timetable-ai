"""
DSATUR colouring to assign timeslots, then bipartite matching to assign rooms.

DSATUR ("degree of saturation") is a greedy colouring heuristic that repeatedly
colours the vertex with the most distinctly-coloured neighbours — i.e. the most
constrained one — breaking ties on degree. Being greedy it gives no optimality
guarantee, but it is fast and lands a feasible colouring on most real instances,
which is exactly what we want as a starting point for Phases 3 and 4.

TWO IMPLEMENTATION NOTES WORTH DEFENDING:

1. Legality is checked against a (resource, atom) busy map, not by iterating
   the chosen event's neighbours. A high-degree event can have hundreds of
   neighbours, but it only ever occupies (resources x duration) cells — so the
   busy map is both faster and the same mechanism the validator uses, which
   means the two cannot disagree about what "clash" means.

2. The conflict graph is still needed, but only for the *heuristic*: saturation
   is defined over neighbours. So graph for ordering, busy map for legality.

Multi-atom events are handled directly: an event occupies a contiguous run of
atoms, and legality is an interval-overlap test rather than colour equality.
For ITC-2007 (every lecture exactly one period) this reduces to textbook
graph colouring.
"""

import heapq
import time
from dataclasses import dataclass, field

from core.model import Assignment, Event, Placement, Problem, Resource
from solver.conflict_graph import ConflictGraph, build_conflict_graph
from solver.matching import max_bipartite_matching


@dataclass
class SolveStats:
    """Instrumented from the start — these are the benchmark numbers in Phase 5."""

    events_placed: int = 0
    events_unplaced: int = 0
    atom_candidates_tried: int = 0
    legality_checks: int = 0
    heap_pops: int = 0
    stale_heap_pops: int = 0
    matching_calls: int = 0
    augmenting_paths: int = 0
    repair_moves: int = 0
    elapsed_seconds: float = 0.0

    # Search counters (Phase 3). DSATUR is greedy and leaves these at zero;
    # they are here rather than in a separate class so one benchmark table can
    # hold every algorithm's row without special-casing the columns.
    nodes_expanded: int = 0
    backtracks: int = 0
    domain_wipeouts: int = 0
    values_pruned: int = 0
    propagation_calls: int = 0
    search_exhausted: bool = False
    budget_exceeded: bool = False
    impossible_events: int = 0
    fell_back_to_seed: bool = False

    def __str__(self) -> str:
        return (
            f"placed={self.events_placed} unplaced={self.events_unplaced} "
            f"legality_checks={self.legality_checks} "
            f"candidates_tried={self.atom_candidates_tried} "
            f"augmenting_paths={self.augmenting_paths} "
            f"repairs={self.repair_moves} "
            f"time={self.elapsed_seconds:.3f}s"
        )


@dataclass
class SolveResult:
    assignment: Assignment = field(default_factory=dict)
    unplaced: list[str] = field(default_factory=list)
    unroomed: list[str] = field(default_factory=list)
    stats: SolveStats = field(default_factory=SolveStats)
    graph: ConflictGraph | None = None

    @property
    def is_complete(self) -> bool:
        return not self.unplaced and not self.unroomed


def solve_dsatur(problem: Problem, graph: ConflictGraph | None = None) -> SolveResult:
    """Colour events into timeslots, then assign rooms per timeslot."""
    started = time.perf_counter()
    stats = SolveStats()
    grid = problem.grid

    if graph is None:
        graph = build_conflict_graph(problem)

    # Pre-narrowed domains: day-tail pruning and pins already applied (Phase 1).
    domains: dict[str, set[int]] = {
        eid: event.feasible_starts(grid) for eid, event in problem.events.items()
    }

    # (resource_id, atom) -> event_id. The single source of truth for clashes.
    busy: dict[tuple[str, int], str] = {}
    # atom -> how many room-needing events occupy it. Cheap necessary condition
    # for the room matching to have any chance of succeeding.
    room_load: dict[int, int] = {}
    num_rooms = len(problem.rooms())

    # saturation[e] = the distinct atoms already occupied by e's neighbours
    saturation: dict[str, set[int]] = {eid: set() for eid in problem.events}

    placed: Assignment = {}
    unplaced: list[str] = []
    # Once an event fails there is no point retrying it: `busy` and `room_load`
    # only ever grow, so an atom that was illegal stays illegal. Without this,
    # a failed event is re-pushed every time a neighbour raises its saturation,
    # retried pointlessly, and appended to `unplaced` more than once — which
    # inflates both the list and events_unplaced.
    failed: set[str] = set()

    def atoms_for(event_id: str, start: int) -> list[int] | None:
        try:
            return problem.events[event_id].occupied_atoms(start, grid)
        except ValueError:
            return None

    def is_legal(event_id: str, start: int) -> bool:
        """No resource clash, and rooms not over-subscribed, at any occupied atom."""
        stats.legality_checks += 1
        event = problem.events[event_id]
        atoms = atoms_for(event_id, start)
        if atoms is None:
            return False

        for atom in atoms:
            if event.needs_room and room_load.get(atom, 0) >= num_rooms:
                return False
            for resource_id in event.resource_ids:
                if (resource_id, atom) in busy:
                    return False
        return True

    def commit(event_id: str, start: int) -> None:
        event = problem.events[event_id]
        atoms = event.occupied_atoms(start, grid)
        for atom in atoms:
            for resource_id in event.resource_ids:
                busy[(resource_id, atom)] = event_id
            if event.needs_room:
                room_load[atom] = room_load.get(atom, 0) + 1
        placed[event_id] = Placement(start_atom=start)

        # Neighbours become more saturated, so they move up the queue.
        for neighbour in graph.neighbours(event_id):
            if neighbour not in placed:
                before = len(saturation[neighbour])
                saturation[neighbour].update(atoms)
                if len(saturation[neighbour]) != before:
                    push(neighbour)

    # --- the priority queue ---
    #
    # DSATUR picks the most saturated uncoloured vertex each round. Saturation
    # changes as we colour, so a heap entry can go stale. Rather than paying
    # O(n) to rescan every round, we re-push on change and discard stale pops
    # ("lazy deletion"). Each event is popped at most once per saturation
    # increase, and stale_heap_pops in the stats shows what that overhead
    # actually costs on real instances.
    heap: list[tuple[int, int, str]] = []

    def push(event_id: str) -> None:
        heapq.heappush(
            heap,
            (-len(saturation[event_id]), -graph.degree(event_id), event_id),
        )

    # --- unit propagation, before any heuristic choice ---
    #
    # An event with exactly one legal atom has no decision to make: it goes
    # there or nowhere. But DSATUR's priority is (saturation, degree), and an
    # event pinned to one atom starts at saturation ZERO, so it sorts LAST —
    # which is how an assembly pinned to Monday period 1 lost that slot to an
    # ordinary lesson and then could not be placed at all.
    #
    # Colouring singletons first is not a heuristic tweak, it is forced. It is
    # also exactly the unit propagation that MRV gets for free in Phase 3 and
    # that saturation ordering does not: this is the same divergence between
    # saturation degree and remaining domain size that made greedy colouring
    # look like it needed backtracking.
    #
    # A no-op for ITC-2007, which pins nothing.
    for event_id in sorted(domains):
        if len(domains[event_id]) != 1:
            continue
        start = next(iter(domains[event_id]))
        if is_legal(event_id, start):
            commit(event_id, start)
            stats.events_placed += 1
        else:
            unplaced.append(event_id)
            failed.add(event_id)
            stats.events_unplaced += 1

    for event_id in problem.events:
        if event_id not in placed and event_id not in failed:
            push(event_id)

    seen_saturation: dict[str, int] = {}

    while heap:
        neg_sat, _, event_id = heapq.heappop(heap)
        stats.heap_pops += 1

        if event_id in placed or event_id in failed:
            stats.stale_heap_pops += 1
            continue
        if -neg_sat != len(saturation[event_id]):
            stats.stale_heap_pops += 1   # superseded by a later push
            continue
        if seen_saturation.get(event_id) == -neg_sat:
            stats.stale_heap_pops += 1   # duplicate at the same saturation
            continue
        seen_saturation[event_id] = -neg_sat

        # Value ordering: prefer the least-loaded atom. Spreading events out
        # keeps room matching feasible and, for ITC, incidentally helps the
        # MinimumWorkingDays soft constraint by not stacking a course onto one
        # day. Ties break on atom index for determinism — important, because a
        # solver whose output changes run to run cannot be benchmarked.
        candidates = sorted(
            domains[event_id],
            key=lambda atom: (room_load.get(atom, 0), atom),
        )

        chosen: int | None = None
        for start in candidates:
            stats.atom_candidates_tried += 1
            if is_legal(event_id, start):
                chosen = start
                break

        if chosen is None:
            unplaced.append(event_id)
            failed.add(event_id)
            stats.events_unplaced += 1
            continue

        commit(event_id, chosen)
        stats.events_placed += 1

    # --- rooms, one timeslot at a time ---
    unroomed = _assign_rooms(problem, placed, stats)

    stats.elapsed_seconds = time.perf_counter() - started
    return SolveResult(
        assignment=placed,
        unplaced=unplaced,
        unroomed=unroomed,
        stats=stats,
        graph=graph,
    )


def _room_fits(room: Resource, event: Event) -> bool:
    """
    Whether a room is eligible for an event at all, before preference ordering.

    Two independent hard requirements, deliberately kept separate: the room
    must be big enough, and it must be of the required KIND. A lab is not a
    large classroom, and no capacity figure expresses that. event.room_kind is
    None for instances that do not distinguish types, which keeps this a no-op
    for ITC-2007.
    """
    if room.capacity < event.min_capacity:
        return False
    if event.room_kind is not None and room.room_kind != event.room_kind:
        return False
    return True


def _assign_rooms(
    problem: Problem, placed: Assignment, stats: SolveStats
) -> list[str]:
    """
    Assign rooms by matching, one atom at a time.

    Events occupying the same atom compete for rooms; events in different atoms
    do not. So this is not one big matching but many small independent ones —
    the main reason Kuhn's is ample (see solver/matching.py).

    A multi-atom event must hold the SAME room for its whole run, so it is
    matched at its first atom and that room is then reserved across the rest.

    ROOM PREFERENCE. Kuhn's maximises the NUMBER of events matched, not the
    QUALITY of the match — any maximum matching will do, and left to itself it
    takes whichever room it reaches first. That is how a 42-student lecture
    ends up in a 32-seat room while a 50-seat room sits empty.

    We can't fix that by changing the algorithm (cardinality is what makes the
    assignment valid), but we can steer which maximum matching it finds, by
    ordering each event's candidate rooms best-fit-first:

        key = (overflow, wasted seats)

    so a room that fits is always preferred to one that doesn't, and among
    rooms that fit, the snuggest wins — which leaves the big rooms free for
    the big classes still to be placed.

    This is a heuristic, not an optimum. Genuinely minimising capacity cost
    would need a min-cost bipartite matching (Hungarian). That is a worthwhile
    Phase 4 upgrade if the measured capacity penalty justifies the complexity;
    this ordering is roughly fifteen lines and captures most of the benefit.
    """
    grid = problem.grid
    rooms = problem.rooms()
    unroomed: list[str] = []

    # atom -> room ids already locked by multi-atom events running through it
    reserved: dict[int, set[str]] = {}

    events_at_atom: dict[int, list[str]] = {}
    for event_id, placement in placed.items():
        event = problem.events[event_id]
        if not event.needs_room:
            continue
        events_at_atom.setdefault(placement.start_atom, []).append(event_id)

    for atom in sorted(events_at_atom):
        event_ids = events_at_atom[atom]

        # Most constrained first: fewest eligible rooms, then biggest class
        # (a big class has fewer rooms that fit, so it should pick early),
        # then longest duration, then id for determinism.
        def constraint_key(eid: str) -> tuple[int, int, int, str]:
            event = problem.events[eid]
            eligible = sum(1 for r in rooms if _room_fits(r, event))
            return (eligible, -event.expected_attendance, -event.duration_atoms, eid)

        event_ids.sort(key=constraint_key)

        candidates: dict[str, list[str]] = {}
        for eid in event_ids:
            event = problem.events[eid]
            span = event.occupied_atoms(placed[eid].start_atom, grid)

            usable = [
                room
                for room in rooms
                if _room_fits(room, event)
                and not any(room.id in reserved.get(a, ()) for a in span)
            ]

            # best fit first: no overflow beats overflow; then least waste
            usable.sort(
                key=lambda room, ev=event: (
                    max(0, ev.expected_attendance - room.capacity),
                    room.capacity,
                    room.id,
                )
            )
            candidates[eid] = [room.id for room in usable]

        matching, paths = max_bipartite_matching(event_ids, candidates)
        stats.matching_calls += 1
        stats.augmenting_paths += paths

        for eid in event_ids:
            room_id = matching.get(eid)
            if room_id is None:
                unroomed.append(eid)
                continue
            placed[eid] = Placement(start_atom=placed[eid].start_atom, room_id=room_id)
            span = problem.events[eid].occupied_atoms(placed[eid].start_atom, grid)
            for a in span:
                reserved.setdefault(a, set()).add(room_id)

    return unroomed