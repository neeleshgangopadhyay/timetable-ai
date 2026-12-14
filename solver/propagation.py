"""
Constraint propagation for the backtracking solver.

WHAT PROPAGATION BUYS. Plain backtracking discovers a bad decision only when it
reaches the variable that has no values left. Forward checking discovers it at
the moment the decision is made, by removing now-impossible values from every
unassigned neighbour and failing the instant any domain empties. The same
search tree gets explored either way; the difference is how much of it gets
explored before the contradiction surfaces. `nodes_expanded` with propagation
on versus off is the measurement, and it is the number worth reporting.

TWO CONSTRAINT FAMILIES, AND WHY ONLY ONE NEEDS CLEVERNESS.

1. Pairwise, from the conflict graph: two events sharing a resource must not
   overlap in time. Over not-equal constraints, full arc consistency (AC-3)
   prunes nothing that forward checking plus unit propagation misses, because
   a not-equal arc only ever removes a value once the other end is a singleton.
   And unit propagation comes free here: MRV always selects a domain of size 1
   before anything larger, and a domain of size 1 offers exactly one branch.
   So AC-3 is deliberately not implemented — it would be code that measurably
   does nothing. That is a result, not an omission.

2. Room count per atom, a global cardinality constraint: at most `num_rooms`
   room-needing events may occupy one atom. This one is NOT pairwise and is
   where real pruning lives. Two events that share no resource still compete
   if rooms run out, which no edge in the conflict graph expresses.

The strongest form of (2) asks whether the events at an atom can be matched to
rooms at all, not merely counted — a Hall's-theorem question, answerable with
the Phase 2 bipartite matcher. That is implemented below but defaulted OFF,
for a measured reason: ITC-2007 treats capacity as soft, so every event sets
min_capacity=0, every room is eligible for every event, and matching
feasibility collapses to exactly the count. It earns its cost only on data with
real hard room requirements (labs, exam halls) — i.e. our own institution
input, from Phase 7a onward.
"""

from dataclasses import dataclass, field

from core.model import Event, Problem, TimeGrid
from solver.matching import max_bipartite_matching


@dataclass
class DomainStore:
    """
    Event domains plus a trail, so pruning can be undone on backtrack.

    The trail records (event_id, value) for every value removed. Undoing to a
    mark puts exactly those values back. This is the standard trail/mark
    discipline: O(1) to record, O(removed) to undo, and no copying of domains
    at any node — copying 400 sets per node is what makes naive backtracking
    unusable on instances this size.
    """

    domains: dict[str, set[int]] = field(default_factory=dict)
    trail: list[tuple[str, int]] = field(default_factory=list)

    def mark(self) -> int:
        return len(self.trail)

    def remove(self, event_id: str, value: int) -> bool:
        """
        Remove one value. Returns False if that emptied the domain.

        Values already absent are not re-recorded — otherwise undo would put
        back a value that a shallower frame had legitimately removed.
        """
        domain = self.domains[event_id]
        if value in domain:
            domain.remove(value)
            self.trail.append((event_id, value))
        return bool(domain)

    def undo_to(self, mark: int) -> None:
        while len(self.trail) > mark:
            event_id, value = self.trail.pop()
            self.domains[event_id].add(value)

    def size(self, event_id: str) -> int:
        return len(self.domains[event_id])


def initial_domains(problem: Problem) -> DomainStore:
    """
    Starting domains: every legal start atom for each event.

    `feasible_starts` has already applied pins and pruned the tail of each day
    (an event of 3 atoms cannot start in the last 2 atoms of a day), so search
    never has to rediscover either.
    """
    return DomainStore(
        domains={
            eid: set(event.feasible_starts(problem.grid))
            for eid, event in problem.events.items()
        }
    )


def overlapping_starts(occupied: list[int], other: Event, grid: TimeGrid) -> set[int]:
    """
    Every start atom at which `other` would overlap the given occupied atoms.

    An event of duration d starting at s covers s .. s+d-1, so it collides with
    atom a whenever s is in a-d+1 .. a. For ITC-2007 every lecture has d=1 and
    this is just the occupied atoms themselves; the general form is what lets
    the same solver handle a 45-minute activity on a 15-minute grid.
    """
    return {
        atom - offset
        for atom in occupied
        for offset in range(other.duration_atoms)
    }


def forward_check(
    problem: Problem,
    store: DomainStore,
    graph,
    assigned: dict[str, int],
    event_id: str,
    occupied: list[int],
    room_load: dict[int, int],
    num_rooms: int,
    stats,
) -> bool:
    """
    Prune the consequences of assigning `event_id` across its occupied atoms.

    Returns False on a domain wipeout — the caller must then undo and try the
    next value.

    Two passes, matching the two constraint families above.
    """
    stats.propagation_calls += 1
    grid = problem.grid

    # --- pass 1: pairwise, over conflict-graph neighbours only ---
    #
    # Only neighbours can clash, so this touches degree(e) events rather than
    # all of them. On ITC instances degree averages ~20 against 150-430 events.
    for neighbour_id in graph.neighbours(event_id):
        if neighbour_id in assigned:
            continue
        neighbour = problem.events[neighbour_id]
        for start in overlapping_starts(occupied, neighbour, grid):
            if start in store.domains[neighbour_id]:
                stats.values_pruned += 1
                if not store.remove(neighbour_id, start):
                    stats.domain_wipeouts += 1
                    return False

    # --- pass 2: room-count bound, over atoms that just filled up ---
    #
    # Only an atom that reached the bound *because of this assignment* changes
    # anything, so the expensive sweep over all unassigned events runs at most
    # once per atom per branch, not once per node.
    event = problem.events[event_id]
    if not event.needs_room:
        return True

    saturated = [a for a in occupied if room_load.get(a, 0) >= num_rooms]
    if not saturated:
        return True

    for other_id, other in problem.events.items():
        if other_id in assigned or other_id == event_id or not other.needs_room:
            continue
        for start in overlapping_starts(saturated, other, grid):
            if start in store.domains[other_id]:
                stats.values_pruned += 1
                if not store.remove(other_id, start):
                    stats.domain_wipeouts += 1
                    return False

    return True


def room_matching_feasible(
    problem: Problem, assigned: dict[str, int], atoms: list[int]
) -> bool:
    """
    Can the events at these atoms actually be given distinct suitable rooms?

    Stronger than counting: five events and five rooms pass the count, but fail
    this if four of them need the one room big enough. Reuses the Phase 2
    matcher unchanged — the same code that *assigns* rooms during construction
    answers "is a room assignment still possible?" during search.

    OFF by default. See the module docstring: on ITC-2007 data min_capacity is
    0 everywhere, so every room is eligible for every event and this returns
    exactly what the count already said, for the price of a matching per node.
    """
    rooms = problem.rooms()
    grid = problem.grid

    for atom in atoms:
        here = [
            eid
            for eid, start in assigned.items()
            if problem.events[eid].needs_room
            and atom in problem.events[eid].occupied_atoms(start, grid)
        ]
        if len(here) <= 1:
            continue
        candidates = {
            eid: [
                r.id for r in rooms if r.capacity >= problem.events[eid].min_capacity
            ]
            for eid in here
        }
        matching, _ = max_bipartite_matching(here, candidates)
        if len(matching) < len(here):
            return False
    return True