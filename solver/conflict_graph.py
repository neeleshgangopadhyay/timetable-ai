"""
The conflict graph: which events can never share a timeslot.

Nodes are events. An edge means the two events compete for at least one
resource (a teacher, a student group, a curriculum) and therefore must not
overlap in time.

NOTE ON ROOMS — deliberately absent here. Rooms are not in Event.resource_ids
because which room an event gets is decided later, by matching. Two events
needing "a room" do not conflict unless rooms actually run out, which is a
counting problem, not a pairwise one. Keeping rooms out of this graph is what
lets room assignment be a clean bipartite matching instead of being tangled
into the colouring.
"""

from dataclasses import dataclass, field

from core.model import Problem


@dataclass
class ConflictGraph:
    adjacency: dict[str, set[str]] = field(default_factory=dict)

    def neighbours(self, event_id: str) -> set[str]:
        return self.adjacency.get(event_id, set())

    def degree(self, event_id: str) -> int:
        return len(self.adjacency.get(event_id, ()))

    @property
    def num_nodes(self) -> int:
        return len(self.adjacency)

    @property
    def num_edges(self) -> int:
        return sum(len(n) for n in self.adjacency.values()) // 2

    def density(self) -> float:
        n = self.num_nodes
        if n < 2:
            return 0.0
        return self.num_edges / (n * (n - 1) / 2)


def build_conflict_graph(problem: Problem) -> ConflictGraph:
    """
    Build the graph by inverting the event -> resources mapping.

    ALGORITHM NOTE. The naive construction compares every pair of events and
    intersects their resource sets: O(E^2 * R).

    Instead we build resource -> [events] first, then add edges only within
    each resource's own event list. Cost becomes the sum of k^2 over resources,
    where k is how many events need that resource — which in a real instance is
    small and bounded, because no single teacher teaches 400 lectures.

    Same inverted-index idea as find_double_bookings in the validator.
    """
    events_by_resource: dict[str, list[str]] = {}
    for event_id, event in problem.events.items():
        for resource_id in event.resource_ids:
            events_by_resource.setdefault(resource_id, []).append(event_id)

    adjacency: dict[str, set[str]] = {eid: set() for eid in problem.events}

    for event_ids in events_by_resource.values():
        for i, a in enumerate(event_ids):
            for b in event_ids[i + 1:]:
                adjacency[a].add(b)
                adjacency[b].add(a)

    return ConflictGraph(adjacency=adjacency)