"""
Maximum bipartite matching (Kuhn's augmenting-path algorithm).

Used to assign rooms to the events sharing one timeslot: events on the left,
rooms on the right, an edge where the room is large enough and otherwise
suitable. A maximum matching that covers every event is a valid room
assignment; if it doesn't cover them all, that timeslot is over-subscribed.

WHY KUHN'S AND NOT HOPCROFT-KARP. Hopcroft-Karp is O(E*sqrt(V)) against
Kuhn's O(V*E), but the advantage only materialises in the hundreds of nodes.
Here each matching is one timeslot's worth of events against the room list —
in ITC-2007's largest instances that's roughly 20 x 20. At that size Kuhn's
runs in microseconds and is a third of the code, so the extra complexity would
buy nothing measurable. (If a future instance made matching the bottleneck,
the interface below would not change — only the body of this function.)
"""


def max_bipartite_matching(
    left: list[str],
    candidates: dict[str, list[str]],
) -> tuple[dict[str, str], int]:
    """
    Match each left node to at most one right node.

    left:       left-hand node ids, in the order they should be tried
    candidates: left id -> the right ids it may be matched to

    Returns (matching, augmenting_paths_found) where matching maps
    left id -> right id for every left node that got matched.

    Trying the left nodes in a sensible order matters: the greedy pass is
    cheap and a good order means fewer augmenting paths. Callers pass the most
    constrained events first.
    """
    match_right_to_left: dict[str, str] = {}
    augmenting_paths = 0

    def try_assign(u: str, visited: set[str]) -> bool:
        """
        Depth-first search for an augmenting path from left node u.

        For each room u could take: if it's free, take it. If it's taken,
        recursively ask its current occupant to move elsewhere. visited stops
        us from re-examining a room within one search.
        """
        for v in candidates.get(u, ()):
            if v in visited:
                continue
            visited.add(v)
            holder = match_right_to_left.get(v)
            if holder is None or try_assign(holder, visited):
                match_right_to_left[v] = u
                return True
        return False

    for u in left:
        if try_assign(u, set()):
            augmenting_paths += 1

    matching = {u: v for v, u in match_right_to_left.items()}
    return matching, augmenting_paths