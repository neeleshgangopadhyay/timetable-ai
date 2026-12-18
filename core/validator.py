"""
Validation and scoring.

This exists BEFORE any solver, deliberately. A solver you cannot score is a
solver you cannot debug: you have no way to tell a correct timetable from a
plausible-looking broken one. Every later phase is tested against this file.
"""

from dataclasses import dataclass, field

from core.model import Assignment, Problem


@dataclass(frozen=True)
class Violation:
    """One broken hard constraint, with enough detail to explain it to a human."""

    kind: str          # double_booking | pinned | domain | day_spill | room | incomplete
    detail: str
    event_ids: tuple[str, ...]


@dataclass
class ValidationResult:
    violations: list[Violation] = field(default_factory=list)
    soft_cost: int = 0

    @property
    def is_feasible(self) -> bool:
        return not self.violations

    def __str__(self) -> str:
        if self.is_feasible:
            return f"feasible, soft cost {self.soft_cost}"
        return f"{len(self.violations)} hard violation(s), soft cost {self.soft_cost}"


def find_double_bookings(problem: Problem, assignment: Assignment) -> list[Violation]:
    """
    Find every case of one resource being needed by two events at the same atom.

    ALGORITHM NOTE — this is the interesting bit.

    The naive approach compares every pair of events and checks whether their
    atom ranges and resource sets both intersect: O(E^2 * R).

    Instead we build a hash map keyed on (resource_id, atom) -> event_id and
    walk every event once. A collision on insert IS a double booking. That is
    O(E * D * R) — linear in the total number of occupied resource-atoms,
    independent of how many events there are.

    Concretely: 400 events, each 2 atoms long with 2 resources, is 1,600 map
    insertions versus roughly 160,000 pairwise comparisons.
    """
    occupancy: dict[tuple[str, int], str] = {}
    violations: list[Violation] = []

    for event_id, placement in assignment.items():
        event = problem.events[event_id]
        try:
            atoms = event.occupied_atoms(placement.start_atom, problem.grid)
        except ValueError:
            continue  # reported separately by check_day_spill

        for resource_id in problem.occupied_resources(event, placement):
            for atom in atoms:
                key = (resource_id, atom)
                other = occupancy.get(key)
                if other is not None:
                    day, _ = problem.grid.day_period(atom)
                    resource = problem.resources.get(resource_id)
                    name = resource.name if resource else resource_id
                    violations.append(
                        Violation(
                            kind="double_booking",
                            detail=(
                                f"{name} is needed by both '{other}' and "
                                f"'{event_id}' on day {day} at "
                                f"{problem.grid.clock_time(atom)}"
                            ),
                            event_ids=(other, event_id),
                        )
                    )
                else:
                    occupancy[key] = event_id

    return violations


def check_pinned(problem: Problem, assignment: Assignment) -> list[Violation]:
    """Immovable events (nap, lunch, assembly) must sit exactly where pinned."""
    violations = []
    for event_id, placement in assignment.items():
        event = problem.events[event_id]
        if event.pinned_atom is not None and placement.start_atom != event.pinned_atom:
            violations.append(
                Violation(
                    kind="pinned",
                    detail=(
                        f"'{event.name}' is pinned to atom {event.pinned_atom} "
                        f"but was placed at {placement.start_atom}"
                    ),
                    event_ids=(event_id,),
                )
            )
    return violations


def check_domains(problem: Problem, assignment: Assignment) -> list[Violation]:
    """Each event must start inside its allowed set of atoms."""
    violations = []
    for event_id, placement in assignment.items():
        event = problem.events[event_id]
        if (
            event.allowed_atoms is not None
            and placement.start_atom not in event.allowed_atoms
        ):
            violations.append(
                Violation(
                    kind="domain",
                    detail=(
                        f"'{event.name}' may not start at atom "
                        f"{placement.start_atom} (outside its allowed atoms)"
                    ),
                    event_ids=(event_id,),
                )
            )
    return violations


def check_day_spill(problem: Problem, assignment: Assignment) -> list[Violation]:
    """No event may run past the end of its day."""
    violations = []
    for event_id, placement in assignment.items():
        event = problem.events[event_id]
        try:
            event.occupied_atoms(placement.start_atom, problem.grid)
        except ValueError as exc:
            violations.append(
                Violation(kind="day_spill", detail=str(exc), event_ids=(event_id,))
            )
    return violations


def check_rooms(problem: Problem, assignment: Assignment) -> list[Violation]:
    """Events needing a room must have one, and it must be big enough."""
    violations = []
    for event_id, placement in assignment.items():
        event = problem.events[event_id]

        if event.needs_room and placement.room_id is None:
            violations.append(
                Violation(
                    kind="room",
                    detail=f"'{event.name}' needs a room but none was assigned",
                    event_ids=(event_id,),
                )
            )
            continue

        if placement.room_id is None:
            continue

        room = problem.resources.get(placement.room_id)
        if room is None:
            violations.append(
                Violation(
                    kind="room",
                    detail=f"'{event.name}' assigned unknown room {placement.room_id}",
                    event_ids=(event_id,),
                )
            )
        elif not room.is_room:
            violations.append(
                Violation(
                    kind="room",
                    detail=f"'{event.name}' assigned {room.name}, which is not a room",
                    event_ids=(event_id,),
                )
            )
        elif room.capacity < event.min_capacity:
            violations.append(
                Violation(
                    kind="room",
                    detail=(
                        f"'{event.name}' needs capacity {event.min_capacity} but "
                        f"{room.name} holds {room.capacity}"
                    ),
                    event_ids=(event_id,),
                )
            )
        elif event.room_kind is not None and room.room_kind != event.room_kind:
            # ADDED after annealing was caught moving every science practical out
            # of the lab and into a classroom. The schema calls room kind a hard
            # requirement and refuses an activity whose kind no room provides, so
            # a timetable that breaks it is invalid -- but until now only DSATUR
            # enforced it, which made the rule a property of one code path rather
            # than of the model. Any future mover gets caught here instead.
            #
            # A no-op for ITC: room_kind is None on every event, and None means
            # no requirement.
            violations.append(
                Violation(
                    kind="room",
                    detail=(
                        f"'{event.name}' needs a {event.room_kind} but "
                        f"{room.name} is a {room.room_kind or 'room of no stated kind'}"
                    ),
                    event_ids=(event_id,),
                )
            )

        if not event.needs_room and placement.room_id is not None:
            # The self-clash. Such an event already carries its room among its
            # resources, so a second assignment makes it claim the room twice and
            # double-book against itself. Reported here as what it is, rather
            # than as the baffling "X is needed by both X and X" that
            # find_double_bookings produces downstream.
            violations.append(
                Violation(
                    kind="room",
                    detail=(
                        f"'{event.name}' needs no room of its own but was assigned "
                        f"{room.name if room else placement.room_id}; it already "
                        "holds its room as a resource"
                    ),
                    event_ids=(event_id,),
                )
            )
    return violations


def check_complete(problem: Problem, assignment: Assignment) -> list[Violation]:
    """
    Every event must be placed.

    Deliberately NOT part of validate(): solvers evaluate partial assignments
    constantly, and flagging those as invalid would be noise. Call this only
    when checking a final answer.
    """
    missing = [eid for eid in problem.events if eid not in assignment]
    if not missing:
        return []
    shown = ", ".join(missing[:5])
    suffix = f" (and {len(missing) - 5} more)" if len(missing) > 5 else ""
    return [
        Violation(
            kind="incomplete",
            detail=f"{len(missing)} event(s) not placed: {shown}{suffix}",
            event_ids=tuple(missing),
        )
    ]


def validate(problem: Problem, assignment: Assignment) -> ValidationResult:
    """
    Run every hard check that applies to a partial OR complete assignment.

    Completeness is excluded on purpose — call check_complete separately when
    verifying a final answer. Soft-constraint scoring is format-specific and
    lives alongside its adapter (see core/itc_cost.py).
    """
    violations: list[Violation] = []
    violations += check_day_spill(problem, assignment)
    violations += check_pinned(problem, assignment)
    violations += check_domains(problem, assignment)
    violations += check_rooms(problem, assignment)
    violations += find_double_bookings(problem, assignment)
    return ValidationResult(violations=violations, soft_cost=0)