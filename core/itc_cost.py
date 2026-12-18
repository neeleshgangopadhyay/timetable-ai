"""
ITC-2007 CB-CTT soft-constraint cost.

Official penalty weights, from the competition technical report:
  RoomCapacity          1 per student above the room's capacity
  MinimumWorkingDays    5 per day below the course's minimum
  CurriculumCompactness 2 per isolated lecture
  RoomStability         1 per distinct room beyond the first, per course

These exact weights matter: a different weighting produces numbers that cannot
be compared against published results, which would defeat the point of
benchmarking at all.

Partial-assignment semantics: every function here scores only what is placed.
Charging for unplaced lectures would make the cost dominated by what's missing
rather than by the quality of what's there, and placing a lecture anywhere
would then look like an improvement — destroying the cost's value as a search
signal. Completeness is a hard check (validator.check_complete).
"""

from dataclasses import dataclass

from core.itc import ItcInstance
from core.model import Assignment

W_ROOM_CAPACITY = 1
W_MIN_WORKING_DAYS = 5
W_CURRICULUM_COMPACTNESS = 2
W_ROOM_STABILITY = 1


@dataclass
class SoftCost:
    room_capacity: int = 0
    min_working_days: int = 0
    curriculum_compactness: int = 0
    room_stability: int = 0

    @property
    def total(self) -> int:
        return (
            self.room_capacity
            + self.min_working_days
            + self.curriculum_compactness
            + self.room_stability
        )

    def __str__(self) -> str:
        return (
            f"total={self.total} "
            f"(capacity={self.room_capacity}, "
            f"min_days={self.min_working_days}, "
            f"compactness={self.curriculum_compactness}, "
            f"stability={self.room_stability})"
        )


def period_neighbours(instance) -> dict[int, tuple[int | None, int | None]]:
    """
    For each atom that can begin a period, the atoms beginning the periods
    immediately before and after it ON THE SAME DAY.

    WHY THIS EXISTS. Curriculum compactness asks whether the neighbouring period
    holds another lecture of the same cohort. Both cost paths used to answer that
    with `atom - 1` and `atom + 1`, which is right for ITC -- where one period is
    exactly one atom -- and silently wrong everywhere else.

    In a school the atom is gcd(period, every break). With 40-minute periods and
    a 20-minute break that is 20 minutes, so a period spans TWO atoms and the
    neighbouring period starts at `atom +/- 2`. `atom +/- 1` lands mid-period, a
    position no lecture can ever occupy, so the lookup returned zero every time:
    every lecture counted as isolated, compactness became a constant, and
    simulated annealing could not reduce it by a single point no matter how many
    moves it made -- measured at 291,000 moves with the component pinned at 28.

    This is the same period-versus-atom confusion that core/intervals.py was
    written to avoid in Phase 7a.2 ("coalesce in period space, not atom space"),
    surfacing in a different module.

    The fallback is the ITC case exactly. An instance with no `period_starts` is
    treated as one period per atom, which reproduces `atom +/- 1` bit for bit, so
    every published competition figure is unaffected by construction.
    """
    grid = instance.problem.grid
    starts: dict[int, list[int]] | None = getattr(instance, "period_starts", None)

    if not starts:
        starts = {
            day: list(range(day * grid.atoms_per_day, (day + 1) * grid.atoms_per_day))
            for day in range(grid.days)
        }

    neighbours: dict[int, tuple[int | None, int | None]] = {}
    for atoms in starts.values():
        for index, atom in enumerate(atoms):
            neighbours[atom] = (
                atoms[index - 1] if index > 0 else None,
                atoms[index + 1] if index + 1 < len(atoms) else None,
            )
    return neighbours


def room_capacity_cost(instance: ItcInstance, assignment: Assignment) -> int:
    """1 point for every student who doesn't get a seat, per lecture."""
    cost = 0
    for event_id, placement in assignment.items():
        if placement.room_id is None:
            continue
        course_id = instance.course_of_event.get(event_id)
        if course_id is None:
            # An event with no cost unit -- a fixed block in a native instance.
            # It sits in its named room by definition, so it cannot be short of
            # seats. No-op for ITC, where course_of_event covers every event.
            continue
        course = instance.courses[course_id]
        room = instance.problem.resources[placement.room_id]
        cost += max(0, course.num_students - room.capacity)
    return cost * W_ROOM_CAPACITY


def min_working_days_cost(instance: ItcInstance, assignment: Assignment) -> int:
    """
    5 points per day short of the course's required spread.

    Only courses with at least one placed lecture are scored — see the
    partial-assignment note at the top of this module.
    """
    grid = instance.problem.grid
    cost = 0
    for course in instance.courses.values():
        placed = [eid for eid in course.lecture_event_ids if eid in assignment]
        if not placed:
            continue
        days = {grid.day_period(assignment[eid].start_atom)[0] for eid in placed}
        cost += max(0, course.min_working_days - len(days))
    return cost * W_MIN_WORKING_DAYS


def curriculum_compactness_cost(instance: ItcInstance, assignment: Assignment) -> int:
    """
    2 points per isolated lecture.

    A lecture is isolated if, within its curriculum and on its own day, neither
    the preceding nor the following period holds another lecture of that same
    curriculum. Students shouldn't have single lectures stranded by free hours.
    """
    neighbours = period_neighbours(instance)
    cost = 0

    for members in instance.curricula.values():
        occupied: set[int] = set()
        for course_id in members:
            course = instance.courses.get(course_id)
            if course is None:
                continue
            for event_id in course.lecture_event_ids:
                if event_id in assignment:
                    occupied.add(assignment[event_id].start_atom)

        for atom in occupied:
            # The day boundary is handled by period_neighbours returning None:
            # the atom index is flat across the week, so the period "before"
            # period 0 is last thing on the previous day, which is not adjacent
            # in any sense a student would recognise.
            before, after = neighbours.get(atom, (None, None))
            has_before = before is not None and before in occupied
            has_after = after is not None and after in occupied
            if not has_before and not has_after:
                cost += 1

    return cost * W_CURRICULUM_COMPACTNESS


def room_stability_cost(instance: ItcInstance, assignment: Assignment) -> int:
    """1 point for each extra room a course is spread across."""
    cost = 0
    for course in instance.courses.values():
        rooms = {
            assignment[eid].room_id
            for eid in course.lecture_event_ids
            if eid in assignment and assignment[eid].room_id is not None
        }
        if rooms:
            cost += len(rooms) - 1
    return cost * W_ROOM_STABILITY


def soft_cost(instance: ItcInstance, assignment: Assignment) -> SoftCost:
    return SoftCost(
        room_capacity=room_capacity_cost(instance, assignment),
        min_working_days=min_working_days_cost(instance, assignment),
        curriculum_compactness=curriculum_compactness_cost(instance, assignment),
        room_stability=room_stability_cost(instance, assignment),
    )