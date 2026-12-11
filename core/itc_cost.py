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


def room_capacity_cost(instance: ItcInstance, assignment: Assignment) -> int:
    """1 point for every student who doesn't get a seat, per lecture."""
    cost = 0
    for event_id, placement in assignment.items():
        if placement.room_id is None:
            continue
        course = instance.courses[instance.course_of_event[event_id]]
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
    grid = instance.problem.grid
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
            _, period = grid.day_period(atom)
            has_before = period > 0 and (atom - 1) in occupied
            has_after = period < grid.atoms_per_day - 1 and (atom + 1) in occupied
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