"""
ITC-2007 Track 3 (curriculum-based course timetabling) adapter.

Why this is built before the user-facing input path: the ITC format forces us
to model the full problem — courses made of multiple lectures, curricula with
shared students, per-course unavailability, four weighted soft constraints.
A simple web form would let us under-model, and we'd discover the gap halfway
through the solver.

Format (from the official ITC-2007 spec):

    Name: ToyExample
    Courses: 4
    Rooms: 2
    Days: 5
    Periods_per_day: 4
    Curricula: 2
    Constraints: 8

    COURSES:
    <CourseID> <TeacherID> <#Lectures> <MinWorkingDays> <#Students>

    ROOMS:
    <RoomID> <Capacity>

    CURRICULA:
    <CurriculumID> <#Courses> <CourseID> ... <CourseID>

    UNAVAILABILITY_CONSTRAINTS:
    <CourseID> <Day> <Day_Period>

    END.
"""

from dataclasses import dataclass, field
from pathlib import Path

from core.model import Event, Problem, Resource, TimeGrid


@dataclass
class ItcCourse:
    """A course is a container for N lectures, each of which is scheduled separately."""

    id: str
    teacher_id: str
    num_lectures: int
    min_working_days: int
    num_students: int
    lecture_event_ids: list[str] = field(default_factory=list)


@dataclass
class ItcInstance:
    """
    A parsed instance: the generic Problem plus the ITC-specific metadata the
    soft-cost function needs (course grouping, curriculum membership, headcounts).
    """

    name: str
    problem: Problem
    courses: dict[str, ItcCourse] = field(default_factory=dict)
    curricula: dict[str, list[str]] = field(default_factory=dict)
    course_of_event: dict[str, str] = field(default_factory=dict)


_SECTIONS = ("COURSES:", "ROOMS:", "CURRICULA:", "UNAVAILABILITY_CONSTRAINTS:")


def parse_itc(path: str | Path) -> ItcInstance:
    """Parse an ITC-2007 CB-CTT instance file into an ItcInstance."""
    text = Path(path).read_text(encoding="utf-8")
    return parse_itc_text(text)


def parse_itc_text(text: str) -> ItcInstance:
    """Parse instance content from a string. Separated out so tests need no files."""
    header: dict[str, str] = {}
    sections: dict[str, list[str]] = {name: [] for name in _SECTIONS}
    current: str | None = None

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line == "END.":
            continue

        if line in _SECTIONS:
            current = line
            continue

        if current is None:
            # still in the header: "Key: value"
            if ":" in line:
                key, _, value = line.partition(":")
                header[key.strip()] = value.strip()
            continue

        sections[current].append(line)

    days = int(header["Days"])
    periods_per_day = int(header["Periods_per_day"])
    grid = TimeGrid(
        days=days,
        atoms_per_day=periods_per_day,
        atom_minutes=60,
        day_start_minute=8 * 60,
    )

    resources: dict[str, Resource] = {}
    events: dict[str, Event] = {}
    courses: dict[str, ItcCourse] = {}
    curricula: dict[str, list[str]] = {}
    course_of_event: dict[str, str] = {}

    # --- rooms ---
    for line in sections["ROOMS:"]:
        room_id, capacity = line.split()
        resources[room_id] = Resource(
            id=room_id, name=room_id, kind="room", capacity=int(capacity)
        )

    # --- courses (and their teachers, which become person resources) ---
    for line in sections["COURSES:"]:
        course_id, teacher_id, n_lectures, min_days, n_students = line.split()
        courses[course_id] = ItcCourse(
            id=course_id,
            teacher_id=teacher_id,
            num_lectures=int(n_lectures),
            min_working_days=int(min_days),
            num_students=int(n_students),
        )
        if teacher_id not in resources:
            resources[teacher_id] = Resource(
                id=teacher_id, name=teacher_id, kind="person"
            )

    # --- curricula become resources too, so curriculum clashes are just
    #     double-bookings and need no special-case constraint ---
    course_curricula: dict[str, list[str]] = {cid: [] for cid in courses}
    for line in sections["CURRICULA:"]:
        parts = line.split()
        curriculum_id, n_courses = parts[0], int(parts[1])
        members = parts[2 : 2 + n_courses]
        curricula[curriculum_id] = members
        resources[curriculum_id] = Resource(
            id=curriculum_id, name=curriculum_id, kind="person"
        )
        for course_id in members:
            course_curricula[course_id].append(curriculum_id)

    # --- unavailability: course cannot be taught at (day, period) ---
    unavailable: dict[str, set[int]] = {cid: set() for cid in courses}
    for line in sections["UNAVAILABILITY_CONSTRAINTS:"]:
        course_id, day, period = line.split()
        unavailable[course_id].add(grid.atom_index(int(day), int(period)))

    all_atoms = set(range(grid.total_atoms))

    # --- one Event per lecture ---
    for course in courses.values():
        allowed = all_atoms - unavailable[course.id]
        for i in range(course.num_lectures):
            event_id = f"{course.id}#{i}"
            events[event_id] = Event(
                id=event_id,
                name=f"{course.id} lecture {i + 1}",
                duration_atoms=1,                   # ITC lectures are one period
                resource_ids=[course.teacher_id, *course_curricula[course.id]],
                allowed_atoms=set(allowed),
                needs_room=True,
                min_capacity=0,                     # capacity is SOFT in ITC-2007
                expected_attendance=course.num_students,
            )
            course.lecture_event_ids.append(event_id)
            course_of_event[event_id] = course.id

    return ItcInstance(
        name=header.get("Name", "unnamed"),
        problem=Problem(grid=grid, resources=resources, events=events),
        courses=courses,
        curricula=curricula,
        course_of_event=course_of_event,
    )