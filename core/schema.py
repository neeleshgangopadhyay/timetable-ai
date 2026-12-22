"""
The native institution format — the second adapter into the same core Problem.

WHY A SECOND ADAPTER AND NOT A SECOND MODEL. The ITC-2007 parser was built
first on purpose, and the payoff is here: every algorithm in solver/ consumes
`Problem`, so a school described in JSON gets DSATUR, backtracking, annealing
and conflict extraction for free, with no branching anywhere. If this module
produced its own problem type, each of those would need a second code path, and
the two would drift.

So the contract of this file is narrow and strict: **JSON in, the same Problem
out.** Anything institution-specific that the solver does not need — role sets,
day names, subject names, per-group load bounds — rides alongside in
`InstitutionInstance`, exactly as `ItcInstance` carries the course/curriculum
metadata the ITC soft costs need.

THREE THINGS THAT LOOK LIKE THEY NEED NEW MACHINERY AND DO NOT:

1. A SHORT SATURDAY. The grid stays rectangular — `atoms_per_day` is the
   longest day — and a four-period Saturday is modelled as an eight-period day
   whose last four periods are CLOSED. Closing an atom is the same mechanism as
   a teacher being unavailable, so `atom_index` and `day_period` stay exact
   inverses and nothing downstream changes. A ragged grid would have meant
   touching every algorithm.

2. BREAKS. A 20-minute break between 40-minute periods is not a period, so it
   cannot be "a closed period". Instead the atom is made the greatest common
   divisor of the period length and every break length, which makes both exact:
   with 40-minute periods and 20/40-minute breaks the atom is 20 minutes, a
   period is two atoms, lunch is two closed atoms. Clock times then come out
   right, and a double-period practical cannot straddle lunch because the break
   atoms are closed and a start is only offered when its whole span is clear.

3. A FIXED BLOCK IN A NAMED ROOM. Assembly in the Hall needs no room matching
   at all — the Hall is simply listed among the event's resources and
   `needs_room` is False. The unified resource model already forbids two events
   holding one resource, so a named room is just another attendee.

WHAT THE SOLVER STILL CANNOT DO, and is not pretended here: the per-group
`min_periods_per_day`, `max_periods_per_day` and `max_consecutive_free` fields
are parsed, validated and carried, but no soft-cost component reads them yet.
They are two new incremental terms in `SoftState`, closest in shape to the
existing curriculum-compactness term, and they are deliberately not smuggled
into this commit. Parsing a preference is not honouring it, and a schema that
accepts a field the engine ignores should say so out loud.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path

from core.constraints import RelaxableConstraint
# Reusing ITC's dataclass rather than declaring a parallel one, so the two
# adapters cannot drift apart in a field name or a default. The direction of the
# import reads backwards -- a school importing a competition format -- and the
# honest fix is to lift this shape into a neutrally-named module that both
# adapters import. That is a rename touching the files behind the published
# 85.4% figure, so it is deliberately deferred rather than bundled in here.
from core.itc import ItcCourse
from core.model import Event, Problem, Resource, TimeGrid


class SchemaError(ValueError):
    """
    An institution description that cannot be loaded.

    Always names the offending id or field. The reader of this message is an
    administrator who mistyped a teacher id, not a programmer reading a
    traceback, so "activity a7 names teacher p9, which is not in people" beats
    a KeyError every time.
    """


# --------------------------------------------------------------------------
# the declared shape
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class DaySpec:
    name: str
    periods: int


@dataclass(frozen=True)
class BreakSpec:
    after_period: int        # 1-based, as an administrator would say it
    minutes: int
    name: str = ""


@dataclass(frozen=True)
class Person:
    """
    A human. `roles` is a SET, never a single value.

    A dean who teaches submits availability like any teacher and also opens
    windows; a student who is a lab assistant submits nothing but must not be
    double-booked. Both are one person with two roles, not two records, and
    collapsing roles to one field makes both cases unrepresentable.
    """

    id: str
    name: str
    roles: frozenset[str]
    # The cohort this person ATTENDS with, which is what makes "show me my
    # timetable" answerable for a student. A teacher needs none: staff appear in
    # an event's resource_ids directly, so their own events are already findable.
    # A student does not -- the GROUP is the resource, not the child -- so
    # without this a student role could be authorised and still see nothing.
    #
    # Optional rather than required for students, because a student whose class
    # has not been set yet is a half-finished roster, not a corrupt one. The API
    # says so in words instead of the parser refusing the whole institution.
    group_id: str | None = None

    def has_role(self, role: str) -> bool:
        return role in self.roles


@dataclass(frozen=True)
class RoomSpec:
    id: str
    name: str
    kind: str                # "classroom" | "lab" | "hall" | ...
    capacity: int


@dataclass(frozen=True)
class Group:
    """A class or cohort that attends together — ITC's curriculum, renamed for humans."""

    id: str
    name: str
    size: int
    min_periods_per_day: int | None = None     # parsed, not yet enforced
    max_periods_per_day: int | None = None     # parsed, not yet enforced
    max_consecutive_free: int | None = None    # parsed, not yet enforced
    free_first_period: bool | None = None      # parsed, not yet enforced


@dataclass
class Activity:
    """
    A subject taught to a group by a teacher, N times a week.

    Mirrors ItcCourse: a container for N separately-scheduled sessions. The
    duration is per session and may be given in periods or in minutes — an
    administrator thinks "the practical is 80 minutes", not "the practical is
    two atoms".
    """

    id: str
    subject: str
    teacher_id: str
    group_id: str
    sessions: int
    duration_atoms: int
    duration_minutes: int
    room_kind: str | None = None
    # The fewest distinct days this subject's sessions should be spread over.
    # ITC calls it min_working_days and reads it from the instance file; here it
    # is a pedagogical preference an administrator opts into ("five maths
    # lessons, but not three of them on Tuesday"). DEFAULT 1 IS A DELIBERATE
    # NO-OP: the cost is max(0, min_days - days_used) * 5, and any subject with a
    # placed session already uses at least one day, so an institution that says
    # nothing is charged nothing.
    min_days: int = 1
    session_event_ids: list[str] = field(default_factory=list)


@dataclass
class FixedBlock:
    """Assembly, games, a staff meeting: immovable, and not subject teaching."""

    id: str
    name: str
    day: int
    first_period: int                       # 0-based
    duration_atoms: int
    resource_ids: list[str] = field(default_factory=list)
    event_id: str = ""


@dataclass
class InstitutionInstance:
    """The generic Problem plus everything only this domain needs."""

    name: str
    kind: str
    problem: Problem
    days: list[DaySpec] = field(default_factory=list)
    breaks: list[BreakSpec] = field(default_factory=list)
    people: dict[str, Person] = field(default_factory=dict)
    rooms: dict[str, RoomSpec] = field(default_factory=dict)
    groups: dict[str, Group] = field(default_factory=dict)
    activities: dict[str, Activity] = field(default_factory=dict)
    fixed_blocks: dict[str, FixedBlock] = field(default_factory=dict)
    activity_of_event: dict[str, str] = field(default_factory=dict)
    # event -> the id a RelaxableConstraint is keyed by, which here is the
    # TEACHER, not the activity. Constraints are per person so an explanation
    # can name a human; events belong to activities. problem_with() needs the
    # join, and without it a conflict search silently finds nothing.
    constraint_subject_of_event: dict[str, str] = field(default_factory=dict)
    # Each event's domain with NO relaxable constraint applied. Phase 6's
    # problem_with() rebuilds domains from this rather than from "every atom in
    # the week", because here a legal start must be a period boundary whose
    # whole span clears the breaks and the tail of a short day. Without it the
    # feasibility oracle would re-admit mid-period and break-atom starts and
    # call impossible timetables possible.
    baseline_atoms: dict[str, frozenset[int]] = field(default_factory=dict)
    closed_atoms: frozenset[int] = frozenset()
    period_starts: dict[int, list[int]] = field(default_factory=dict)
    constraints: list[RelaxableConstraint] = field(default_factory=list)

    # --- THE SOFT-COST PROTOCOL ------------------------------------------
    #
    # solver/soft_state.py and core/itc_cost.py read exactly three things off an
    # instance: `courses`, `curricula` and `course_of_event`. Until this was
    # added a school satisfied none of them, so solve_annealing raised
    # AttributeError and the pipeline skipped its whole improvement stage --
    # feasible timetables with oversized rooms and five maths lessons bunched
    # onto one day, and no indication anything had been skipped.
    #
    # The four soft constraints themselves are NOT ITC-specific. Room fit, how
    # many days a subject is spread over, how compact a cohort's day is, and
    # whether a subject keeps one room are what "a good timetable" means in any
    # institution. Only the vocabulary was ITC's, which is why this is an
    # adapter and not new theory.
    #
    #   courses         <- activities        (a container for N sessions)
    #   curricula       <- groups            (who attends together)
    #   course_of_event <- activity_of_event (same mapping, ITC's name)
    #
    # FIXED BLOCKS ARE DELIBERATELY ABSENT from course_of_event. Assembly is not
    # a subject being taught: it has no spread requirement, no room-stability
    # preference, and it sits in the Hall by definition so it cannot be short of
    # seats. An event that belongs to no cost unit contributes no soft cost --
    # the same rule as Step 1.3's "score only what is placed", one level down.
    courses: dict[str, ItcCourse] = field(default_factory=dict)
    curricula: dict[str, list[str]] = field(default_factory=dict)
    course_of_event: dict[str, str] = field(default_factory=dict)

    def events_for(self, person_id: str) -> list[str]:
        """
        The events this person should be shown, by id.

        Two routes in, and both are needed:

          - as a RESOURCE: anyone named on the event itself -- the teacher taking
            it, a lab assistant on duty, the dean sitting in an assembly.
          - as a MEMBER of the attending group: a student, for whom the cohort is
            the resource and the child is not.

        A person with both roles gets the union, which is exactly right for a
        student lab assistant: their own lessons plus their duties. Returning a
        union rather than branching on role is what keeps this correct for the
        combinations the role SET was introduced to represent.
        """
        person = self.people.get(person_id)
        group_id = person.group_id if person else None

        visible = []
        for event_id, event in self.problem.events.items():
            if person_id in event.resource_ids:
                visible.append(event_id)
            elif group_id is not None and group_id in event.resource_ids:
                visible.append(event_id)
        return sorted(visible)

    def teaching_atoms(self) -> int:
        """Atoms that are actually available for teaching, for capacity sanity checks."""
        return self.problem.grid.total_atoms - len(self.closed_atoms)


# --------------------------------------------------------------------------
# the week
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Layout:
    grid: TimeGrid
    closed_atoms: frozenset[int]
    period_starts: dict[int, list[int]]      # day -> flat atom index of each period


def _build_layout(
    days: list[DaySpec],
    breaks: list[BreakSpec],
    period_minutes: int,
    day_start_minute: int,
    atom_minutes: int | None,
) -> _Layout:
    """
    Turn a human description of the week into a rectangular atom grid.

    The atom defaults to gcd(period, every break) so that periods and breaks are
    both a whole number of atoms. Overriding it is allowed but checked, because
    an atom that does not divide the period length cannot represent the week at
    all.

    Returns the grid, the atoms nothing may occupy, and where each period starts.
    """
    if not days:
        raise SchemaError("grid.days is empty — an institution needs at least one day")
    if period_minutes <= 0:
        raise SchemaError(f"grid.period_minutes must be positive, got {period_minutes}")

    if atom_minutes is None:
        atom_minutes = period_minutes
        for brk in breaks:
            atom_minutes = gcd(atom_minutes, brk.minutes)

    if atom_minutes <= 0:
        raise SchemaError(f"atom_minutes must be positive, got {atom_minutes}")
    if period_minutes % atom_minutes:
        raise SchemaError(
            f"period_minutes ({period_minutes}) is not a whole number of "
            f"atoms ({atom_minutes}) — pick an atom length that divides it"
        )
    for brk in breaks:
        if brk.minutes % atom_minutes:
            raise SchemaError(
                f"break after period {brk.after_period} is {brk.minutes} minutes, "
                f"not a whole number of {atom_minutes}-minute atoms"
            )

    period_atoms = period_minutes // atom_minutes
    breaks_after = {b.after_period: b.minutes // atom_minutes for b in breaks}

    # Walk each day independently: days differ in length, and a break only
    # happens if the day actually reaches the period it follows (a four-period
    # Saturday has no lunch after period five).
    starts_relative: dict[int, list[int]] = {}
    closed_relative: dict[int, set[int]] = {}
    day_lengths: list[int] = []

    for index, day in enumerate(days):
        if day.periods <= 0:
            raise SchemaError(
                f"day '{day.name}' has {day.periods} periods — "
                "remove the day instead of giving it none"
            )
        offset = 0
        starts_relative[index] = []
        closed_relative[index] = set()

        for period in range(day.periods):
            starts_relative[index].append(offset)
            offset += period_atoms

            # 1-based in the schema, so period 0 is "after_period 1"
            gap = breaks_after.get(period + 1)
            if gap and period + 1 < day.periods:
                closed_relative[index].update(range(offset, offset + gap))
                offset += gap

        day_lengths.append(offset)

    atoms_per_day = max(day_lengths)

    grid = TimeGrid(
        days=len(days),
        atoms_per_day=atoms_per_day,
        atom_minutes=atom_minutes,
        day_start_minute=day_start_minute,
    )

    # A short day is a full-length day whose tail is closed. This is the whole
    # trick that keeps the grid rectangular.
    closed: set[int] = set()
    period_starts: dict[int, list[int]] = {}
    for index in range(len(days)):
        for offset in closed_relative[index]:
            closed.add(grid.atom_index(index, offset))
        for offset in range(day_lengths[index], atoms_per_day):
            closed.add(grid.atom_index(index, offset))
        period_starts[index] = [
            grid.atom_index(index, offset) for offset in starts_relative[index]
        ]

    return _Layout(
        grid=grid, closed_atoms=frozenset(closed), period_starts=period_starts
    )


def _open_starts(layout: _Layout, duration_atoms: int) -> set[int]:
    """
    Every atom a session of this length could start at.

    A session must begin on a period boundary and its whole span must be clear
    of closed atoms — which is what stops a double period from straddling lunch
    or running off the end of a short day. Checking the SPAN rather than only
    the start matters: `Event.allowed_atoms` constrains where an event begins,
    so a span check done anywhere later would be done too late.
    """
    grid = layout.grid
    starts: set[int] = set()

    for day, period_atoms in layout.period_starts.items():
        for start in period_atoms:
            _, offset = grid.day_period(start)
            if offset + duration_atoms > grid.atoms_per_day:
                continue
            span = range(start, start + duration_atoms)
            if any(atom in layout.closed_atoms for atom in span):
                continue
            starts.add(start)

    return starts


# --------------------------------------------------------------------------
# parsing
# --------------------------------------------------------------------------


def parse_institution_file(path: str | Path) -> InstitutionInstance:
    return parse_institution(json.loads(Path(path).read_text(encoding="utf-8")))


def parse_institution_text(text: str) -> InstitutionInstance:
    """Parse from a JSON string. Separated out so tests need no files."""
    return parse_institution(json.loads(text))



def resolve_day_name(day_name: str, day_index: dict[str, int]) -> int | None:
    """
    A day name resolved to its index, forgiving the abbreviation a human uses.

    Returns None when it cannot be resolved; the caller decides how to complain,
    because a schema error and a rejected constraint read very differently.

    WHY THIS IS NOT PROMPT WORK. The parse prompt already lists an institution's
    exact day names and says to use only those. A model asked about "Friday
    afternoons" wrote "Friday" anyway, copying the word out of the teacher's own
    sentence, and a strict lookup then told them Friday is not one of Mon, Tue,
    Wed, Thu, Fri. True, and useless. A prompt instruction is a request; a
    deterministic match is a guarantee.

    IT STILL REFUSES WHAT IT CANNOT RESOLVE. Exact first, then
    case-insensitive, then by prefix in either direction -- and a prefix fitting
    more than one day returns None rather than a guess. In a week with Saturday
    and Sunday, "S" names neither, and quietly choosing one would block the
    wrong day of somebody's week.

    ONE implementation, used by both the schema reader and the English parser.
    The same rule written twice is how the period-versus-atom adjacency bug
    reached two modules before anyone noticed.
    """
    if day_name in day_index:
        return day_index[day_name]

    wanted = str(day_name).strip().lower()
    if not wanted:
        return None

    exact = [name for name in day_index if name.lower() == wanted]
    if len(exact) == 1:
        return day_index[exact[0]]

    # "Friday" against "Fri", and "Fri" against "Friday": a week may be written
    # either way round, so neither side is assumed to be the longer one.
    prefix = [
        name for name in day_index
        if name.lower().startswith(wanted) or wanted.startswith(name.lower())
    ]
    if len(prefix) == 1:
        return day_index[prefix[0]]
    return None


def day_candidates(day_name: str, day_index: dict[str, int]) -> list[str]:
    """Which days a name could have meant, for an error worth reading."""
    wanted = str(day_name).strip().lower()
    if not wanted:
        return []
    return sorted(
        name for name in day_index
        if name.lower().startswith(wanted) or wanted.startswith(name.lower())
    )

def _require(data: dict, key: str, where: str):
    if key not in data:
        raise SchemaError(f"{where} is missing required field '{key}'")
    return data[key]


def _parse_clock(value: str) -> int:
    """'08:30' -> 510 minutes past midnight."""
    try:
        hours, _, minutes = value.partition(":")
        total = int(hours) * 60 + int(minutes)
    except (ValueError, AttributeError) as exc:
        raise SchemaError(f"day_start '{value}' is not a HH:MM time") from exc
    if not 0 <= total < 24 * 60:
        raise SchemaError(f"day_start '{value}' is not a time of day")
    return total


def parse_institution(data: dict) -> InstitutionInstance:
    """
    Build an InstitutionInstance — and therefore a solvable Problem — from the
    native JSON description.

    Validation is eager and names the offending id, because the caller is an
    administrator filling in a form, not a programmer reading a traceback. An
    unknown teacher id is caught here rather than surfacing later as an empty
    domain that looks like an over-constrained timetable.
    """
    institution = data.get("institution") or {}
    name = institution.get("name", "unnamed institution")
    kind = institution.get("type", "generic")

    # --- the week ---
    grid_spec = _require(data, "grid", "the institution")
    raw_days = _require(grid_spec, "days", "grid")
    days = [
        DaySpec(
            name=str(d.get("name", f"Day {i + 1}")),
            periods=int(_require(d, "periods", f"grid.days[{i}]")),
        )
        for i, d in enumerate(raw_days)
    ]
    breaks = [
        BreakSpec(
            after_period=int(_require(b, "after_period", "a break")),
            minutes=int(_require(b, "minutes", "a break")),
            name=str(b.get("name", "")),
        )
        for b in grid_spec.get("breaks", [])
    ]
    layout = _build_layout(
        days=days,
        breaks=breaks,
        period_minutes=int(_require(grid_spec, "period_minutes", "grid")),
        day_start_minute=_parse_clock(grid_spec.get("day_start", "08:00")),
        atom_minutes=grid_spec.get("atom_minutes"),
    )
    grid = layout.grid
    day_index = {day.name: i for i, day in enumerate(days)}

    resources: dict[str, Resource] = {}
    events: dict[str, Event] = {}

    # --- people ---
    people: dict[str, Person] = {}
    for raw in data.get("people", []):
        person_id = str(_require(raw, "id", "a person"))
        if person_id in people:
            raise SchemaError(f"duplicate person id '{person_id}'")
        roles = frozenset(str(r) for r in raw.get("roles", ["teacher"]))
        if not roles:
            raise SchemaError(f"person '{person_id}' has no roles")
        group_id = raw.get("group")
        if group_id is not None:
            group_id = str(group_id)
        people[person_id] = Person(
            id=person_id,
            name=str(raw.get("name", person_id)),
            roles=roles,
            group_id=group_id,
        )
        resources[person_id] = Resource(
            id=person_id, name=people[person_id].name, kind="person"
        )

    # --- rooms ---
    rooms: dict[str, RoomSpec] = {}
    for raw in data.get("rooms", []):
        room_id = str(_require(raw, "id", "a room"))
        if room_id in rooms or room_id in resources:
            raise SchemaError(f"duplicate resource id '{room_id}'")
        rooms[room_id] = RoomSpec(
            id=room_id,
            name=str(raw.get("name", room_id)),
            kind=str(raw.get("kind", "classroom")),
            capacity=int(raw.get("capacity", 0)),
        )
        resources[room_id] = Resource(
            id=room_id,
            name=rooms[room_id].name,
            kind="room",
            capacity=rooms[room_id].capacity,
            room_kind=rooms[room_id].kind,
        )

    # --- groups become resources, so a group clash is an ordinary double
    #     booking and needs no special-case constraint (same trick the ITC
    #     adapter plays with curricula) ---
    groups: dict[str, Group] = {}
    for raw in data.get("groups", []):
        group_id = str(_require(raw, "id", "a group"))
        if group_id in resources:
            raise SchemaError(f"duplicate resource id '{group_id}'")
        groups[group_id] = Group(
            id=group_id,
            name=str(raw.get("name", group_id)),
            size=int(raw.get("size", 0)),
            min_periods_per_day=raw.get("min_periods_per_day"),
            max_periods_per_day=raw.get("max_periods_per_day"),
            max_consecutive_free=raw.get("max_consecutive_free"),
            free_first_period=raw.get("free_first_period"),
        )
        resources[group_id] = Resource(
            id=group_id, name=groups[group_id].name, kind="person"
        )

    # Checked here rather than inline, because groups are parsed after people and
    # a forward reference cannot be validated before its target exists.
    for person in people.values():
        if person.group_id is not None and person.group_id not in groups:
            raise SchemaError(
                f"person '{person.id}' is in group '{person.group_id}', "
                f"which is not one of {sorted(groups)}"
            )

    room_kinds = {room.kind for room in rooms.values()}

    # --- activities: one Event per session ---
    activities: dict[str, Activity] = {}
    activity_of_event: dict[str, str] = {}
    constraint_subject_of_event: dict[str, str] = {}
    baseline_atoms: dict[str, frozenset[int]] = {}

    for raw in data.get("activities", []):
        activity_id = str(_require(raw, "id", "an activity"))
        if activity_id in activities:
            raise SchemaError(f"duplicate activity id '{activity_id}'")

        teacher_id = str(_require(raw, "teacher", f"activity {activity_id}"))
        group_id = str(_require(raw, "group", f"activity {activity_id}"))
        if teacher_id not in people:
            raise SchemaError(
                f"activity '{activity_id}' names teacher '{teacher_id}', "
                "which is not in people"
            )
        if group_id not in groups:
            raise SchemaError(
                f"activity '{activity_id}' names group '{group_id}', "
                "which is not in groups"
            )

        # Duration in periods or in minutes; minutes is friendlier for an
        # administrator and exact, because the atom divides both.
        if "duration_minutes" in raw:
            minutes = int(raw["duration_minutes"])
            if minutes % grid.atom_minutes:
                raise SchemaError(
                    f"activity '{activity_id}' lasts {minutes} minutes, which is "
                    f"not a whole number of {grid.atom_minutes}-minute atoms"
                )
            duration_atoms = minutes // grid.atom_minutes
        else:
            periods = int(raw.get("duration_periods", 1))
            period_atoms = (
                int(_require(grid_spec, "period_minutes", "grid")) // grid.atom_minutes
            )
            duration_atoms = periods * period_atoms
            minutes = duration_atoms * grid.atom_minutes

        if duration_atoms <= 0:
            raise SchemaError(f"activity '{activity_id}' has a non-positive duration")
        if duration_atoms > grid.atoms_per_day:
            raise SchemaError(
                f"activity '{activity_id}' lasts {minutes} minutes, longer than "
                "the whole teaching day"
            )

        required_kind = raw.get("room_kind")
        if required_kind is not None:
            required_kind = str(required_kind)
            if required_kind not in room_kinds:
                raise SchemaError(
                    f"activity '{activity_id}' needs a room of kind "
                    f"'{required_kind}', and no room has that kind"
                )

        sessions = int(raw.get("sessions", 1))
        if sessions <= 0:
            raise SchemaError(f"activity '{activity_id}' has {sessions} sessions")

        # min_days is validated against BOTH bounds, because either way round
        # produces a cost that can never be paid: more days than the week has,
        # or more days than the subject has sessions, charges 5 points for ever
        # and makes the reported soft cost impossible to interpret.
        min_days = int(raw.get("min_days", 1))
        if min_days < 1:
            raise SchemaError(
                f"activity '{activity_id}': min_days is {min_days}, but a "
                "subject cannot be spread over fewer than one day"
            )
        if min_days > len(days):
            raise SchemaError(
                f"activity '{activity_id}': min_days is {min_days}, but the week "
                f"has only {len(days)} days, so the requirement can never be met"
            )
        if min_days > sessions:
            raise SchemaError(
                f"activity '{activity_id}': min_days is {min_days}, but the "
                f"subject has only {sessions} session(s) a week, so it cannot "
                "reach that many distinct days"
            )

        activity = Activity(
            id=activity_id,
            subject=str(raw.get("subject", activity_id)),
            teacher_id=teacher_id,
            group_id=group_id,
            sessions=sessions,
            duration_atoms=duration_atoms,
            duration_minutes=minutes,
            room_kind=required_kind,
            min_days=min_days,
        )
        activities[activity_id] = activity

        allowed = _open_starts(layout, duration_atoms)
        for n in range(sessions):
            event_id = f"{activity_id}#{n}"
            events[event_id] = Event(
                id=event_id,
                name=f"{activity.subject} ({groups[group_id].name}) session {n + 1}",
                duration_atoms=duration_atoms,
                resource_ids=[teacher_id, group_id],
                allowed_atoms=set(allowed),
                needs_room=True,
                min_capacity=0,
                expected_attendance=groups[group_id].size,
                room_kind=required_kind,
            )
            activity.session_event_ids.append(event_id)
            activity_of_event[event_id] = activity_id
            constraint_subject_of_event[event_id] = teacher_id
            baseline_atoms[event_id] = frozenset(allowed)

    # --- fixed blocks: pinned, and a named room is just another attendee ---
    fixed_blocks: dict[str, FixedBlock] = {}
    for raw in data.get("fixed_blocks", []):
        block_id = str(_require(raw, "id", "a fixed block"))
        if block_id in fixed_blocks:
            raise SchemaError(f"duplicate fixed block id '{block_id}'")

        day_name = str(_require(raw, "day", f"fixed block {block_id}"))
        resolved = resolve_day_name(day_name, day_index)
        if resolved is None:
            clashes = day_candidates(day_name, day_index)
            raise SchemaError(
                f"fixed block '{block_id}' is on day '{day_name}', which "
                + (f"could mean {' or '.join(clashes)}; name it exactly"
                   if len(clashes) > 1 else
                   f"is not one of {sorted(day_index)}")
            )
        day = resolved

        if "periods" in raw:
            periods = sorted(int(p) for p in raw["periods"])
        else:
            periods = [int(_require(raw, "period", f"fixed block {block_id}"))]
        if periods != list(range(periods[0], periods[0] + len(periods))):
            raise SchemaError(
                f"fixed block '{block_id}' covers periods {periods}, "
                "which are not consecutive"
            )

        # 1-based in the schema
        first = periods[0] - 1
        available = layout.period_starts[day]
        if not 0 <= first < len(available) or first + len(periods) > len(available):
            raise SchemaError(
                f"fixed block '{block_id}' covers periods {periods}, but "
                f"{day_name} has only {len(available)}"
            )

        start_atom = available[first]
        last_start = available[first + len(periods) - 1]
        period_atoms = available[1] - available[0] if len(available) > 1 else 1
        duration_atoms = last_start - start_atom + period_atoms

        block_resources: list[str] = []
        for key in ("groups", "people"):
            for member in raw.get(key, []):
                member = str(member)
                if member not in resources:
                    raise SchemaError(
                        f"fixed block '{block_id}' names '{member}', "
                        "which is not a known person, group or room"
                    )
                block_resources.append(member)

        room_id = raw.get("room")
        needs_room = True
        if room_id is not None:
            room_id = str(room_id)
            if room_id not in rooms:
                raise SchemaError(
                    f"fixed block '{block_id}' names room '{room_id}', "
                    "which is not in rooms"
                )
            # The room joins the resource list, so no matching is needed at all.
            block_resources.append(room_id)
            needs_room = False

        event_id = f"fixed:{block_id}"
        events[event_id] = Event(
            id=event_id,
            name=str(raw.get("name", block_id)),
            duration_atoms=duration_atoms,
            resource_ids=block_resources,
            allowed_atoms={start_atom},
            pinned_atom=start_atom,
            needs_room=needs_room,
            min_capacity=0,
            expected_attendance=0,
        )
        baseline_atoms[event_id] = frozenset({start_atom})
        fixed_blocks[block_id] = FixedBlock(
            id=block_id,
            name=str(raw.get("name", block_id)),
            day=day,
            first_period=first,
            duration_atoms=duration_atoms,
            resource_ids=block_resources,
            event_id=event_id,
        )

    # --- constraints: narrow the affected activities, and keep the statement ---
    constraints: list[RelaxableConstraint] = []
    for raw in data.get("constraints", []):
        constraint_id = str(_require(raw, "id", "a constraint"))
        constraint_kind = str(raw.get("kind", "unavailable"))
        if constraint_kind != "unavailable":
            raise SchemaError(
                f"constraint '{constraint_id}' has kind '{constraint_kind}'; "
                "only 'unavailable' is supported so far"
            )

        person_id = str(_require(raw, "person", f"constraint {constraint_id}"))
        if person_id not in people:
            raise SchemaError(
                f"constraint '{constraint_id}' names person '{person_id}', "
                "which is not in people"
            )

        forbidden: set[int] = set()
        for day_name in raw.get("days", []):
            resolved = resolve_day_name(str(day_name), day_index)
            if resolved is None:
                clashes = day_candidates(str(day_name), day_index)
                raise SchemaError(
                    f"constraint '{constraint_id}' names day '{day_name}', which "
                    + (f"could mean {' or '.join(clashes)}; name it exactly"
                       if len(clashes) > 1 else
                       f"is not one of {sorted(day_index)}")
                )
            forbidden.update(grid.day_atoms(resolved))
        for period in raw.get("periods", []):
            for day in range(grid.days):
                starts = layout.period_starts[day]
                if 0 <= int(period) - 1 < len(starts):
                    forbidden.add(starts[int(period) - 1])

        forbidden -= layout.closed_atoms
        if not forbidden:
            raise SchemaError(
                f"constraint '{constraint_id}' forbids nothing — "
                "check its days and periods"
            )

        described = raw.get("stated") or (
            f"{people[person_id].name} is unavailable "
            f"{', '.join(str(d) for d in raw.get('days', [])) or 'at the listed periods'}"
        )
        constraints.append(
            RelaxableConstraint(
                id=constraint_id,
                kind="unavailability",
                # course_id is RelaxableConstraint's field name, inherited from the
                # ITC vocabulary; here it carries the person the request belongs to,
                # which is what an explanation needs to name.
                course_id=person_id,
                description=str(described),
                forbidden_atoms=frozenset(forbidden),
            )
        )

        # Hard requests narrow the domain now. Soft ones are carried but not
        # applied, because a weight needs a soft-cost term that does not exist yet.
        if str(raw.get("strength", "hard")) == "hard":
            for activity in activities.values():
                if activity.teacher_id != person_id:
                    continue
                for event_id in activity.session_event_ids:
                    event = events[event_id]
                    if event.allowed_atoms is not None:
                        event.allowed_atoms -= forbidden

    problem = Problem(grid=grid, resources=resources, events=events)

    # --- the soft-cost protocol (see InstitutionInstance) ------------------
    # Built here rather than as a property so it is a plain dict with the same
    # cost as ITC's: SoftState indexes course_of_event once per move, tens of
    # millions of times per solve, and a recomputed property there would be a
    # repeat of the Step 4.2 bug -- a set-building call inside a hot loop.
    courses: dict[str, ItcCourse] = {
        activity_id: ItcCourse(
            id=activity_id,
            teacher_id=activity.teacher_id,
            num_lectures=activity.sessions,
            min_working_days=activity.min_days,
            # Headcount comes from the GROUP, because a group attends together:
            # that is exactly the number needing a seat. Phase 2 learned this
            # the other way round -- a capacity-blind matcher put 42 children in
            # a 30-seat lab -- so getting the number from the cohort rather than
            # the subject is the whole point.
            num_students=groups[activity.group_id].size,
            lecture_event_ids=list(activity.session_event_ids),
        )
        for activity_id, activity in activities.items()
    }
    curricula: dict[str, list[str]] = {
        group_id: [
            activity_id
            for activity_id, activity in activities.items()
            if activity.group_id == group_id
        ]
        for group_id in groups
    }

    return InstitutionInstance(
        name=name,
        kind=kind,
        problem=problem,
        days=days,
        breaks=breaks,
        people=people,
        rooms=rooms,
        groups=groups,
        activities=activities,
        fixed_blocks=fixed_blocks,
        activity_of_event=activity_of_event,
        courses=courses,
        curricula=curricula,
        # The SAME mapping under ITC's name. Fixed blocks are absent from
        # activity_of_event already, so they stay absent here, which is what
        # keeps assembly out of the soft cost.
        course_of_event=dict(activity_of_event),
        constraint_subject_of_event=constraint_subject_of_event,
        baseline_atoms=baseline_atoms,
        closed_atoms=layout.closed_atoms,
        period_starts=layout.period_starts,
        constraints=constraints,
    )

def add_person(
    instance: InstitutionInstance,
    person_id: str,
    name: str,
    roles,
    *,
    group_id: str | None = None,
) -> InstitutionInstance:
    """
    Add somebody to an institution that already exists, for registration.

    WHY THIS NEEDS NO REBUILD, which is the part that looks like a missing step.
    A student is not a resource on any event; their COHORT is, and `events_for`
    resolves a student's week through `group_id` rather than by finding their id
    on a lecture. So a student becomes fully visible the moment they are in
    `people` with a group, without touching the Problem, the atom grid or any
    derived index.

    A teacher added this way attaches to no events and correctly sees an empty
    week until an admin assigns them activities. That is the honest state of
    affairs, not a bug to paper over: how many sessions a subject gets, in which
    class, for how long, is the admin's decision and cannot be inferred from a
    teacher saying what they teach.

    WHAT THIS DELIBERATELY DOES NOT DO: change any cohort's size. A class of 42
    is a class of 42 whether three children have registered or all of them, and
    room capacity must be costed against the real cohort. Quietly resizing a
    group to the number of sign-ups would shrink the problem and make a too-small
    room look adequate.

    Mutates in place and returns the same instance, because every caller holds a
    long-lived tenant rather than threading a new value through.
    """
    if person_id in instance.people:
        raise SchemaError(f"{person_id!r} is already a member of {instance.name}")
    if group_id is not None and group_id not in instance.groups:
        raise SchemaError(
            f"{instance.name} has no group {group_id!r}; "
            f"it has {sorted(instance.groups)}"
        )

    instance.people[person_id] = Person(
        id=person_id,
        name=name,
        roles=frozenset(roles),
        group_id=group_id,
    )
    return instance