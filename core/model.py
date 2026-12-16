"""
Core time and resource model.

Design notes (the "why", for when you have to defend this):

1. ATOMS, NOT PERIODS. Time is quantized into the smallest unit the
   institution needs. A 45-minute activity on a 15-minute grid occupies 3
   consecutive atoms. This matters because pre-primary schedules have
   variable-length activities (circle time 15min, free play 45min) that a
   fixed-period model cannot express — and retrofitting variable durations
   onto a fixed-period model means rewriting the solver.

2. RESOURCES UNIFY PEOPLE AND ROOMS. A resource is anything whose time can be
   occupied. This collapses five special cases into one constraint: teacher
   clash, student clash, room clash, the principal who also teaches, and the
   student who is also a lab assistant. One rule: no resource may be in two
   events at once.

3. ATOMS ARE A FLAT INDEX across the whole week, not (day, period) pairs.
   Solvers want to treat a timeslot as a single integer — graph colouring
   colours with integers, domains are sets of integers. Conversion to
   (day, period) is only needed for display and for day-scoped constraints.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TimeGrid:
    """The institution's week, quantized into atoms."""

    days: int = 5
    atoms_per_day: int = 24          # 24 x 15min = a 6-hour teaching day
    atom_minutes: int = 15
    day_start_minute: int = 8 * 60   # 08:00

    @property
    def total_atoms(self) -> int:
        return self.days * self.atoms_per_day

    def atom_index(self, day: int, period: int) -> int:
        """Convert (day, period) to a flat atom index. Both are 0-based."""
        if not 0 <= day < self.days:
            raise ValueError(f"day {day} out of range 0..{self.days - 1}")
        if not 0 <= period < self.atoms_per_day:
            raise ValueError(
                f"period {period} out of range 0..{self.atoms_per_day - 1}"
            )
        return day * self.atoms_per_day + period

    def day_period(self, atom: int) -> tuple[int, int]:
        """Inverse of atom_index."""
        if not 0 <= atom < self.total_atoms:
            raise ValueError(f"atom {atom} out of range 0..{self.total_atoms - 1}")
        return divmod(atom, self.atoms_per_day)

    def same_day(self, atom_a: int, atom_b: int) -> bool:
        return self.day_period(atom_a)[0] == self.day_period(atom_b)[0]

    def clock_time(self, atom: int) -> str:
        """Human-readable start time of an atom, e.g. '09:45'. For display."""
        _, period = self.day_period(atom)
        minute = self.day_start_minute + period * self.atom_minutes
        return f"{minute // 60:02d}:{minute % 60:02d}"

    def day_atoms(self, day: int) -> range:
        """All atom indices belonging to one day."""
        if not 0 <= day < self.days:
            raise ValueError(f"day {day} out of range")
        start = day * self.atoms_per_day
        return range(start, start + self.atoms_per_day)


@dataclass(frozen=True)
class Resource:
    """A person or a room — anything whose time can be occupied."""

    id: str
    name: str
    kind: str = "person"     # "person" | "room"
    capacity: int = 0        # rooms only; 0 for people
    room_kind: str = ""      # rooms only: "classroom" | "lab" | "hall" | ...

    @property
    def is_room(self) -> bool:
        return self.kind == "room"


@dataclass
class Event:
    """
    One thing needing a slot: a lecture, a lab, nap time, an exam.

    resource_ids holds every resource that must be present: the teacher and
    the student group. The room is NOT here — it is chosen per-placement,
    because room assignment is a separate step (bipartite matching).

    min_capacity vs expected_attendance: the first is a hard floor (a chemistry
    practical cannot happen in a room without benches, whatever the headcount);
    the second is how many people turn up, used to prefer rooms that fit when
    overflow is merely penalised rather than forbidden. ITC-2007 treats capacity
    as soft, so it sets min_capacity=0 and expected_attendance=<students>.

    room_kind is the third, independent room requirement: a chemistry practical
    needs a lab whatever its size, and no capacity figure can express that. It
    defaults to None (any room) so instances that do not distinguish room types
    — ITC-2007 among them — are unaffected.
    """

    id: str
    name: str
    duration_atoms: int = 1
    resource_ids: list[str] = field(default_factory=list)
    allowed_atoms: set[int] | None = None   # None = any atom; else the domain
    pinned_atom: int | None = None          # nap/lunch: immovable
    needs_room: bool = True
    min_capacity: int = 0                   # smallest room that will DO (hard)
    expected_attendance: int = 0            # how many actually show up (soft)
    room_kind: str | None = None            # required kind; None = any room

    def occupied_atoms(self, start_atom: int, grid: TimeGrid) -> list[int]:
        """
        The atoms this event covers if it starts at start_atom.

        An event occupies consecutive atoms and may not spill across a day
        boundary — a 3-atom lecture cannot start in the last two atoms of a
        day. We raise rather than silently truncate, because a solver that
        silently produces an invalid placement is far harder to debug than
        one that fails loudly.
        """
        day, period = grid.day_period(start_atom)
        if period + self.duration_atoms > grid.atoms_per_day:
            raise ValueError(
                f"event {self.id} (duration {self.duration_atoms}) starting at "
                f"atom {start_atom} (day {day}, period {period}) would spill "
                f"past the end of the day"
            )
        return list(range(start_atom, start_atom + self.duration_atoms))

    def feasible_starts(self, grid: TimeGrid) -> set[int]:
        """
        Every atom this event could legally start at, ignoring other events.

        This is the event's initial domain for constraint propagation: pinned
        events have a domain of exactly one, and the day-boundary rule prunes
        the tail of each day up front rather than during search.
        """
        if self.pinned_atom is not None:
            return {self.pinned_atom}

        candidates = set()
        for day in range(grid.days):
            last_start = grid.atoms_per_day - self.duration_atoms
            for period in range(last_start + 1):
                candidates.add(grid.atom_index(day, period))

        if self.allowed_atoms is not None:
            candidates &= self.allowed_atoms
        return candidates


@dataclass(frozen=True)
class Placement:
    """Where an event ended up: a start atom, and a room if it needed one."""

    start_atom: int
    room_id: str | None = None


# event_id -> Placement
Assignment = dict[str, Placement]


@dataclass
class Problem:
    """A complete timetabling instance, whatever its source (ITC file or user input)."""

    grid: TimeGrid
    resources: dict[str, Resource] = field(default_factory=dict)
    events: dict[str, Event] = field(default_factory=dict)

    def rooms(self) -> list[Resource]:
        return [r for r in self.resources.values() if r.is_room]

    def people(self) -> list[Resource]:
        return [r for r in self.resources.values() if not r.is_room]

    def occupied_resources(self, event: Event, placement: Placement) -> list[str]:
        """
        Every resource this placement ties up — the event's own resources plus
        the assigned room. Keeping this in one place means the validator and
        every solver agree on what "occupied" means.
        """
        ids = list(event.resource_ids)
        if placement.room_id is not None:
            ids.append(placement.room_id)
        return ids