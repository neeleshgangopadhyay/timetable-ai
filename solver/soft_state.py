"""
Incremental soft-cost evaluation.

WHY THIS FILE EXISTS. Simulated annealing needs to evaluate millions of
candidate moves. Recomputing soft cost from scratch costs O(lectures) each
time — on comp07 that is 434 lectures per move, and a million moves becomes
half a billion operations. Incremental evaluation reduces one move to O(1) for
three of the four cost components and O(curricula per course) for the fourth,
which is what makes the search budget usable at all.

THE DESIGN DECISION THAT MATTERS MOST. The classic bug in incremental search is
drift: the delta function and the apply function are written separately, they
disagree about some edge case, and the search spends an hour optimising a
number that is not the real cost. Nothing fails loudly; the output is simply
worse than it should be, for reasons that are very hard to find.

So there is no separate delta function here. `relocate` applies the move and
returns the resulting change. To evaluate a move without committing it, apply
it and then apply its inverse — relocation is its own inverse, so the undo path
cannot disagree with the do path. The cost is roughly 1.5x the work of a
hand-written delta; the benefit is that delta and state cannot diverge, and
`test_annealing.py` pins that against a full recompute.

WHAT EACH COMPONENT NEEDS IN ORDER TO BE INCREMENTAL:

  room_capacity   nothing — the penalty is per lecture, so only the moved
                  lecture's own term changes.
  min_working_days a per-course count of lectures per day. The penalty depends
                  on how many distinct days are non-empty, so a day only
                  matters when its count crosses zero.
  room_stability  a per-course count of lectures per room. Same reasoning:
                  the distinct-room count changes only on a zero crossing.
  compactness     a per-curriculum count of lectures per atom. A lecture is
                  isolated when neither adjacent period on its day is occupied,
                  so flipping one atom's occupancy can only change the isolation
                  of that atom and its two neighbours. Six atoms per move,
                  per curriculum the course belongs to.
"""

from __future__ import annotations

from core.itc import ItcInstance
from core.itc_cost import (
    period_neighbours,
    W_CURRICULUM_COMPACTNESS,
    W_MIN_WORKING_DAYS,
    W_ROOM_CAPACITY,
    W_ROOM_STABILITY,
    SoftCost,
)
from core.model import Assignment, Placement


class SoftState:
    """
    An assignment plus the bookkeeping needed to score changes to it cheaply.

    Mirrors core/itc_cost.py exactly, including its partial-assignment
    semantics: only placed lectures are scored, and a course with no placed
    lectures contributes nothing. Any divergence from that module is a bug,
    which is why the test suite compares the two directly.
    """

    def __init__(self, instance: ItcInstance, assignment: Assignment) -> None:
        self.instance = instance
        self.grid = instance.problem.grid
        self.placement: dict[str, Placement] = dict(assignment)

        # course_id -> the curricula it belongs to. Built once; the compactness
        # update needs it on every move.
        self.curricula_of_course: dict[str, list[str]] = {}
        for curriculum_id, course_ids in instance.curricula.items():
            for course_id in course_ids:
                if course_id in instance.courses:
                    self.curricula_of_course.setdefault(course_id, []).append(
                        curriculum_id
                    )

        self.day_count: dict[str, dict[int, int]] = {
            cid: {} for cid in instance.courses
        }
        self.room_count: dict[str, dict[str, int]] = {
            cid: {} for cid in instance.courses
        }
        self.atom_count: dict[str, dict[int, int]] = {
            cur: {} for cur in instance.curricula
        }

        self.capacity = 0
        self.min_days = 0
        self.compactness = 0
        self.stability = 0

        # Period adjacency, precomputed once. _is_isolated runs inside the
        # annealing hot loop -- tens of millions of calls -- so this is a dict
        # lookup there, not a recomputation. Deriving it per call would repeat
        # the Step 4.2 bug exactly: a set-building function inside a hot loop.
        self.neighbours = period_neighbours(instance)

        self._build()

    # --- construction ------------------------------------------------------

    def _build(self) -> None:
        instance = self.instance
        for event_id, placement in self.placement.items():
            course_id = instance.course_of_event.get(event_id)
            if course_id is None:
                # An event belonging to no cost unit: a native institution's
                # fixed block (assembly, games, a staff meeting). Not a subject
                # being taught, so it has no spread requirement, no room-stability
                # preference, and it occupies a named room by definition rather
                # than competing for seats. It still occupies resources -- that is
                # a HARD constraint and lives in the validator -- but it carries
                # no soft cost. NO-OP FOR ITC, where every event is a lecture and
                # course_of_event is total.
                continue
            day, _ = self.grid.day_period(placement.start_atom)

            self.day_count[course_id][day] = (
                self.day_count[course_id].get(day, 0) + 1
            )
            if placement.room_id is not None:
                self.room_count[course_id][placement.room_id] = (
                    self.room_count[course_id].get(placement.room_id, 0) + 1
                )
            for curriculum_id in self.curricula_of_course.get(course_id, ()):
                atom = placement.start_atom
                self.atom_count[curriculum_id][atom] = (
                    self.atom_count[curriculum_id].get(atom, 0) + 1
                )

        self.capacity = self._full_capacity()
        self.min_days = sum(
            self._course_min_days(cid) for cid in instance.courses
        )
        self.stability = sum(
            self._course_stability(cid) for cid in instance.courses
        )
        self.compactness = sum(
            self._curriculum_compactness(cur) for cur in instance.curricula
        )

    def _full_capacity(self) -> int:
        cost = 0
        for event_id, placement in self.placement.items():
            cost += self._lecture_capacity(event_id, placement.room_id)
        return cost

    def _lecture_capacity(self, event_id: str, room_id: str | None) -> int:
        if room_id is None:
            return 0
        course_id = self.instance.course_of_event.get(event_id)
        if course_id is None:
            # See _build: an event with no cost unit carries no soft cost. This
            # is the THIRD site that had to be guarded, after _build and
            # relocate, and the one a systematic grep found rather than a
            # crash -- the lesson being that a lookup pattern has to be swept
            # for across the whole module, not patched where it happens to blow
            # up first.
            return 0
        course = self.instance.courses[course_id]
        room = self.instance.problem.resources[room_id]
        return max(0, course.num_students - room.capacity) * W_ROOM_CAPACITY

    def _course_min_days(self, course_id: str) -> int:
        counts = self.day_count[course_id]
        if not counts:
            return 0          # nothing placed: not scored, per the cost module
        course = self.instance.courses[course_id]
        return max(0, course.min_working_days - len(counts)) * W_MIN_WORKING_DAYS

    def _course_stability(self, course_id: str) -> int:
        counts = self.room_count[course_id]
        if not counts:
            return 0
        return (len(counts) - 1) * W_ROOM_STABILITY

    def _is_isolated(self, curriculum_id: str, atom: int) -> bool:
        """
        No lecture of this curriculum in the adjacent period on the same day.

        The day-boundary guard matters: the atom index is flat across the week,
        so atom-1 at period 0 is the last period of the previous day, which is
        not adjacent in any sense a student would recognise.
        """
        counts = self.atom_count[curriculum_id]
        # Adjacency in PERIOD space, not atom space. In a school one period is
        # several atoms wide, so atom +/- 1 lands mid-period where no lecture can
        # ever start -- which made every lecture read as isolated and the whole
        # component unreachable by annealing. See period_neighbours().
        before_atom, after_atom = self.neighbours.get(atom, (None, None))
        before = before_atom is not None and counts.get(before_atom, 0) > 0
        after = after_atom is not None and counts.get(after_atom, 0) > 0
        return not before and not after

    def _curriculum_compactness(self, curriculum_id: str) -> int:
        counts = self.atom_count[curriculum_id]
        isolated = sum(
            1 for atom, n in counts.items()
            if n > 0 and self._is_isolated(curriculum_id, atom)
        )
        return isolated * W_CURRICULUM_COMPACTNESS

    # --- the one mutating operation ---------------------------------------

    def relocate(self, event_id: str, new_atom: int, new_room: str | None) -> int:
        """
        Move one lecture and return the change in total soft cost.

        Its own inverse: calling it again with the previous atom and room
        restores both the assignment and every counter exactly. That is what
        lets simulated annealing evaluate a move by performing it and undo a
        rejected one without a second code path.
        """
        old = self.placement[event_id]
        if old.start_atom == new_atom and old.room_id == new_room:
            return 0

        instance = self.instance
        course_id = instance.course_of_event.get(event_id)
        if course_id is None:
            # See _build. Such an event carries no soft cost, so the placement
            # still moves but no counter changes and the delta is zero. Writing
            # the placement is what keeps relocate its own inverse even here: an
            # early return that skipped it would leave self.placement disagreeing
            # with the assignment the solver thinks it has.
            #
            # In practice this is unreachable, because every event without a cost
            # unit is a fixed block and a fixed block is pinned to one atom, so no
            # move can be generated for it -- asserted by
            # test_annealing_never_generates_a_move_for_a_pinned_fixed_block.
            # Correct here anyway: "unreachable" is a claim with a shelf life.
            self.placement[event_id] = Placement(
                start_atom=new_atom, room_id=new_room
            )
            return 0
        old_day, _ = self.grid.day_period(old.start_atom)
        new_day, _ = self.grid.day_period(new_atom)

        before = self.total

        # --- capacity: purely local to this lecture ---
        self.capacity -= self._lecture_capacity(event_id, old.room_id)
        self.capacity += self._lecture_capacity(event_id, new_room)

        # --- min working days: only via the per-day zero crossings ---
        if old_day != new_day:
            self.min_days -= self._course_min_days(course_id)
            counts = self.day_count[course_id]
            counts[old_day] -= 1
            if counts[old_day] == 0:
                del counts[old_day]
            counts[new_day] = counts.get(new_day, 0) + 1
            self.min_days += self._course_min_days(course_id)

        # --- room stability: only via the per-room zero crossings ---
        if old.room_id != new_room:
            self.stability -= self._course_stability(course_id)
            counts = self.room_count[course_id]
            if old.room_id is not None:
                counts[old.room_id] -= 1
                if counts[old.room_id] == 0:
                    del counts[old.room_id]
            if new_room is not None:
                counts[new_room] = counts.get(new_room, 0) + 1
            self.stability += self._course_stability(course_id)

        # --- compactness: six atoms per curriculum, at most ---
        if old.start_atom != new_atom:
            for curriculum_id in self.curricula_of_course.get(course_id, ()):
                touched = self._touched_atoms(old.start_atom, new_atom)
                counts = self.atom_count[curriculum_id]

                local_before = sum(
                    1 for atom in touched
                    if counts.get(atom, 0) > 0
                    and self._is_isolated(curriculum_id, atom)
                )

                counts[old.start_atom] -= 1
                if counts[old.start_atom] == 0:
                    del counts[old.start_atom]
                counts[new_atom] = counts.get(new_atom, 0) + 1

                local_after = sum(
                    1 for atom in touched
                    if counts.get(atom, 0) > 0
                    and self._is_isolated(curriculum_id, atom)
                )
                self.compactness += (
                    local_after - local_before
                ) * W_CURRICULUM_COMPACTNESS

        self.placement[event_id] = Placement(start_atom=new_atom, room_id=new_room)
        return self.total - before

    def _touched_atoms(self, old_atom: int, new_atom: int) -> list[int]:
        """
        Atoms whose isolation can change when occupancy flips at old or new.

        Isolation of an atom depends on itself and its two PERIOD neighbours.
        Only old_atom and new_atom change occupancy, so only their own
        neighbourhoods can change verdict — six atoms, clipped to the day.

        The neighbours come from period_neighbours() rather than being computed
        as centre +/- 1. Getting this wrong does not merely miscount: it makes the
        incremental delta examine atoms that cannot change while missing the ones
        that can, so the maintained total silently drifts from the real cost and
        the search optimises a number that is not the objective. Caught by
        test_the_incremental_cost_still_equals_a_full_recompute_on_a_school,
        which is precisely the drift Phase 4 built that assertion to detect.
        """
        atoms: set[int] = set()
        for centre in (old_atom, new_atom):
            atoms.add(centre)
            before, after = self.neighbours.get(centre, (None, None))
            if before is not None:
                atoms.add(before)
            if after is not None:
                atoms.add(after)
        return sorted(atoms)

    # --- views -------------------------------------------------------------

    @property
    def total(self) -> int:
        return self.capacity + self.min_days + self.compactness + self.stability

    def as_soft_cost(self) -> SoftCost:
        return SoftCost(
            room_capacity=self.capacity,
            min_working_days=self.min_days,
            curriculum_compactness=self.compactness,
            room_stability=self.stability,
        )

    def assignment(self) -> Assignment:
        return dict(self.placement)