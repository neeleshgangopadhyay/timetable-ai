"""
Relaxable constraints, made explicit so they can be named, dropped and blamed.

WHY THIS EXISTS. Up to Phase 5 a constraint was invisible: the ITC parser folded
every unavailability line into an event's `allowed_atoms` and the original
statement was gone. That is fine for solving and useless for explaining. You
cannot tell an administrator "Dr. Sharma's Monday-morning block is the problem"
if all you have left is a narrowed integer set.

So a constraint becomes an object with an id, a human-readable description, and
a definition of what it forbids. The problem is then *reconstructed* from a
chosen subset of them, which is exactly the operation a minimal-conflict search
needs: "is this still impossible if I drop that one?"

TWO KINDS OF CONSTRAINT, AND ONLY ONE IS RELAXABLE.

  Structural — a teacher cannot be in two rooms at once; a course needs N
  distinct periods; a period holds at most |rooms| lectures. These come from
  the shape of the institution and are not negotiable. They stay in the
  Problem, and they form the background of every feasibility question.

  Relaxable — someone said they are unavailable at a particular time, or an
  event is pinned to a fixed slot. These are requests. They can be renegotiated
  by a human, which is the entire point of explaining a conflict: a diagnosis
  nobody can act on is not a diagnosis.

So the conflict search only ever searches the relaxable set. If a problem is
infeasible with *none* of them active, the answer is not "relax a constraint" —
it is "your institution does not have enough room-periods", which is a
different conversation and is reported as such.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from core.itc import ItcInstance
from core.model import Problem


@dataclass(frozen=True)
class RelaxableConstraint:
    """
    One negotiable requirement, in a form both a solver and a person can read.

    `description` is not decoration. It is what Phase 7b's explanation layer
    renders, and what makes the difference between a conflict report naming
    {c17, c43} and one naming three courses that all want the lab on Monday.
    """

    id: str
    kind: str                     # "unavailability" | "pinned"
    description: str
    course_id: str
    forbidden_atoms: frozenset[int]

    # HARD REFUSES, SOFT PREFERS -- and until this field existed the difference
    # was reported to the teacher and then thrown away. A preference was stored
    # with the same forbidden_atoms as a refusal, described as "cannot teach",
    # and enforced absolutely; the only trace of its softness was the word in
    # the reply. Found on the live site: "I would prefer not to teach Monday
    # mornings" blocked Monday mornings outright.
    #
    # Defaults to "hard" so every constraint read from a schema file, and every
    # one built before this field existed, keeps the meaning it already had.
    strength: str = "hard"

    @property
    def is_hard(self) -> bool:
        return self.strength == "hard"

    def __str__(self) -> str:
        return f"{self.id}: {self.description}"


def extract_unavailability(
    instance: ItcInstance, granularity: str = "day"
) -> list[RelaxableConstraint]:
    """
    Recover the relaxable constraints the parser folded into `allowed_atoms`.

    They are reconstructed by difference: whatever a course is NOT allowed is
    what some line forbade.

    GRANULARITY IS A DESIGN DECISION, NOT A DETAIL — and measuring made that
    clear. At "period" granularity each constraint forbids a single slot, which
    is how the ITC file stores them. That turns out to be wrong twice over:

      For people. Nobody says "I cannot do Monday period 3." They say "I cannot
      do Fridays" or "no afternoons." An explanation listing eleven separate
      single-slot bans is technically a minimal conflict and practically
      unreadable.

      For the algorithm. A single forbidden slot barely restricts anything, so
      a conflict needs dozens of them and the minimal subset is never small.
      QuickXplain's advantage is O(|S| log(|C|/|S|)) checks, which only beats
      deletion filtering's |C| when the conflict |S| is small relative to the
      set. Weak constraints destroy exactly that ratio.

    So "day" is the default: one constraint per (course, day), covering every
    slot that course is barred from that day. Strong enough to be a real
    conflict on its own, and phrased the way the person who asked for it would
    phrase it. "period" is kept for fidelity to the source file and for tests
    that need the fine-grained form.
    """
    if granularity not in ("day", "period"):
        raise ValueError(f"granularity must be 'day' or 'period', got {granularity!r}")

    grid = instance.problem.grid
    all_atoms = set(range(grid.total_atoms))
    constraints: list[RelaxableConstraint] = []

    for course_id, course in instance.courses.items():
        if not course.lecture_event_ids:
            continue
        # Every lecture of a course shares the same domain, so one is enough.
        sample = instance.problem.events[course.lecture_event_ids[0]]
        allowed = sample.allowed_atoms
        forbidden = all_atoms if allowed is None else all_atoms - allowed
        if not forbidden:
            continue

        if granularity == "period":
            for atom in sorted(forbidden):
                day, period = grid.day_period(atom)
                constraints.append(
                    RelaxableConstraint(
                        id=f"unavail:{course_id}:{day}:{period}",
                        kind="unavailability",
                        description=(
                            f"{course_id} (taught by {course.teacher_id}) cannot "
                            f"be scheduled on day {day}, period {period}"
                        ),
                        course_id=course_id,
                        forbidden_atoms=frozenset({atom}),
                    )
                )
            continue

        by_day: dict[int, set[int]] = {}
        for atom in forbidden:
            day, _ = grid.day_period(atom)
            by_day.setdefault(day, set()).add(atom)

        for day in sorted(by_day):
            atoms = by_day[day]
            periods = sorted(grid.day_period(a)[1] for a in atoms)
            whole_day = len(atoms) == grid.atoms_per_day
            where = (
                f"all day on day {day}"
                if whole_day
                else f"on day {day}, period{'s' if len(periods) > 1 else ''} "
                + ", ".join(str(p) for p in periods)
            )
            constraints.append(
                RelaxableConstraint(
                    id=f"unavail:{course_id}:{day}",
                    kind="unavailability",
                    description=(
                        f"{course_id} (taught by {course.teacher_id}) cannot be "
                        f"scheduled {where}"
                    ),
                    course_id=course_id,
                    forbidden_atoms=frozenset(atoms),
                )
            )

    return constraints


def problem_with(
    instance: ItcInstance,
    constraints: list[RelaxableConstraint],
    active_ids: frozenset[str] | set[str],
) -> Problem:
    """
    Rebuild the Problem with only the named constraints in force.

    Structural constraints are untouched — they live in the resources and the
    event membership, not in the domains — so this only ever widens or narrows
    `allowed_atoms`. Events are rebuilt rather than mutated, because the
    feasibility oracle asks the same question about many different subsets and
    one shared mutable Problem would leak state between them.

    WORKS FOR BOTH ADAPTERS, and getting that right took a correction. The
    first version rebuilt every domain from "every atom in the week", which is
    exactly right for ITC-2007 — there, any atom is a legal start — and
    silently wrong for the native schema, where a legal start must be a period
    boundary whose whole span avoids breaks and the tail of a short day.
    Rebuilding from all atoms would re-admit starts in the middle of a period
    and on closed break atoms, and the oracle would then report "feasible" for
    timetables that are not. An instance may therefore supply
    `baseline_atoms`: the domain each event has with NO relaxable constraint
    applied. Absent that, every atom is assumed legal, which preserves the ITC
    behaviour exactly.

    The event-to-subject map is likewise read by duck typing, and the name
    matters: a constraint is keyed by WHOSE request it is, which is not always
    the same thing as what the event belongs to. ITC keys both by course, so
    `course_of_event` serves. The native schema keys constraints by PERSON — so
    that an explanation can name a teacher rather than a subject code — while
    its events belong to activities, and joining those two gave a conflict
    search that found nothing and called an impossible week satisfiable. So an
    instance may supply `constraint_subject_of_event`, which is checked first.
    An event in none of these maps (a pinned assembly, say) is governed by no
    relaxable constraint and keeps its baseline untouched.
    """
    grid = instance.problem.grid
    all_atoms = frozenset(range(grid.total_atoms))

    subject_of_event: dict[str, str] = (
        getattr(instance, "constraint_subject_of_event", None)
        or getattr(instance, "course_of_event", None)
        or getattr(instance, "activity_of_event", None)
        or {}
    )
    baselines: dict[str, frozenset[int]] | None = getattr(
        instance, "baseline_atoms", None
    )

    # ONLY HARD CONSTRAINTS NARROW A DOMAIN. A preference that removed atoms
    # would be a refusal wearing a softer word: it could make a week infeasible,
    # and it would appear in a conflict report as a cause the teacher never
    # intended. Preferences are carried on the instance so they can be shown,
    # counted and -- when the soft cost learns to read them -- weighted; they
    # simply never forbid anything.
    forbidden_by_course: dict[str, set[int]] = {}
    for constraint in constraints:
        if constraint.id in active_ids and constraint.is_hard:
            forbidden_by_course.setdefault(constraint.course_id, set()).update(
                constraint.forbidden_atoms
            )

    events = {}
    for event_id, event in instance.problem.events.items():
        baseline = all_atoms if baselines is None else baselines.get(event_id, all_atoms)
        subject_id = subject_of_event.get(event_id)
        forbidden = (
            forbidden_by_course.get(subject_id, set()) if subject_id is not None else set()
        )
        events[event_id] = replace(event, allowed_atoms=set(baseline - forbidden))

    return Problem(
        grid=grid,
        resources=dict(instance.problem.resources),
        events=events,
    )