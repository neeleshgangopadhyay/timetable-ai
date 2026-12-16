"""
Turning atom sets into runs, and runs into sentences — plus subsumption.

Three jobs, all on the same idea: a constraint is stored as a flat set of atom
indices, because that is what the solver wants, but nothing else in the system
wants it that way. A person thinks in runs ("Friday periods 5 to 8"), a
conflict explanation reads better with runs, and two overlapping requests from
the same person are *one* request that happens to have been typed twice.

WHY THIS MATTERS FOR THE CONFLICT EXPLANATION, which is the real motivation.
Phase 6 established that a minimal conflict is only useful if every member is
something a human can act on. If a teacher writes "I can't do Fridays" and then
"I can't do Friday afternoons", the second is entirely contained in the first.
Keep both and the conflict names two requests where there is one — the
administrator renegotiates the wrong one, finds it changes nothing, and stops
trusting the tool. Phase 6's granularity finding was the same lesson one level
up: the unit a constraint is modelled in should be the unit a human negotiates
in, and two constraints covering the same ground are not two units.

NOTE ON "INTERVALS". These are runs over a flat atom index, so a run never
crosses a day boundary by construction — day d owns atoms
[d*atoms_per_day, (d+1)*atoms_per_day). That is a property of the flat index
chosen in Phase 1, not something enforced here, and it is why the sweep needs
no special day handling.
"""

from __future__ import annotations

from dataclasses import dataclass

from core.constraints import RelaxableConstraint
from core.model import TimeGrid


def merge_runs(atoms: set[int] | frozenset[int]) -> list[tuple[int, int]]:
    """
    Collapse a set of atoms into inclusive (start, end) runs.

    Sort, then sweep: extend the current run while the next atom is adjacent,
    otherwise close it and start another. O(n log n) for the sort and O(n) for
    the sweep, which is the whole cost — building this from an interval tree or
    a union-find would be more machinery for the same answer, because the input
    is a set of points rather than a set of overlapping ranges.
    """
    if not atoms:
        return []

    ordered = sorted(atoms)
    runs: list[tuple[int, int]] = []
    start = previous = ordered[0]

    for atom in ordered[1:]:
        if atom == previous + 1:
            previous = atom
            continue
        runs.append((start, previous))
        start = previous = atom

    runs.append((start, previous))
    return runs


def period_of_atom(
    atom: int, grid: TimeGrid, period_starts: dict[int, list[int]]
) -> int | None:
    """
    Which 1-based period an atom belongs to, or None if it is a closed atom.

    A period is several atoms once the grid is finer than the period (the
    native schema makes the atom gcd(period, breaks)), so an atom in the middle
    of a double period still belongs to that period. Break atoms and the tail of
    a short day belong to no period at all, which is exactly what None means.
    """
    day, _ = grid.day_period(atom)
    starts = period_starts.get(day)
    if not starts:
        return None

    # The period whose start is the greatest one not after this atom.
    chosen: int | None = None
    for index, start in enumerate(starts):
        if start <= atom:
            chosen = index
        else:
            break
    if chosen is None:
        return None

    # Guard against atoms past the last period's span: the next period's start
    # (or the day's end) bounds it.
    period_atoms = starts[1] - starts[0] if len(starts) > 1 else grid.atoms_per_day
    if atom >= starts[chosen] + period_atoms:
        return None

    return chosen + 1


@dataclass(frozen=True)
class DayRun:
    """A contiguous stretch of periods on one day, 1-based and inclusive."""

    day: int
    first_period: int
    last_period: int

    @property
    def is_single(self) -> bool:
        return self.first_period == self.last_period


def to_day_runs(
    atoms: set[int] | frozenset[int],
    grid: TimeGrid,
    period_starts: dict[int, list[int]],
) -> list[DayRun]:
    """
    Atoms -> per-day runs of period numbers, closed atoms ignored.

    Done in period space rather than atom space on purpose: two periods either
    side of lunch are adjacent to a human but NOT adjacent as atoms, because
    the break atoms sit between them. Merging in atom space would therefore
    report "periods 5" and "periods 6" as separate runs across every lunch
    break in the week, which is both wrong-looking and longer.
    """
    by_day: dict[int, set[int]] = {}
    for atom in atoms:
        period = period_of_atom(atom, grid, period_starts)
        if period is None:
            continue
        day, _ = grid.day_period(atom)
        by_day.setdefault(day, set()).add(period)

    runs: list[DayRun] = []
    for day in sorted(by_day):
        for first, last in merge_runs(by_day[day]):
            runs.append(DayRun(day=day, first_period=first, last_period=last))
    return runs


def describe_atoms(
    atoms: set[int] | frozenset[int],
    grid: TimeGrid,
    period_starts: dict[int, list[int]],
    day_names: list[str] | None = None,
    full_day_periods: dict[int, int] | None = None,
) -> str:
    """
    A human sentence for a set of atoms: "Mon periods 1-2, Fri all day".

    `full_day_periods` maps a day to how many periods it has, so a run covering
    all of them can be rendered as "all day" rather than "periods 1-8". That
    phrasing matters more than it looks: "Dr Sharma cannot teach Friday all
    day" is a sentence an administrator can act on, and "Friday periods 1-8" is
    one they have to decode first.
    """
    runs = to_day_runs(atoms, grid, period_starts)
    if not runs:
        return "no teaching time"

    def day_label(day: int) -> str:
        if day_names and 0 <= day < len(day_names):
            return day_names[day]
        return f"day {day}"

    parts: list[str] = []
    for run in runs:
        total = (full_day_periods or {}).get(run.day)
        if total is not None and run.first_period == 1 and run.last_period == total:
            parts.append(f"{day_label(run.day)} all day")
        elif run.is_single:
            parts.append(f"{day_label(run.day)} period {run.first_period}")
        else:
            parts.append(
                f"{day_label(run.day)} periods {run.first_period}-{run.last_period}"
            )
    return ", ".join(parts)


@dataclass(frozen=True)
class Coalesced:
    """
    The result of folding overlapping requests together.

    `absorbed` records what disappeared into what, because an administrator who
    typed two requests and sees one must be able to find out why — silently
    dropping half of someone's stated availability is worse than keeping a
    redundant constraint.
    """

    constraints: tuple[RelaxableConstraint, ...]
    absorbed: tuple[tuple[str, str], ...]      # (dropped id, surviving id)

    @property
    def changed(self) -> bool:
        return bool(self.absorbed)


def coalesce_constraints(
    constraints: list[RelaxableConstraint],
) -> Coalesced:
    """
    Merge requests that cover the same ground, per subject.

    Two constraints are folded when they belong to the same `course_id` (the
    person or course the request is about) and their atom sets overlap or touch.
    The survivor carries the union.

    SUBSUMPTION IS THE COMMON CASE and the one that matters: "I can't do
    Fridays" plus "I can't do Friday afternoons" is one request typed twice. Left
    alone, a minimal conflict would list both, and dropping either would appear
    to change nothing — which makes the explanation look broken.

    Constraints for DIFFERENT subjects are never merged even when their atoms
    coincide, because two teachers both unavailable on Friday are two separate
    things to renegotiate with two separate people.

    Processing is largest-first so a dominating request absorbs the small ones
    rather than being grown by them one at a time. The loop is O(k^2) in the
    number of constraints for one subject, which is fine: k is the number of
    requests one person submitted, so single digits.
    """
    by_subject: dict[str, list[RelaxableConstraint]] = {}
    for constraint in constraints:
        by_subject.setdefault(constraint.course_id, []).append(constraint)

    survivors: list[RelaxableConstraint] = []
    absorbed: list[tuple[str, str]] = []

    for subject in sorted(by_subject):
        group = sorted(
            by_subject[subject],
            key=lambda c: (-len(c.forbidden_atoms), c.id),
        )
        kept: list[RelaxableConstraint] = []

        for candidate in group:
            merged_into: RelaxableConstraint | None = None

            for index, existing in enumerate(kept):
                if not _touches(existing.forbidden_atoms, candidate.forbidden_atoms):
                    continue
                union = existing.forbidden_atoms | candidate.forbidden_atoms
                description = existing.description
                if not candidate.forbidden_atoms <= existing.forbidden_atoms:
                    # A genuine extension rather than a pure subset, so the
                    # surviving wording has to admit it covers more now.
                    description = f"{existing.description}; {candidate.description}"
                kept[index] = RelaxableConstraint(
                    id=existing.id,
                    kind=existing.kind,
                    description=description,
                    course_id=existing.course_id,
                    forbidden_atoms=frozenset(union),
                )
                merged_into = kept[index]
                break

            if merged_into is None:
                kept.append(candidate)
            else:
                absorbed.append((candidate.id, merged_into.id))

        survivors.extend(kept)

    survivors.sort(key=lambda c: c.id)
    return Coalesced(constraints=tuple(survivors), absorbed=tuple(absorbed))


def _touches(left: frozenset[int], right: frozenset[int]) -> bool:
    """
    Overlapping or adjacent.

    Adjacency counts, not just intersection: "periods 1-3" and "periods 4-5" are
    one stretch of unavailability to a human even though the sets are disjoint.
    Testing it on the extremes rather than the full product keeps this O(n) —
    and the intersection check comes first because it is the cheap common case.
    """
    if left & right:
        return True
    if not left or not right:
        return False
    return (
        min(right) - max(left) == 1
        or min(left) - max(right) == 1
    )