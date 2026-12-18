"""
Simulated annealing over soft cost, starting from a hard-feasible timetable.

WHERE THIS SITS. Phases 2 and 3 answer "is there a legal timetable?" — and on
18 of the 19 reported ITC-2007 instances, yes, in 0.3 seconds. This phase
answers the question that actually matters to a principal: "is it a *good*
one?" The gap is large and known: comp01 sits at 712 against a published best
of 5, comp11 at 1508 against a published best of 0.

ANNEALING RATHER THAN HILL CLIMBING. Timetabling soft cost is riddled with
local minima — moving one lecture almost always makes something worse before
anything gets better, because the four penalties pull against each other
(spreading a course across days helps MinimumWorkingDays and hurts
CurriculumCompactness). Accepting occasional worsening moves with probability
exp(-delta/T) is what lets the search cross those ridges. The temperature
schedule is the whole algorithm; the moves are the whole art.

HARD FEASIBILITY IS AN INVARIANT, NOT AN OBJECTIVE. Every move is tested
against the resource and room maps before it is applied, so the timetable is
legal at every single step. Published ITC solvers often do the opposite —
search through infeasible space with violations priced into the objective —
and that is genuinely stronger on the hardest instances. It is also a much
larger change, so this phase keeps feasibility invariant and measures what
that buys before deciding whether to relax it. The benchmark says whether the
simpler design was enough.

THREE MOVES, EACH EARNING ITS PLACE:

  relocate     new period and new room. The general move; the only one that
               can fix MinimumWorkingDays, since that needs a different day.
  change_room  same period, different room. Cheap and targeted: on comp11,
               1227 of 1508 points are room capacity, which is a pure room
               problem that never needs a period to move.
  swap         two lectures exchange period and room. The move that works when
               the timetable is dense — relocate fails when every good slot is
               taken, and a swap is the only way to improve a saturated period.

A note on budgets: the 18 solved instances construct in 0.3 seconds against a
60-second competition limit, so this phase has roughly a 200x budget to spend.
It is not time-constrained; it is move-constrained.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field

from core.itc import ItcInstance
from core.itc_cost import SoftCost, soft_cost
from core.model import Assignment, Placement
from solver.soft_state import SoftState


@dataclass
class AnnealStats:
    initial_total: int = 0
    best_total: int = 0
    moves_tried: int = 0
    moves_infeasible: int = 0
    moves_improving: int = 0
    moves_sideways: int = 0
    moves_worsening_accepted: int = 0
    moves_rejected: int = 0
    reheats: int = 0
    epochs: int = 0
    start_temperature: float = 0.0
    end_temperature: float = 0.0
    elapsed_seconds: float = 0.0

    @property
    def improvement(self) -> int:
        return self.initial_total - self.best_total

    @property
    def improvement_percent(self) -> float:
        if self.initial_total == 0:
            return 0.0
        return 100.0 * self.improvement / self.initial_total

    def __str__(self) -> str:
        return (
            f"{self.initial_total} -> {self.best_total} "
            f"({self.improvement_percent:.1f}% better) "
            f"moves={self.moves_tried:,} accepted="
            f"{self.moves_improving + self.moves_sideways + self.moves_worsening_accepted:,} "
            f"infeasible={self.moves_infeasible:,} reheats={self.reheats} "
            f"time={self.elapsed_seconds:.1f}s"
        )


@dataclass
class AnnealResult:
    assignment: Assignment = field(default_factory=dict)
    cost: SoftCost = field(default_factory=SoftCost)
    stats: AnnealStats = field(default_factory=AnnealStats)


class _Feasible:
    """
    The hard-constraint side of a solution: who is busy where.

    Separate from SoftState on purpose. SoftState knows what a timetable costs;
    this knows whether it is legal. Keeping them apart means the cost model can
    change without risking the correctness of the feasibility test, which is
    the one thing that must never break.
    """

    def __init__(self, instance: ItcInstance, assignment: Assignment) -> None:
        self.problem = instance.problem
        self.grid = instance.problem.grid
        self.events = instance.problem.events

        # Every start atom each event may legally take: pins and day-tails
        # already applied back in Phase 1.
        self.domain: dict[str, list[int]] = {
            eid: sorted(ev.feasible_starts(self.grid))
            for eid, ev in self.events.items()
        }
        # Same thing as a set. feasible_starts() rebuilds its set on every call,
        # which is fine once per event at setup and ruinous inside a loop that
        # runs millions of times — the legality test below is the hot path.
        self.domain_set: dict[str, set[int]] = {
            eid: set(atoms) for eid, atoms in self.domain.items()
        }
        # Rooms each event may legally occupy. THREE filters, and two of them
        # were missing until a native instance exposed them -- ITC has no room
        # kinds and no roomless events, so neither case existed when this was
        # written.
        #
        #   capacity   ITC sets min_capacity to 0, so this is usually every
        #              room, but it is a hard floor on our own data.
        #   KIND       a chemistry practical needs the lab. DSATUR has filtered
        #              on this since the native schema landed; annealing did not,
        #              so it moved all four practicals out of the lab into
        #              ordinary classrooms -- and because the validator did not
        #              check kind either, nothing complained. Measured, then
        #              fixed here and in core/validator.py.
        #   NEEDS ONE  an event with needs_room=False already names its room
        #              among its resources (assembly in the hall). Assigning it
        #              one as well makes the event claim the same room twice and
        #              clash WITH ITSELF -- a hard violation produced by the
        #              optimiser, which is the one thing annealing promised never
        #              to do.
        rooms = self.problem.rooms()
        self.rooms_for: dict[str, list[str]] = {
            eid: (
                []
                if not ev.needs_room
                else [
                    r.id
                    for r in rooms
                    if r.capacity >= ev.min_capacity
                    and (ev.room_kind is None or r.room_kind == ev.room_kind)
                ]
            )
            for eid, ev in self.events.items()
        }
        self.rooms_allowed: dict[str, set[str]] = {
            eid: set(ids) for eid, ids in self.rooms_for.items()
        }
        self.busy: dict[tuple[str, int], str] = {}
        for event_id, placement in assignment.items():
            self._occupy(event_id, placement.start_atom, placement.room_id)

    def _cells(self, event_id: str, atom: int, room_id: str | None):
        event = self.events[event_id]
        resource_ids = list(event.resource_ids)
        if room_id is not None:
            resource_ids.append(room_id)
        for a in event.occupied_atoms(atom, self.grid):
            for resource_id in resource_ids:
                yield (resource_id, a)

    def _occupy(self, event_id: str, atom: int, room_id: str | None) -> None:
        for cell in self._cells(event_id, atom, room_id):
            self.busy[cell] = event_id

    def _release(self, event_id: str, atom: int, room_id: str | None) -> None:
        for cell in self._cells(event_id, atom, room_id):
            self.busy.pop(cell, None)

    def _free(self, event_id: str, atom: int, room_id: str | None) -> bool:
        """
        This placement is legal and nothing else holds a cell it would need.

        THE ROOM CHECK LIVES HERE, not in the move generators, because this is
        the chokepoint every move passes through. Filtering the candidate list
        stops change_room from PROPOSING an illegal room, but `swap` never
        consults that list: it hands two events each other's rooms directly, so
        a practical could be swapped into a classroom while every candidate list
        stayed correct. Measured -- all four science practicals left the lab.
        A check at each caller is a check the next move forgets; a check here
        covers the moves that exist and the ones added later.
        """
        if atom not in self.domain_set[event_id]:
            return False
        if room_id is None:
            if self.events[event_id].needs_room:
                return False
        elif room_id not in self.rooms_allowed[event_id]:
            return False
        for cell in self._cells(event_id, atom, room_id):
            holder = self.busy.get(cell)
            if holder is not None and holder != event_id:
                return False
        return True


def solve_annealing(
    instance: ItcInstance,
    assignment: Assignment,
    *,
    seed: int = 0,
    time_budget: float = 10.0,
    alpha: float = 0.97,
    min_temperature: float = 0.02,
    epoch_moves: int | None = None,
    move_weights: tuple[float, float, float] = (0.5, 0.25, 0.25),
    reheat_factor: float = 0.4,
) -> AnnealResult:
    """
    Improve a hard-feasible assignment's soft cost without ever breaking it.

    assignment    a complete, hard-feasible timetable (DSATUR or backtracking).
    seed          fixed by default: a solver whose output changes run to run
                  cannot be benchmarked.
    time_budget   wall-clock seconds.
    alpha         geometric cooling factor applied once per epoch.
    epoch_moves   moves per temperature step. Defaults to 20x the lecture
                  count, so bigger instances get proportionally longer at each
                  temperature rather than being cooled through it.
    move_weights  (relocate, change_room, swap).
    reheat_factor on reaching min_temperature, restart at this fraction of the
                  starting temperature if budget remains.
    """
    started = time.perf_counter()
    rng = random.Random(seed)

    state = SoftState(instance, assignment)
    feasible = _Feasible(instance, assignment)
    event_ids = [eid for eid in assignment]

    stats = AnnealStats(initial_total=state.total, best_total=state.total)
    best_assignment = state.assignment()

    if not event_ids:
        stats.elapsed_seconds = time.perf_counter() - started
        return AnnealResult(assignment=best_assignment, cost=state.as_soft_cost(),
                            stats=stats)

    if epoch_moves is None:
        epoch_moves = max(200, 20 * len(event_ids))

    def random_relocate() -> tuple[str, int, str | None] | None:
        eid = rng.choice(event_ids)
        atoms = feasible.domain[eid]
        rooms = feasible.rooms_for[eid]
        if not atoms or not rooms:
            return None
        return eid, rng.choice(atoms), rng.choice(rooms)

    def random_room_change() -> tuple[str, int, str | None] | None:
        eid = rng.choice(event_ids)
        rooms = feasible.rooms_for[eid]
        if len(rooms) < 2:
            return None
        return eid, state.placement[eid].start_atom, rng.choice(rooms)

    def try_relocate(eid: str, atom: int, room: str | None) -> int | None:
        """Apply if legal and return the cost delta, else leave everything alone."""
        old = state.placement[eid]
        if old.start_atom == atom and old.room_id == room:
            return None
        feasible._release(eid, old.start_atom, old.room_id)
        if not feasible._free(eid, atom, room):
            feasible._occupy(eid, old.start_atom, old.room_id)
            return None
        feasible._occupy(eid, atom, room)
        return state.relocate(eid, atom, room)

    def undo_relocate(eid: str, atom: int, room: str | None) -> None:
        """
        Put a rejected move back. Relocation is its own inverse, so this uses
        the same path as the move itself — the undo cannot disagree with the do.
        """
        current = state.placement[eid]
        feasible._release(eid, current.start_atom, current.room_id)
        feasible._occupy(eid, atom, room)
        state.relocate(eid, atom, room)

    def try_swap(a: str, b: str) -> tuple[int, Placement, Placement] | None:
        """Exchange two lectures' period and room, if both directions are legal."""
        pa, pb = state.placement[a], state.placement[b]
        if pa.start_atom == pb.start_atom and pa.room_id == pb.room_id:
            return None

        feasible._release(a, pa.start_atom, pa.room_id)
        feasible._release(b, pb.start_atom, pb.room_id)

        if not (
            feasible._free(a, pb.start_atom, pb.room_id)
            and feasible._free(b, pa.start_atom, pa.room_id)
        ):
            feasible._occupy(a, pa.start_atom, pa.room_id)
            feasible._occupy(b, pb.start_atom, pb.room_id)
            return None

        feasible._occupy(a, pb.start_atom, pb.room_id)
        feasible._occupy(b, pa.start_atom, pa.room_id)
        delta = state.relocate(a, pb.start_atom, pb.room_id)
        delta += state.relocate(b, pa.start_atom, pa.room_id)
        return delta, pa, pb

    def undo_swap(a: str, b: str, pa: Placement, pb: Placement) -> None:
        feasible._release(a, state.placement[a].start_atom, state.placement[a].room_id)
        feasible._release(b, state.placement[b].start_atom, state.placement[b].room_id)
        feasible._occupy(a, pa.start_atom, pa.room_id)
        feasible._occupy(b, pb.start_atom, pb.room_id)
        state.relocate(a, pa.start_atom, pa.room_id)
        state.relocate(b, pb.start_atom, pb.room_id)

    # --- starting temperature, measured rather than guessed ---
    #
    # Sample random moves, take the mean size of the ones that make things
    # worse, and set T so such a move is accepted about half the time:
    # exp(-d/T) = 0.5  =>  T = d / ln 2. A temperature picked by hand is the
    # usual reason an annealing run either freezes immediately or wanders at
    # random for its whole budget.
    deltas: list[int] = []
    for _ in range(300):
        pick = random_relocate()
        if pick is None:
            continue
        eid, atom, room = pick
        old = state.placement[eid]
        delta = try_relocate(eid, atom, room)
        if delta is None:
            continue
        undo_relocate(eid, old.start_atom, old.room_id)
        if delta > 0:
            deltas.append(delta)

    mean_worsening = (sum(deltas) / len(deltas)) if deltas else 1.0
    temperature = max(mean_worsening / math.log(2), min_temperature * 2)
    start_temperature = temperature
    stats.start_temperature = start_temperature

    relocate_w, room_w, _swap_w = move_weights
    relocate_cut = relocate_w
    room_cut = relocate_w + room_w

    # --- the annealing loop ---
    while True:
        if time.perf_counter() - started >= time_budget:
            break

        stats.epochs += 1
        for _ in range(epoch_moves):
            if state.total == 0:
                break                      # cannot do better than the optimum
            stats.moves_tried += 1
            roll = rng.random()

            if roll < room_cut:
                pick = (
                    random_relocate() if roll < relocate_cut else random_room_change()
                )
                if pick is None:
                    stats.moves_infeasible += 1
                    continue
                eid, atom, room = pick
                old = state.placement[eid]
                delta = try_relocate(eid, atom, room)
                if delta is None:
                    stats.moves_infeasible += 1
                    continue
                if _accept(delta, temperature, rng, stats):
                    pass
                else:
                    undo_relocate(eid, old.start_atom, old.room_id)
                    stats.moves_rejected += 1
            else:
                a, b = rng.choice(event_ids), rng.choice(event_ids)
                if a == b:
                    stats.moves_infeasible += 1
                    continue
                outcome = try_swap(a, b)
                if outcome is None:
                    stats.moves_infeasible += 1
                    continue
                delta, pa, pb = outcome
                if _accept(delta, temperature, rng, stats):
                    pass
                else:
                    undo_swap(a, b, pa, pb)
                    stats.moves_rejected += 1

            if state.total < stats.best_total:
                stats.best_total = state.total
                best_assignment = state.assignment()

        if state.total == 0:
            break

        temperature *= alpha
        if temperature < min_temperature:
            if time.perf_counter() - started >= time_budget:
                break
            temperature = start_temperature * reheat_factor
            stats.reheats += 1

    stats.end_temperature = temperature
    stats.elapsed_seconds = time.perf_counter() - started

    # The live state may be mid-wander and worse than the best seen, which is
    # the point of annealing — so report the best, not the last.
    final_cost = soft_cost(instance, best_assignment)
    stats.best_total = final_cost.total
    return AnnealResult(assignment=best_assignment, cost=final_cost, stats=stats)


def _accept(delta: int, temperature: float, rng: random.Random, stats) -> bool:
    """Metropolis criterion: always take an improvement, sometimes take a loss."""
    if delta < 0:
        stats.moves_improving += 1
        return True
    if delta == 0:
        stats.moves_sideways += 1
        return True
    if temperature <= 0:
        return False
    if rng.random() < math.exp(-delta / temperature):
        stats.moves_worsening_accepted += 1
        return True
    return False