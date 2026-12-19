"""
Everything the static page shows, computed rather than written down.

THE POINT OF THIS MODULE. A portfolio page is a set of claims, and a claim typed
into HTML by hand is a claim that drifts the moment the code changes. So every
number here is produced by running the real pipeline at build time: the school
timetable comes out of the same three stages the API calls, and the conflict
explanation comes out of the same QuickXplain the solver uses.

THE ONE EXCEPTION, STATED LOUDLY. The ITC-2007 competition figures cannot be
regenerated here, because the instance files are deliberately not committed --
they are someone else's dataset with its own provenance, and vendoring them was
rejected in Phase 5. So those numbers are QUOTED, tagged with the commit they
were measured at and marked as such on the page itself. A reader can rerun them
with two documented commands; a reader cannot be expected to take them on trust
without being told which kind of number they are looking at.
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass

from api.jobs import run_pipeline
from bench.generate import generate_ctt
from core.itc import parse_itc_text
from core.constraints import RelaxableConstraint, extract_unavailability
from core.itc_cost import soft_cost
from core.schema import parse_institution
from solver.dsatur import solve_dsatur
from solver.mus import FeasibilityOracle, deletion_mus, quickxplain, verify_minimal

# A deliberately ordinary Indian secondary school: a short Saturday, a mid-morning
# break, an assembly that cannot move, a lab too small for the senior class, and a
# subject that should not be bunched onto one day.
SCHOOL = {
    "institution": {"name": "Rosewood Secondary School", "type": "school"},
    "grid": {
        "day_start": "08:30",
        "period_minutes": 40,
        "days": [
            {"name": "Mon", "periods": 7},
            {"name": "Tue", "periods": 7},
            {"name": "Wed", "periods": 7},
            {"name": "Thu", "periods": 7},
            {"name": "Fri", "periods": 7},
            {"name": "Sat", "periods": 4},
        ],
        "breaks": [
            {"after_period": 2, "minutes": 20, "name": "Short break"},
            {"after_period": 4, "minutes": 40, "name": "Lunch"},
        ],
    },
    "people": [
        {"id": "t_sharma", "name": "Rajesh Sharma", "roles": ["teacher"]},
        {"id": "t_kavita", "name": "Kavita Sharma", "roles": ["teacher"]},
        {"id": "t_nair", "name": "Anita Nair", "roles": ["admin", "teacher"]},
        {"id": "t_iyer", "name": "Meera Iyer", "roles": ["teacher"]},
        {"id": "t_bose", "name": "Subhash Bose", "roles": ["teacher"]},
        {"id": "s_priya", "name": "Priya Das", "roles": ["student"], "group": "g9"},
        {"id": "s_arjun", "name": "Arjun Rao",
         "roles": ["student", "lab_assistant"], "group": "g10"},
    ],
    "rooms": [
        {"id": "r9", "name": "Room 9A", "kind": "classroom", "capacity": 45},
        {"id": "r10", "name": "Room 10A", "kind": "classroom", "capacity": 45},
        {"id": "r11", "name": "Room 8B", "kind": "classroom", "capacity": 35},
        {"id": "lab", "name": "Science Lab", "kind": "lab", "capacity": 30},
        {"id": "hall", "name": "Assembly Hall", "kind": "hall", "capacity": 300},
    ],
    "groups": [
        {"id": "g9", "name": "Class 9A", "size": 42},
        {"id": "g10", "name": "Class 10A", "size": 38},
        {"id": "g8", "name": "Class 8B", "size": 30},
    ],
    "activities": [
        {"id": "m9", "subject": "Mathematics", "teacher": "t_sharma", "group": "g9",
         "sessions": 6, "duration_periods": 1, "min_days": 4},
        {"id": "e9", "subject": "English", "teacher": "t_kavita", "group": "g9",
         "sessions": 4, "duration_periods": 1, "min_days": 3},
        {"id": "sc9", "subject": "Science practical", "teacher": "t_nair",
         "group": "g9", "sessions": 2, "duration_periods": 2, "room_kind": "lab"},
        {"id": "h9", "subject": "History", "teacher": "t_iyer", "group": "g9",
         "sessions": 3, "duration_periods": 1, "min_days": 2},
        {"id": "m10", "subject": "Mathematics", "teacher": "t_sharma", "group": "g10",
         "sessions": 6, "duration_periods": 1, "min_days": 4},
        {"id": "e10", "subject": "English", "teacher": "t_kavita", "group": "g10",
         "sessions": 4, "duration_periods": 1, "min_days": 3},
        {"id": "sc10", "subject": "Science practical", "teacher": "t_bose",
         "group": "g10", "sessions": 2, "duration_periods": 2, "room_kind": "lab"},
        {"id": "g10h", "subject": "Geography", "teacher": "t_iyer", "group": "g10",
         "sessions": 3, "duration_periods": 1, "min_days": 2},
        {"id": "m8", "subject": "Mathematics", "teacher": "t_nair", "group": "g8",
         "sessions": 5, "duration_periods": 1, "min_days": 3},
        {"id": "e8", "subject": "English", "teacher": "t_bose", "group": "g8",
         "sessions": 4, "duration_periods": 1, "min_days": 3},
        {"id": "h8", "subject": "History", "teacher": "t_iyer", "group": "g8",
         "sessions": 2, "duration_periods": 1},
    ],
    "fixed_blocks": [
        {"id": "assembly", "name": "Assembly", "day": "Mon", "period": 1,
         "groups": ["g9", "g10", "g8"],
         "people": ["t_nair", "t_sharma", "t_kavita", "t_iyer", "t_bose"],
         "room": "hall"},
    ],
}


@dataclass
class Build:
    generated_at: str
    commit: str
    institution: dict
    timetable: dict
    stages: list
    cost: dict
    conflict: dict
    itc: dict


def _commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def solve_the_school(*, anneal_budget: float = 12.0) -> tuple:
    """
    Run the real pipeline. If this fails, the page does not get built.

    The budget is a parameter so the test suite need not pay the production one.
    Twelve seconds is right for a page built once per deploy and wrong for a
    fixture -- the same reasoning that made the password hashing cost a
    parameter, and for the same reason: a suite slow enough to avoid running is
    a suite that stops catching things.
    """
    instance = parse_institution(json.loads(json.dumps(SCHOOL)))
    job = run_pipeline(
        instance, search_budget=10.0, anneal_budget=anneal_budget, seed=0
    )
    if job.status != "done":
        raise SystemExit(f"the demo instance did not solve: {job.error}")
    if job.hard_violations:
        raise SystemExit(f"hard violations in the demo: {job.hard_violations}")
    if job.unplaced:
        raise SystemExit(f"the demo instance is incomplete: {job.unplaced}")
    return instance, job


def timetable_rows(instance, assignment) -> dict:
    """One grid per cohort, indexed by (day, period) so the template stays dumb."""
    grid = instance.problem.grid
    day_names = [d.name for d in instance.days]
    periods_per_day = {i: len(instance.period_starts[i]) for i in range(grid.days)}
    index = {
        atom: (day, position)
        for day, atoms in instance.period_starts.items()
        for position, atom in enumerate(atoms)
    }

    grids: dict[str, dict] = {}
    for group_id, group in instance.groups.items():
        cells: dict[str, dict] = {}
        for event_id, placement in assignment.items():
            event = instance.problem.events[event_id]
            if group_id not in event.resource_ids:
                continue
            day, position = index[placement.start_atom]
            spans = event.duration_atoms // (
                instance.period_starts[day][1] - instance.period_starts[day][0]
                if len(instance.period_starts[day]) > 1 else 1
            )
            activity_id = instance.activity_of_event.get(event_id)
            activity = instance.activities.get(activity_id) if activity_id else None
            cells[f"{day},{position}"] = {
                "subject": activity.subject if activity else event.name,
                "room": instance.rooms[placement.room_id].name
                if placement.room_id in instance.rooms else "",
                "teacher": instance.people[activity.teacher_id].name
                if activity and activity.teacher_id in instance.people else "",
                "minutes": event.duration_atoms * grid.atom_minutes,
                "starts": grid.clock_time(placement.start_atom),
                "spans": max(1, spans),
                "fixed": activity is None,
            }
        grids[group_id] = {"name": group.name, "size": group.size, "cells": cells}

    return {
        "days": day_names,
        "periods_per_day": periods_per_day,
        "max_periods": max(periods_per_day.values()),
        "period_times": {
            f"{day},{position}": grid.clock_time(atom)
            for day, atoms in instance.period_starts.items()
            for position, atom in enumerate(atoms)
        },
        "groups": grids,
    }


def a_real_conflict() -> dict:
    """
    Plant an impossible request and extract the minimal conflict, for real.

    A synthetic instance rather than the school, because the comparison between
    QuickXplain and deletion filtering only means something when the constraint
    set is large enough to divide -- which was Phase 6's own finding: the saving
    tracks the conflict-to-constraint ratio, so a small set shows almost none.

    The explanation shown on the page is MusResult.explain() verbatim: the
    deterministic one the solver produces, not a retelling. Phase 7b's language
    layer renders this into something a principal would read, and everything
    factual in that rendering comes from here -- which is exactly why the page
    shows the checkable version.
    """
    instance = parse_itc_text(
        generate_ctt(name="demo", num_courses=30, num_rooms=6, seed=7)
    )
    constraints = extract_unavailability(instance, granularity="day")

    victim = sorted(instance.courses)[0]
    blocked = [c for c in constraints if c.course_id != victim] + [
        RelaxableConstraint(
            id=f"block-{victim}-{day}",
            kind="unavailability",
            course_id=victim,
            description=f"{victim} cannot be scheduled on day {day}",
            forbidden_atoms=frozenset(instance.problem.grid.day_atoms(day)),
        )
        for day in range(instance.problem.grid.days)
    ]

    # A FRESH ORACLE FOR EACH ALGORITHM. They cache by constraint subset, so
    # sharing one would let the second algorithm answer from the first's work
    # and the comparison would measure cache warmth rather than search.
    deletion = deletion_mus(FeasibilityOracle(instance, blocked, time_budget=5.0), blocked)
    quick = quickxplain(FeasibilityOracle(instance, blocked, time_budget=5.0), blocked)

    # Minimality verified against the oracle, NOT by the two agreeing: two
    # implementations can be wrong in the same way.
    infeasible, minimal = verify_minimal(
        FeasibilityOracle(instance, blocked, time_budget=5.0), quick.core
    )

    return {
        "constraints": len(blocked),
        "explanation": quick.explain(),
        "core": [c.description for c in quick.core],
        "core_size": len(quick.core),
        "status": quick.status,
        "agree": sorted(deletion.ids) == sorted(quick.ids),
        "deletion_checks": deletion.oracle_calls,
        "quick_checks": quick.oracle_calls,
        "deletion_seconds": round(deletion.seconds, 3),
        "quick_seconds": round(quick.seconds, 3),
        "saving": round(deletion.oracle_calls / max(1, quick.oracle_calls), 1),
        "verified_infeasible": infeasible,
        "verified_minimal": minimal,
        "cache_hits": quick.cache_hits,
    }


# Measured on the real competition instances, which are NOT committed. Rerun with
# `python -m bench.run` and `python -m bench.compare --timeout 10` after fetching
# them as data/itc2007/README.md describes.
ITC = {
    "measured_at_commit": "defa34c",
    "reported": 19,
    "parsed": 21,
    "greedy_complete": 8,
    "search_complete": 18,
    "ab_with_propagation": 18,
    "ab_without_propagation": 9,
    "ab_node_budget": 100_000,
    "mean_cost_cut": 85.4,
    "regressions": 0,
    "total_moves": "80.9 million",
    "best_known": [
        {"instance": "comp01", "best": 5, "optimal": True, "ours": 9},
        {"instance": "comp02", "best": 24, "optimal": False, "ours": 173},
        {"instance": "comp03", "best": 64, "optimal": False, "ours": 122},
        {"instance": "comp04", "best": 35, "optimal": True, "ours": 77},
        {"instance": "comp11", "best": 0, "optimal": True, "ours": 0},
    ],
}


def build(*, anneal_budget: float = 12.0) -> Build:
    instance, job = solve_the_school(anneal_budget=anneal_budget)
    cost = soft_cost(instance, job.assignment)
    greedy = solve_dsatur(instance.problem)

    return Build(
        generated_at=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        commit=_commit(),
        institution={
            "name": instance.name,
            "events": len(instance.problem.events),
            "people": len(instance.people),
            "rooms": len(instance.rooms),
            "groups": len(instance.groups),
            "atom_minutes": instance.problem.grid.atom_minutes,
            "teaching_atoms": instance.teaching_atoms(),
        },
        timetable=timetable_rows(instance, job.assignment),
        stages=[
            {
                "name": s.name,
                "ran": s.ran,
                "skipped_because": s.skipped_because,
                "placed": s.placed,
                "total": s.total,
                "soft_cost": s.soft_cost,
                "seconds": round(s.seconds, 3),
                "detail": s.detail,
            }
            for s in job.stages
        ],
        cost={
            "before": soft_cost(instance, greedy.assignment).total,
            "after": cost.total,
            "room_capacity": cost.room_capacity,
            "min_working_days": cost.min_working_days,
            "curriculum_compactness": cost.curriculum_compactness,
            "room_stability": cost.room_stability,
            "seconds": round(job.seconds, 2),
        },
        conflict=a_real_conflict(),
        itc=ITC,
    )