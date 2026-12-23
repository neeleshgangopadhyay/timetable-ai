"""
An institution described in plain English, drafted into a schema (Phase 11c).

WHAT THIS IS ALLOWED TO DO: produce a DRAFT for a human to correct. Nothing
here creates anything. The route returns a structure, the admin reads it, edits
whatever is wrong, and only then posts it to /register/admin. That separation is
the entire safety story -- a model inventing a school and having it silently
created would be the worst failure in this project, because every timetable
built afterwards would be built on fiction nobody checked.

WHY A DRAFT IS WORTH HAVING ANYWAY. Typing a secondary school into a form is
forty rows of identical shape: six teachers, five rooms, three classes, eleven
subjects, each with sessions-per-week and a duration. A paragraph of prose gets
an admin to a reviewable draft in one step, and reviewing is far quicker than
typing. The model is doing transcription, which is what it is good at, and not
judgement, which is what it is not.

THE THREE THINGS CHECKED BEFORE A DRAFT IS EVER SHOWN:

  1. It must PARSE. The draft is run through parse_institution -- the same
     function registration uses -- and a draft that cannot be created is
     reported as broken rather than handed over looking plausible. A pretty
     draft that 422s on submission is worse than an honest error.

  2. Invented facts must be DECLARED. Period length, day count, room capacities
     and names are the things a paragraph usually omits, and a model will fill
     them in silently. Anything not derivable from what the admin wrote is
     listed in `assumptions`, so the review has somewhere to start.

  3. Capacity must be SANE. Five lessons needing six slots is arithmetic, not
     opinion, and catching it here saves the admin registering a school that
     cannot be scheduled and only finding out at the first solve.

WHAT IT MAY NOT INVENT: real people. If the admin writes "we have six teachers"
without naming them, the model is instructed to emit placeholders and say so,
because a draft containing six plausible invented Indian names reads exactly
like a draft containing six real ones, and an admin skimming it would not catch
the difference.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from core.schema import SchemaError, parse_institution
from llm.client import ChatClient, ChatReply, LlmError

SYSTEM_PROMPT = """\
You convert a description of an educational institution into JSON. You are a \
transcriber, not a designer: record what the writer said and flag what they did \
not.

Reply with ONE JSON object and nothing else:

{
  "institution": {
    "institution": {"name": "...", "type": "school|college|kindergarten"},
    "grid": {
      "day_start": "08:30",
      "period_minutes": 40,
      "days": [{"name": "Mon", "periods": 7}],
      "breaks": [{"after_period": 3, "minutes": 20, "name": "Break"}]
    },
    "people":  [{"id": "t_x", "name": "...", "roles": ["teacher"]}],
    "rooms":   [{"id": "r_x", "name": "...", "kind": "classroom|lab|hall",
                 "capacity": 40}],
    "groups":  [{"id": "g_x", "name": "...", "size": 30}],
    "activities": [{"id": "a1", "subject": "...", "teacher": "t_x",
                    "group": "g_x", "sessions": 5, "duration_periods": 1,
                    "min_days": 1}]
  },
  "assumptions": ["each item you filled in that the writer did not state"],
  "placeholders": ["each id whose NAME you invented"]
}

RULES

1. Never invent a real person's name. If the writer says how many staff there \
are but not who they are, emit "Teacher 1", "Teacher 2" and list every one of \
those ids in "placeholders". The same for class and room names.
2. Every activity's "teacher" must be an id present in "people", and its \
"group" an id present in "groups". Never reference an id you did not create.
3. Anyone who teaches must have "teacher" among their roles. A head who also \
teaches gets ["principal", "teacher"].
4. A subject needing a laboratory gets "room_kind": "lab", and a room of kind \
"lab" must exist.
5. Put EVERY value the writer did not state into "assumptions", worded so they \
can check it: "You did not say how long a period runs; I used 40 minutes."
6. Do not pad. If the writer named four subjects, emit four.
7. ids: lowercase, prefixed t_ for people, r_ rooms, g_ groups, a-numbers for \
activities.
"""


@dataclass
class Draft:
    """A proposed institution, with everything a reviewer needs to judge it."""

    institution: dict = field(default_factory=dict)
    assumptions: list[str] = field(default_factory=list)
    placeholders: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    reply: ChatReply | None = None

    @property
    def usable(self) -> bool:
        """Parses cleanly, so posting it to /register/admin will not 422."""
        return not self.errors and bool(self.institution)


def build_prompt(text: str) -> tuple[str, str]:
    return SYSTEM_PROMPT, f"The description:\n{text.strip()}"


def _extract_json(text: str) -> dict:
    """
    The first balanced JSON object in the reply.

    Models wrap JSON in prose and in code fences no matter how firmly they are
    told not to, and brace-counting handles both without a regex that breaks on
    the first nested object.
    """
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in the reply")

    depth, in_string, escaped = 0, False, False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:index + 1])
    raise ValueError("the JSON object in the reply is not closed")


def _check(payload: dict) -> tuple[list[str], list[str], dict]:
    """
    Validate a drafted institution. Returns (errors, warnings, summary).

    Errors mean it cannot be created. Warnings mean it can, but an admin should
    look -- and the capacity check is the one worth having, because a week that
    is arithmetically impossible is far cheaper to catch here than at the first
    solve.
    """
    errors: list[str] = []
    warnings: list[str] = []

    try:
        instance = parse_institution(json.loads(json.dumps(payload)))
    except SchemaError as exc:
        return [str(exc)], [], {}
    except (KeyError, TypeError, ValueError) as exc:
        return [f"the draft is not a usable institution: {exc}"], [], {}

    sessions = sum(a.sessions for a in instance.activities.values())
    summary = {
        "name": instance.name,
        "kind": instance.kind,
        "days": len(instance.days),
        "staff": sum(1 for p in instance.people.values() if "teacher" in p.roles),
        "rooms": len(instance.rooms),
        "classes": len(instance.groups),
        "subjects": len(instance.activities),
        "sessions_per_week": sessions,
    }

    # Per-class capacity, which is where over-subscription actually shows up: a
    # cohort cannot attend two lessons at once, so its lessons must fit inside
    # its own week however many rooms exist.
    #
    # Measured in ATOMS, not periods, because that is the unit durations are
    # stored in -- a double practical is two periods but may be four atoms, and
    # counting periods would understate it. teaching_atoms() already excludes
    # breaks and closed time, so it is the honest denominator.
    available = instance.teaching_atoms()
    per_group: dict[str, int] = {}
    for activity in instance.activities.values():
        if activity.group_id:
            per_group[activity.group_id] = per_group.get(activity.group_id, 0) + (
                activity.sessions * activity.duration_atoms
            )

    def _group_name(group_id: str) -> str:
        group = instance.groups.get(group_id)
        return group.name if group else group_id

    for group_id, needed in per_group.items():
        if needed > available:
            errors.append(
                f"{_group_name(group_id)} has more lessons than its week holds "
                f"({needed} units of teaching time against {available} available). "
                "No timetable can exist until the week is longer or the subjects "
                "are fewer."
            )
        elif needed > available * 0.9:
            warnings.append(
                f"{_group_name(group_id)} fills {needed} of {available} units of "
                "teaching time, leaving almost no slack. One teacher's day off "
                "may make the week impossible."
            )

    # THE SAME ARITHMETIC, ONE RESOURCE OVER. The check above asks whether a
    # CLASS has more lessons than its week holds. Rooms and teachers are bound by
    # exactly the same ceiling and were not checked at all, which a real
    # kindergarten found: 24 sessions all needing a room, one room, a 20-period
    # week. Four could never be placed, and the draft was reported `usable`.
    #
    # Rooms are checked twice because they are TYPED. A week can have plenty of
    # rooms in total and still be impossible if every practical needs the one
    # laboratory, so demand is compared against supply per kind and then overall.
    kinds: dict[str, int] = {}
    for room in instance.rooms.values():
        kinds[room.kind] = kinds.get(room.kind, 0) + 1

    demand_by_kind: dict[str, int] = {}
    total_room_demand = 0
    for activity in instance.activities.values():
        atoms = activity.sessions * activity.duration_atoms
        total_room_demand += atoms
        if activity.room_kind:
            demand_by_kind[activity.room_kind] = (
                demand_by_kind.get(activity.room_kind, 0) + atoms
            )

    for kind, needed in demand_by_kind.items():
        supply = kinds.get(kind, 0) * available
        if needed > supply:
            errors.append(
                f"the {kind}s cannot hold the lessons that require one "
                f"({needed} units of teaching time against {supply} available "
                f"across {kinds.get(kind, 0)} {kind}(s)). Add another {kind}, or "
                "move some of those lessons to a different kind of room."
            )

    total_supply = len(instance.rooms) * available
    if total_room_demand > total_supply:
        errors.append(
            f"there are more lessons than the rooms can hold ({total_room_demand} "
            f"units of teaching time against {total_supply} available across "
            f"{len(instance.rooms)} room(s)). No timetable can exist until there "
            "are more rooms, a longer week, or fewer lessons."
        )
    elif total_supply and total_room_demand > total_supply * 0.9:
        warnings.append(
            f"the rooms are {round(100 * total_room_demand / total_supply)}% full "
            f"across the week. Any fixed block or room closure may make it "
            "impossible."
        )

    # A teacher cannot be in two places either, and a model given "Rajesh teaches
    # maths to all six classes" will cheerfully exceed a human week.
    per_teacher: dict[str, int] = {}
    for activity in instance.activities.values():
        if activity.teacher_id:
            per_teacher[activity.teacher_id] = per_teacher.get(activity.teacher_id, 0) + (
                activity.sessions * activity.duration_atoms
            )
    for person_id, needed in per_teacher.items():
        person = instance.people.get(person_id)
        who = person.name if person else person_id
        if needed > available:
            errors.append(
                f"{who} has more lessons than the week holds ({needed} units of "
                f"teaching time against {available} available). Share the subjects "
                "with another teacher, or reduce them."
            )
        elif needed > available * 0.9:
            warnings.append(
                f"{who} is teaching {needed} of {available} units of teaching "
                "time, so almost every period of their week. One day off may make "
                "the timetable impossible."
            )

    # A lab subject with no lab is a hard failure at solve time, so it is an
    # error here rather than a warning.
    kinds = {room.kind for room in instance.rooms.values()}
    for activity in instance.activities.values():
        wanted = getattr(activity, "room_kind", None)
        if wanted and wanted not in kinds:
            errors.append(
                f"{activity.subject} needs a room of kind {wanted!r} and none "
                f"was drafted. Rooms drafted: {', '.join(sorted(kinds)) or 'none'}."
            )

    for group in instance.groups.values():
        biggest = max((r.capacity for r in instance.rooms.values()), default=0)
        if group.size > biggest:
            warnings.append(
                f"{group.name} has {group.size} students and the largest room "
                f"drafted holds {biggest}. Every lesson will be charged a "
                "capacity penalty."
            )

    return errors, warnings, summary


def draft_institution(text: str, client: ChatClient) -> Draft:
    """
    English in, a reviewable draft out. Creates nothing.

    Every failure is reported rather than raised: an admin who wrote a
    description deserves to be told what went wrong with it, not handed a 500.
    """
    if not text.strip():
        return Draft(errors=["describe the institution first"])

    system, user = build_prompt(text)

    try:
        reply = client.complete(system, user)
    except LlmError as exc:
        return Draft(errors=[f"the model could not be reached: {exc}"])

    try:
        payload = _extract_json(reply.text)
    except (ValueError, json.JSONDecodeError) as exc:
        return Draft(
            errors=[f"the model's answer could not be read as JSON: {exc}"],
            reply=reply,
        )

    institution = payload.get("institution")
    if not isinstance(institution, dict):
        return Draft(
            errors=["the model returned no institution"],
            reply=reply,
        )

    errors, warnings, summary = _check(institution)

    placeholders = [str(x) for x in (payload.get("placeholders") or [])][:60]
    assumptions = [str(x) for x in (payload.get("assumptions") or [])][:40]

    # If names were invented, say so here rather than trusting the model to have
    # remembered rule 1. A draft full of plausible invented people that nobody
    # was warned about is the failure mode this whole module is arranged around.
    if placeholders:
        assumptions.insert(
            0,
            f"{len(placeholders)} name(s) were invented as placeholders and are "
            "almost certainly wrong: " + ", ".join(placeholders[:8])
            + ("…" if len(placeholders) > 8 else ""),
        )

    return Draft(
        institution=institution,
        assumptions=assumptions,
        placeholders=placeholders,
        warnings=warnings,
        errors=errors,
        summary=summary,
        reply=reply,
    )