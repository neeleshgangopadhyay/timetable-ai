"""
"Mrs Sharma can't teach Friday afternoons" -> a verified constraint, or a question.

THE DIVISION OF LABOUR, which is the whole design. By the time a sentence
reaches here, everything that could be *wrong* about it has somewhere
deterministic to go:

    the model      reads English and nothing else
    core/resolve   decides WHO, or refuses                       (7a.2)
    core/schema    decides WHEN, against the real grid            (7a.1)
    core/intervals folds it with their earlier requests           (7a.2)
    solver/mus     decides whether accepting it breaks the week   (6, 7a.3a)
    the teacher    confirms it says what they meant

So the model's job shrank to the one thing it is actually good at. It never
emits an id, never emits an atom index, and — the guard that matters most —
never emits a name that was not in the sentence.

WHY THE ROSTER IS NOT IN THE PROMPT. The obvious design hands the model the
staff list so it can match "Mrs Sharma" to a row. That quietly destroys the
ambiguity guard built in 7a.2: given a roster with two Sharmas, a helpful model
picks one, returns "Rajesh Sharma", and `resolve_person` then resolves it
confidently and correctly — to a person nobody chose. The disambiguation has
happened, invisibly, in the component least able to justify it.

So the prompt contains the shape of the WEEK but not the list of PEOPLE, and
every name the model returns is checked against the sentence it came from. If
the user wrote "Sharma", the pipeline sees "Sharma", and a roster with two of
them produces a question. That check is `_appears_verbatim`, and it is the
reason this module can be trusted with a name at all.

FOUR OUTCOMES, not two — the same discipline as Phase 6's four statuses and
7a.2's three:

    ok                  resolved, valid, and the week survives it
    needs_confirmation  something a human must settle: which Sharma, which
                        periods, or a third hard block in one week
    infeasible          it parses perfectly and makes the timetable impossible
                        — reported WITH the minimal conflict that explains why
    rejected            the model invented a name, a day, or a time

`infeasible` is the one worth building a product around: the teacher finds out
they have broken the timetable while still looking at the form, rather than
three weeks later when the principal clicks generate. It costs one oracle call,
and the oracle already exists.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from core.constraints import RelaxableConstraint
from core.intervals import coalesce_constraints, describe_atoms
from core.resolve import Resolution, normalise, resolve_person, tokens
from core.schema import InstitutionInstance, day_candidates, resolve_day_name
from llm.client import ChatClient, ChatReply, LlmError
from solver.mus import FeasibilityOracle, quickxplain

SYSTEM_PROMPT = """\
You convert one person's availability message into structured data for a \
timetabling system. You are reading English; you are not deciding anything else.

Rules you must follow exactly:
- Copy the person's name EXACTLY as it appears in the message. Do not correct \
spelling, do not expand initials, do not substitute a name you think was meant. \
A name you did not read in the message is a serious error.
- Use only day names from the week given below.
- Use only period numbers that exist on the days you name.
- Set "whole_day" to true when the message means the entire day, and leave \
"periods" empty in that case.
- "strength" is "hard" when the person says they cannot (an appointment, a \
clash, a duty elsewhere) and "soft" when it is a preference ("I'd rather not", \
"if possible").
- Reply with JSON only. No prose, no markdown fences.

Reply shape:
{
  "constraints": [
    {
      "person": "<name exactly as written in the message>",
      "days": ["Friday"],
      "periods": [6, 7, 8],
      "whole_day": false,
      "strength": "hard",
      "quote": "<the words you based this on>"
    }
  ]
}

One message may contain several constraints; return one object for each.
"""


# --------------------------------------------------------------------------
# what the model emits, before anything is believed
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Draft:
    """Unvalidated. Every field here is a claim, not a fact."""

    person: str
    days: tuple[str, ...] = ()
    periods: tuple[int, ...] = ()
    whole_day: bool = False
    strength: str = "hard"
    quote: str = ""


@dataclass
class Interpretation:
    stated: str
    status: str                                   # ok | needs_confirmation | infeasible | rejected
    draft: Draft | None = None
    resolution: Resolution | None = None
    person_id: str | None = None
    atoms: frozenset[int] = frozenset()
    strength: str = "hard"
    rendered: str = ""
    questions: tuple[str, ...] = ()
    problems: tuple[str, ...] = ()
    constraint: RelaxableConstraint | None = None
    conflict: str = ""

    @property
    def accepted(self) -> bool:
        return self.status == "ok"

    def render(self) -> str:
        """What a submitter sees. Never claims more than the status supports."""
        if self.status == "ok":
            who = self.resolution.candidates[0].name if self.resolution else self.person_id
            return f"Recorded for {who}: unavailable {self.rendered} ({self.strength})"
        if self.status == "needs_confirmation":
            return "Needs a moment: " + " ".join(self.questions)
        if self.status == "infeasible":
            return (
                f"Understood as: unavailable {self.rendered} — but accepting it "
                f"makes the timetable impossible.\n{self.conflict}"
            )
        return "Could not use this: " + " ".join(self.problems)


@dataclass
class ParseOutcome:
    interpretations: tuple[Interpretation, ...] = ()
    fell_back: bool = False
    fallback_reason: str = ""
    # What the SENDER should do about it, as opposed to what went wrong inside.
    # Empty when there is nothing useful to add.
    guidance: str = ""
    reply: ChatReply | None = None
    raw: str = ""

    @property
    def accepted(self) -> tuple[Interpretation, ...]:
        return tuple(i for i in self.interpretations if i.accepted)

    def render(self) -> str:
        if self.fell_back:
            return (
                "Could not read that automatically "
                f"({self.fallback_reason}). Please use the availability form."
            )
        return "\n".join(i.render() for i in self.interpretations)


# --------------------------------------------------------------------------
# the prompt
# --------------------------------------------------------------------------


WEEKDAY_WORDS = {
    "mon": "Mon", "monday": "Mon",
    "tue": "Tue", "tues": "Tue", "tuesday": "Tue",
    "wed": "Wed", "weds": "Wed", "wednesday": "Wed",
    "thu": "Thu", "thur": "Thu", "thurs": "Thu", "thursday": "Thu",
    "fri": "Fri", "friday": "Fri",
    "sat": "Sat", "saturday": "Sat",
    "sun": "Sun", "sunday": "Sun",
}


def week_help(text: str, instance: InstitutionInstance) -> str:
    """
    What to tell somebody whose sentence produced nothing.

    WRITTEN BECAUSE "Nothing was understood from that." was the answer to "I
    cannot teach on Friday" in a school that runs Monday to Wednesday. The
    sentence was understood perfectly; the Friday does not exist. A message
    that names the reader's mistake is worth more than one that reports the
    machine's confusion, and the week is already on the server.

    Deterministic on purpose -- no second call to the model to explain why the
    first produced nothing.
    """
    known = [day.name for day in instance.days]
    longest = max((day.periods for day in instance.days), default=0)
    lower = text.casefold()

    named = {
        canonical
        for word, canonical in WEEKDAY_WORDS.items()
        if re.search(rf"\b{word}\b", lower)
    }
    # "Mon" matching inside "Monday" is harmless; what matters is whether any
    # day the sender named is one this school actually runs.
    missing = sorted(d for d in named if d not in known)

    numbers = {int(n) for n in re.findall(r"\bperiod\s+(\d{1,2})\b", lower)}
    past_end = sorted(n for n in numbers if n > longest or n < 1)

    week = ", ".join(known) + f", periods 1-{longest}"
    if missing:
        return (
            f"This school does not run on {' or '.join(missing)}. "
            f"The week is {week}."
        )
    if past_end:
        only = "only " if longest else ""
        return (
            f"There is no period {past_end[0]} here \u2014 the day runs {only}"
            f"to period {longest}. The week is {week}."
        )
    return f"The week is {week}."


def build_prompt(
    text: str, instance: InstitutionInstance, *, speaker: str | None = None
) -> tuple[str, str]:
    """
    The sentence, plus the shape of the week — and deliberately NOT the roster.

    The week is needed because "afternoon" is only meaningful against a day
    length and a lunch break; without it the model would have to guess period
    numbers. The roster is withheld for the reason in the module docstring: a
    model that can see the staff list will disambiguate a name on its own, and
    that is precisely the decision it is not allowed to make.
    """
    lines = ["The week:"]
    for index, day in enumerate(instance.days):
        lines.append(f"  {day.name}: periods 1-{day.periods}")

    if instance.breaks:
        lines.append("")
        lines.append("Breaks:")
        for brk in instance.breaks:
            label = f" ({brk.name})" if brk.name else ""
            lines.append(
                f"  after period {brk.after_period}: {brk.minutes} minutes{label}"
            )

    if speaker:
        # The ONLY name the model is ever handed, and only because the server
        # already knows it from the signed token rather than from the message.
        # The roster stays withheld: one name the sender has proved they own is
        # not a staff list to disambiguate against.
        lines.append("")
        lines.append(
            f"The message was sent by {speaker}. If it is written in the first "
            f'person ("I", "me", "my"), use exactly "{speaker}" as the person. '
            "If it names somebody else, copy that name from the message as "
            "written and do not substitute the sender."
        )

    lines.append("")
    lines.append("The message:")
    lines.append(text.strip())

    return SYSTEM_PROMPT, "\n".join(lines)


def _extract_json(text: str) -> dict:
    """
    Pull the JSON object out of a reply, tolerantly.

    Same approach as llm/explain.py and for the same reason: models fence their
    JSON however firmly the prompt says not to, and being strict here turns a
    cosmetic deviation into a failed submission.
    """
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("```")[1] if "```" in stripped[3:] else stripped[3:]
        if stripped.startswith("json"):
            stripped = stripped[4:]

    start = stripped.find("{")
    if start == -1:
        raise ValueError("no JSON object in reply")

    depth = 0
    for index in range(start, len(stripped)):
        if stripped[index] == "{":
            depth += 1
        elif stripped[index] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(stripped[start : index + 1])
    raise ValueError("unbalanced JSON object in reply")


def parse_reply(text: str) -> list[Draft]:
    """Reply JSON -> Drafts. Shape only; nothing is validated here."""
    payload = _extract_json(text)
    drafts: list[Draft] = []

    for raw in payload.get("constraints") or []:
        if not isinstance(raw, dict):
            continue
        try:
            periods = tuple(sorted({int(p) for p in raw.get("periods") or []}))
        except (TypeError, ValueError):
            periods = ()
        strength = str(raw.get("strength", "hard")).strip().lower()
        drafts.append(
            Draft(
                person=str(raw.get("person", "")).strip(),
                days=tuple(str(d).strip() for d in raw.get("days") or []),
                periods=periods,
                whole_day=bool(raw.get("whole_day", False)),
                strength=strength if strength in ("hard", "soft") else "hard",
                quote=str(raw.get("quote", "")).strip(),
            )
        )
    return drafts


# --------------------------------------------------------------------------
# believing it, one check at a time
# --------------------------------------------------------------------------


# "I cannot teach on Wednesday afternoons" is how a teacher ACTUALLY writes
# their own availability -- and until this was added it was refused, because the
# prompt demands a name copied from the message and there is no name in it.
# Found on the live site; the module docstring had used "I can't do Fridays" as
# an example for weeks without anything supporting it.
#
# Deliberately a small, closed list of whole words. A looser test ("my" anywhere,
# say) would start matching "my colleague Vikram", which is the one reading that
# must NOT resolve to the speaker.
FIRST_PERSON = frozenset({"i", "i'm", "im", "me", "my", "myself", "i'd", "i've", "i'll"})


def speaks_of_self(text: str) -> bool:
    """Whether the message is written in the first person at all."""
    words = re.findall(r"[a-z']+", text.lower())
    return any(word in FIRST_PERSON for word in words)


def _appears_verbatim(name: str, text: str) -> bool:
    """
    Whether the model's name actually came from the sentence.

    THE GUARD THAT PROTECTS THE AMBIGUITY GUARD. Compared on normalised words so
    "Mrs. Sharma" matches "mrs sharma" in the source, but a name the model
    supplied from elsewhere — a roster row, a plausible completion, a corrected
    spelling — has words the sentence does not contain, and is refused.

    Without this, a model that silently expands "Sharma" to "Rajesh Sharma" has
    chosen between two Sharmas on the user's behalf, and the resolver would then
    confirm that choice with full confidence. The error would be invisible.
    """
    if not name.strip():
        return False
    haystack = set(tokens(text))
    needles = tokens(name)
    return bool(needles) and all(n in haystack for n in needles)



def _atoms_for(
    draft: Draft, instance: InstitutionInstance
) -> tuple[frozenset[int], list[str]]:
    """
    Days and period numbers -> atoms, against the real grid. Returns problems too.

    Period numbers are checked per day, not globally: period 7 exists on Monday
    and not on a four-period Saturday, so "periods 7-8 on Saturday" is a
    rejection rather than a silently empty constraint.
    """
    grid = instance.problem.grid
    day_index = {day.name: i for i, day in enumerate(instance.days)}
    problems: list[str] = []
    atoms: set[int] = set()

    if not draft.days:
        problems.append("no day was given")
        return frozenset(), problems

    for day_name in draft.days:
        index = resolve_day_name(day_name, day_index)
        if index is None:
            clashes = day_candidates(day_name, day_index)
            problems.append(
                f"{day_name!r} could mean {' or '.join(clashes)}; name the day exactly"
                if len(clashes) > 1 else
                f"{day_name!r} is not a day here. This week runs "
                f"{', '.join(sorted(day_index, key=day_index.get))}"
            )
            continue

        starts = instance.period_starts[index]
        if draft.whole_day or not draft.periods:
            atoms.update(grid.day_atoms(index))
            continue

        for period in draft.periods:
            if not 1 <= period <= len(starts):
                problems.append(
                    f"{day_name} has {len(starts)} periods, so period {period} "
                    "does not exist"
                )
                continue
            start = starts[period - 1]
            # The whole period, not just its first atom: a period is several
            # atoms once the grid is finer than the period.
            width = starts[1] - starts[0] if len(starts) > 1 else grid.atoms_per_day
            atoms.update(range(start, start + width))

    atoms -= set(instance.closed_atoms)
    if not atoms and not problems:
        problems.append("that time contains no teaching periods")
    return frozenset(atoms), problems


def _describe(atoms: frozenset[int], instance: InstitutionInstance) -> str:
    return describe_atoms(
        atoms,
        instance.problem.grid,
        instance.period_starts,
        [d.name for d in instance.days],
        {i: d.periods for i, d in enumerate(instance.days)},
    )


def interpret(
    draft: Draft,
    stated: str,
    instance: InstitutionInstance,
    *,
    constraint_id: str,
    speaker: str | None = None,
    check_feasibility: bool = True,
    max_hard_per_person: int = 2,
    time_budget: float = 2.0,
) -> Interpretation:
    """
    Turn one draft into an answer, refusing wherever refusing is honest.

    The order is deliberate: cheapest and most certain checks first, and the
    oracle — the only expensive one — last, so a sentence that was never going
    to be accepted does not pay for a feasibility solve.
    """
    base = Interpretation(stated=stated, status="rejected", draft=draft)

    # 1. Did the name come from the sentence at all?
    #
    # THE ONE EXEMPTION, and the reasoning matters more than the code. A teacher
    # writing "I cannot teach Wednesday afternoons" puts no name in the message,
    # so the model has to supply one -- and this check exists precisely to stop
    # it supplying names. The exemption is therefore double-locked:
    #
    #   * the name must equal the SPEAKER, whose identity came from the signed
    #     token and not from anything the sender wrote; and
    #   * the message must actually be in the first person.
    #
    # Two locks, not three. I first wrote a third -- "and the message must name
    # nobody else" -- and then could not justify it: "Vikram cannot do Mondays
    # and nor can I" is two requests, and the right answer is to accept the
    # sender's half and refuse Vikram's, which is exactly what happens. The
    # first draft carries Vikram's name, so it takes the ordinary verbatim path
    # and is then refused by the route's attribution check; the second is the
    # sender's own.
    #
    # WHAT MAKES THIS SAFE is narrower than "the sender is honest": the exemption
    # can only ever produce the SPEAKER'S OWN name, so the worst a sender can do
    # by abusing it is block themselves. It cannot be used to reach anybody else,
    # whatever the message says.
    own_words = (
        speaker is not None
        and draft.person.strip().casefold() == speaker.strip().casefold()
        and speaks_of_self(stated)
    )
    if not own_words and not _appears_verbatim(draft.person, stated):
        return Interpretation(
            **{
                **base.__dict__,
                "problems": (
                    # THE SENDER'S PROBLEM, not the machine's. This used to read
                    # "the name 'X' does not appear in the message, so it cannot
                    # be trusted", which describes the guard rather than telling
                    # anybody what to do. "Everyone should get Monday off" came
                    # back with a sentence about Anita Desai, whom the sender had
                    # never mentioned, and no hint of what would work instead.
                    f"it does not say whose availability it is \u2014 "
                    f"'{draft.person}' was filled in rather than read from your "
                    "words. Write it about yourself, as in 'I cannot teach "
                    "Monday period 1'.",
                ),
            }
        )

    # 2. Who is it? Deterministic, and allowed to refuse.
    resolution = resolve_person(draft.person, instance.people)
    if resolution.status == "ambiguous":
        return Interpretation(
            **{
                **base.__dict__,
                "status": "needs_confirmation",
                "resolution": resolution,
                "questions": (resolution.render(),),
            }
        )
    if not resolution.is_resolved:
        return Interpretation(
            **{
                **base.__dict__,
                "status": "needs_confirmation",
                "resolution": resolution,
                "questions": (resolution.render(),),
            }
        )
    person_id = resolution.person_id
    assert person_id is not None

    # 3. When is it? Against the real grid, per day.
    atoms, problems = _atoms_for(draft, instance)
    if problems:
        return Interpretation(
            **{
                **base.__dict__,
                "resolution": resolution,
                "person_id": person_id,
                "problems": tuple(problems),
            }
        )

    rendered = _describe(atoms, instance)
    # THE WORD AND THE STORED OBJECT MUST AGREE. This was built before strength
    # was consulted and hardcoded "cannot teach", so a preference was reported
    # soft and filed as a refusal -- in its description as well as its effect.
    who = instance.people[person_id].name
    constraint = RelaxableConstraint(
        id=constraint_id,
        kind="unavailability",
        description=(
            f"{who} cannot teach {rendered}"
            if draft.strength == "hard"
            else f"{who} would prefer not to teach {rendered}"
        ),
        course_id=person_id,
        forbidden_atoms=atoms,
        strength=draft.strength,
    )

    # 4. Is this one hard block too many? A policy, not a law — and asked
    #    rather than enforced, because the teacher may want to withdraw an
    #    earlier one instead.
    if draft.strength == "hard":
        # `c.is_hard` is the whole fix. Without it this counted preferences as
        # hard blocks, so a teacher who phrased three requests politely was
        # locked out after two -- while one who phrased them bluntly was not.
        # The message then told them they had "3 hard blocks" when one was a
        # preference, which is how it was found.
        existing_hard = [
            c
            for c in instance.constraints
            if c.course_id == person_id and c.is_hard
        ]
        if len(existing_hard) >= max_hard_per_person:
            return Interpretation(
                **{
                    **base.__dict__,
                    "status": "needs_confirmation",
                    "resolution": resolution,
                    "person_id": person_id,
                    "atoms": atoms,
                    "strength": draft.strength,
                    "rendered": rendered,
                    "constraint": constraint,
                    "questions": (
                        f"{instance.people[person_id].name} already has "
                        f"{len(existing_hard)} hard blocks this week "
                        f"(the limit is {max_hard_per_person}). Make this one a "
                        "preference, or withdraw an earlier block?",
                    ),
                }
            )

    # 5. Does accepting it break the week? The expensive check, run last.
    if check_feasibility and draft.strength == "hard":
        pool = list(instance.constraints) + [constraint]
        oracle = FeasibilityOracle(instance, pool, time_budget=time_budget)
        result = quickxplain(oracle, pool)
        if result.status == "conflict":
            return Interpretation(
                **{
                    **base.__dict__,
                    "status": "infeasible",
                    "resolution": resolution,
                    "person_id": person_id,
                    "atoms": atoms,
                    "strength": draft.strength,
                    "rendered": rendered,
                    "constraint": constraint,
                    "conflict": result.explain(),
                }
            )

    return Interpretation(
        **{
            **base.__dict__,
            "status": "ok",
            "resolution": resolution,
            "person_id": person_id,
            "atoms": atoms,
            "strength": draft.strength,
            "rendered": rendered,
            "constraint": constraint,
        }
    )


def parse_constraints(
    text: str,
    instance: InstitutionInstance,
    client: ChatClient,
    *,
    id_prefix: str = "parsed",
    speaker: str | None = None,
    check_feasibility: bool = True,
    max_hard_per_person: int = 2,
    time_budget: float = 2.0,
) -> ParseOutcome:
    """
    Read a message, return one answer per constraint found in it.

    Falls back — to "use the form" rather than to a guess — when the model is
    unreachable or its reply cannot be read. Same third guard as Phase 7b: the
    feature degrades to more work for the user, never to a wrong constraint.
    """
    system, user = build_prompt(text, instance, speaker=speaker)

    try:
        reply = client.complete(system, user)
    except LlmError as exc:
        return ParseOutcome(
            fell_back=True, fallback_reason=f"model unavailable: {exc}"
        )

    try:
        drafts = parse_reply(reply.text)
    except (ValueError, json.JSONDecodeError) as exc:
        return ParseOutcome(
            fell_back=True,
            fallback_reason=f"unreadable reply: {exc}",
            reply=reply,
            raw=reply.text,
        )

    if not drafts:
        return ParseOutcome(
            fell_back=True,
            fallback_reason="no availability statement found in the message",
            guidance=week_help(text, instance),
            reply=reply,
            raw=reply.text,
        )

    interpretations = tuple(
        interpret(
            draft,
            text,
            instance,
            constraint_id=f"{id_prefix}:{n}",
            speaker=speaker,
            check_feasibility=check_feasibility,
            max_hard_per_person=max_hard_per_person,
            time_budget=time_budget,
        )
        for n, draft in enumerate(drafts)
    )

    return ParseOutcome(
        interpretations=interpretations, reply=reply, raw=reply.text
    )


def merge_accepted(
    instance: InstitutionInstance, outcome: ParseOutcome
) -> tuple[RelaxableConstraint, ...]:
    """
    Fold newly accepted constraints into the ones already on file.

    Uses 7a.2's coalescer so "I can't do Fridays", submitted after "I can't do
    Friday afternoons", absorbs the earlier request rather than sitting beside
    it. Without that a later conflict would name two requests where there is
    one, and dropping either would appear to change nothing.
    """
    pool = list(instance.constraints) + [
        i.constraint for i in outcome.accepted if i.constraint is not None
    ]
    return coalesce_constraints(pool).constraints