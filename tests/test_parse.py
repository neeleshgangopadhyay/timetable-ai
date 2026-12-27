"""
Tests for English -> verified constraint (Phase 7a.3b).

Three carry most of the weight:

test_a_name_the_model_supplied_rather_than_read_is_refused — the guard that
protects the 7a.2 ambiguity guard. A model that helpfully expands "Sharma" to
"Rajesh Sharma" has chosen between two Sharmas on the user's behalf, and the
resolver would then confirm that choice with full confidence. The error would be
invisible, so the name must be traceable to the sentence it came from.

test_the_prompt_does_not_contain_the_staff_list — the same guard from the other
side. A model that cannot see the roster cannot silently match against it.

test_a_request_that_breaks_the_week_is_reported_with_its_conflict — the best
interaction in the project. The teacher learns they have made the timetable
impossible while still looking at the form, and is told exactly which requests
collide.
"""

import json

import pytest

from core.schema import parse_institution
from llm.client import FakeChatClient, LlmError
from core.constraints import RelaxableConstraint, problem_with
from llm.parse import (
    Draft,
    build_prompt,
    speaks_of_self,
    interpret,
    merge_accepted,
    parse_constraints,
    parse_reply,
)

# Two days of four 40-minute periods, a 20-minute break after period 2, so the
# atom is 20 minutes and a period is two atoms. Two Sharmas on the roster, which
# is what makes the ambiguity guard testable.
SCHOOL = {
    "institution": {"name": "Test School", "type": "school"},
    "grid": {
        "day_start": "09:00",
        "period_minutes": 40,
        "days": [{"name": "Mon", "periods": 4}, {"name": "Tue", "periods": 4}],
        "breaks": [{"after_period": 2, "minutes": 20, "name": "break"}],
    },
    "people": [
        {"id": "p1", "name": "Rajesh Sharma", "roles": ["teacher"]},
        {"id": "p2", "name": "Kavita Sharma", "roles": ["teacher"]},
        {"id": "p3", "name": "Anita Nair", "roles": ["admin", "teacher"]},
    ],
    "rooms": [{"id": "r1", "name": "Room 1", "kind": "classroom", "capacity": 40}],
    "groups": [{"id": "g1", "name": "Class 1", "size": 30}],
    "activities": [
        {
            "id": "a1",
            "subject": "Maths",
            "teacher": "p1",
            "group": "g1",
            "sessions": 2,
            "duration_periods": 1,
        }
    ],
}


def _school(constraints: list[dict] | None = None):
    data = json.loads(json.dumps(SCHOOL))
    if constraints:
        data["constraints"] = constraints
    return parse_institution(data)


def _reply(constraints: list[dict]) -> str:
    return json.dumps({"constraints": constraints})


def _draft(**overrides) -> Draft:
    base = {
        "person": "Rajesh Sharma",
        "days": ("Mon",),
        "periods": (),
        "whole_day": True,
        "strength": "hard",
        "quote": "cannot teach Monday",
    }
    base.update(overrides)
    return Draft(**base)


MONDAY_ON_FILE = {
    "id": "c-mon",
    "kind": "unavailable",
    "person": "p1",
    "days": ["Mon"],
    "strength": "hard",
    "stated": "Rajesh Sharma cannot teach Monday",
}
TUESDAY_ON_FILE = {
    "id": "c-tue",
    "kind": "unavailable",
    "person": "p1",
    "days": ["Tue"],
    "strength": "hard",
    "stated": "Rajesh Sharma cannot teach Tuesday",
}


# --- the prompt ---------------------------------------------------------------


def test_the_prompt_describes_the_week_including_short_days_and_breaks():
    """
    "Afternoon" is only meaningful against a day length and a lunch break, so
    the model needs the shape of the week or it would have to guess period
    numbers.
    """
    _, user = build_prompt("Rajesh Sharma can't teach Monday", _school())
    assert "Mon: periods 1-4" in user
    assert "Tue: periods 1-4" in user
    assert "after period 2: 20 minutes (break)" in user


def test_the_prompt_does_not_contain_the_staff_list():
    """
    THE STRUCTURAL GUARD. A model that can see the roster will match a name
    against it, which is exactly the decision 7a.2 exists to make — with an
    ambiguity check the model has no equivalent of. Withholding the list means
    it can only return what it read.
    """
    _, user = build_prompt("Sharma can't teach Monday", _school())
    for forbidden in ("Rajesh Sharma", "Kavita Sharma", "Anita Nair", "p1", "p2"):
        assert forbidden not in user


def test_the_prompt_carries_the_message_verbatim():
    message = "Mrs Sharma cannot teach on Monday at all"
    _, user = build_prompt(message, _school())
    assert message in user


def test_the_system_prompt_forbids_substituting_a_name():
    system, _ = build_prompt("x", _school())
    assert "EXACTLY" in system
    assert "do not substitute" in system


# --- reply parsing --------------------------------------------------------------


def test_a_clean_reply_parses():
    drafts = parse_reply(
        _reply([{"person": "Rajesh Sharma", "days": ["Mon"], "periods": [1, 2],
                 "whole_day": False, "strength": "hard", "quote": "no Monday mornings"}])
    )
    assert len(drafts) == 1
    assert drafts[0].person == "Rajesh Sharma"
    assert drafts[0].periods == (1, 2)
    assert drafts[0].strength == "hard"


def test_json_in_markdown_fences_still_parses():
    body = _reply([{"person": "Anita Nair", "days": ["Tue"], "whole_day": True}])
    drafts = parse_reply(f"```json\n{body}\n```")
    assert drafts[0].person == "Anita Nair"


def test_several_constraints_in_one_message():
    drafts = parse_reply(
        _reply([
            {"person": "Rajesh Sharma", "days": ["Mon"], "whole_day": True},
            {"person": "Anita Nair", "days": ["Tue"], "periods": [1]},
        ])
    )
    assert len(drafts) == 2


def test_an_unrecognised_strength_defaults_to_hard():
    """
    Defaulting to hard is the cautious direction: a hard block that should have
    been a preference gets caught by the feasibility check or the cap, whereas
    a preference that should have been hard silently fails to protect anyone.
    """
    drafts = parse_reply(_reply([{"person": "X", "days": ["Mon"], "strength": "maybe"}]))
    assert drafts[0].strength == "hard"


def test_unreadable_periods_become_empty_rather_than_crashing():
    drafts = parse_reply(
        _reply([{"person": "X", "days": ["Mon"], "periods": ["lunchtime"]}])
    )
    assert drafts[0].periods == ()


# --- the name guard ----------------------------------------------------------------


def test_a_name_the_model_supplied_rather_than_read_is_refused():
    """
    THE TEST THIS MODULE EXISTS FOR. The message says "Shrama"; the model
    returns "Rajesh Sharma" — a plausible correction, and exactly the behaviour
    a helpful model exhibits. But it has now disambiguated between two Sharmas
    on the user's behalf, and resolve_person would confirm that choice with
    total confidence because the name it is handed is exact.

    Refusing on provenance is the only place this can be caught.
    """
    instance = _school()
    result = interpret(
        _draft(person="Rajesh Sharma"),
        "Shrama can't teach Monday",
        instance,
        constraint_id="c1",
    )
    assert result.status == "rejected"
    assert "filled in rather than read from your words" in result.problems[0]


def test_a_name_actually_present_passes_the_provenance_check():
    instance = _school()
    result = interpret(
        _draft(person="Rajesh Sharma"),
        "Rajesh Sharma can't teach Monday",
        instance,
        constraint_id="c1",
    )
    assert result.status == "ok"
    assert result.person_id == "p1"


def test_a_title_in_the_message_does_not_break_provenance():
    """Compared on normalised words, so "Mrs. Sharma" matches "mrs sharma"."""
    instance = _school()
    result = interpret(
        _draft(person="Mrs Sharma"),
        "Mrs. Sharma cannot teach Monday",
        instance,
        constraint_id="c1",
    )
    # provenance passes; resolution is what then refuses, for the right reason
    assert result.status == "needs_confirmation"
    assert "ambiguous" in result.questions[0]


def test_an_empty_name_is_refused():
    result = interpret(
        _draft(person=""), "someone can't teach Monday", _school(), constraint_id="c1"
    )
    assert result.status == "rejected"


# --- resolution feeding through -------------------------------------------------------


def test_an_ambiguous_surname_asks_instead_of_choosing():
    instance = _school()
    result = interpret(
        _draft(person="Sharma"), "Sharma can't teach Monday", instance, constraint_id="c1"
    )
    assert result.status == "needs_confirmation"
    assert result.person_id is None
    assert "Rajesh Sharma" in result.questions[0]
    assert "Kavita Sharma" in result.questions[0]


def test_a_name_nobody_matches_asks_rather_than_guessing():
    instance = _school()
    result = interpret(
        _draft(person="Wittgenstein"),
        "Wittgenstein can't teach Monday",
        instance,
        constraint_id="c1",
    )
    assert result.status == "needs_confirmation"
    assert result.person_id is None


# --- time -------------------------------------------------------------------------------


def test_whole_day_covers_every_period_of_that_day():
    instance = _school()
    result = interpret(
        _draft(whole_day=True), "Rajesh Sharma can't teach Monday", instance,
        constraint_id="c1", check_feasibility=False,
    )
    assert result.status == "ok"
    assert result.rendered == "Mon all day"


def test_named_periods_cover_the_whole_period_not_just_its_first_atom():
    """
    A period is two atoms on this grid. Recording only the start would leave the
    second half of each period bookable, which is a silently weaker constraint
    than the one the teacher stated.
    """
    instance = _school()
    result = interpret(
        _draft(whole_day=False, periods=(3, 4)),
        "Rajesh Sharma can't teach Monday afternoon",
        instance, constraint_id="c1", check_feasibility=False,
    )
    assert result.status == "ok"
    assert result.rendered == "Mon periods 3-4"
    assert len(result.atoms) == 4          # two periods x two atoms


def test_a_day_the_institution_does_not_have_is_rejected_with_the_real_days():
    instance = _school()
    result = interpret(
        _draft(days=("Sunday",)), "Rajesh Sharma can't teach Sunday", instance,
        constraint_id="c1",
    )
    assert result.status == "rejected"
    assert "Mon" in result.problems[0] and "Tue" in result.problems[0]


def test_a_period_beyond_the_days_length_is_rejected():
    """
    Checked per day, not globally: period 7 may exist on Monday and not on a
    short Saturday, so this has to be a rejection rather than a silently empty
    constraint.
    """
    instance = _school()
    result = interpret(
        _draft(whole_day=False, periods=(7,)),
        "Rajesh Sharma can't teach Monday period 7",
        instance, constraint_id="c1",
    )
    assert result.status == "rejected"
    assert "4 periods" in result.problems[0]


def test_no_day_at_all_is_rejected():
    result = interpret(
        _draft(days=()), "Rajesh Sharma can't teach", _school(), constraint_id="c1"
    )
    assert result.status == "rejected"
    assert "no day" in result.problems[0]


# --- the policy and the oracle -------------------------------------------------------------


def test_a_third_hard_block_asks_rather_than_enforcing_silently():
    """
    The cap is a policy, and the right response is a question: the teacher may
    prefer to withdraw an earlier block rather than downgrade this one. Enforcing
    it silently would discard a stated need.
    """
    instance = _school([MONDAY_ON_FILE, TUESDAY_ON_FILE])
    result = interpret(
        _draft(days=("Mon",), whole_day=False, periods=(1,)),
        "Rajesh Sharma can't teach Monday period 1",
        instance, constraint_id="c3", max_hard_per_person=2,
    )
    assert result.status == "needs_confirmation"
    assert "limit is 2" in result.questions[0]
    assert result.constraint is not None      # carried, so it can be accepted later


def test_a_request_that_breaks_the_week_is_reported_with_its_conflict():
    """
    THE DEMO MOMENT. Monday is already blocked and Maths needs two sessions;
    blocking Tuesday as well leaves nowhere at all. The teacher is told while
    still looking at the form, and told WHICH requests collide rather than just
    "that doesn't work".
    """
    instance = _school([MONDAY_ON_FILE])
    result = interpret(
        _draft(days=("Tue",), whole_day=True),
        "Rajesh Sharma can't teach Tuesday either",
        instance, constraint_id="c-new",
    )
    assert result.status == "infeasible"
    assert result.constraint is not None
    assert "cannot all be met at once" in result.conflict
    assert "makes the timetable impossible" in result.render()


def test_a_harmless_request_is_accepted():
    instance = _school()
    result = interpret(
        _draft(days=("Mon",), whole_day=True),
        "Rajesh Sharma can't teach Monday",
        instance, constraint_id="c1",
    )
    assert result.status == "ok"
    assert "Recorded for Rajesh Sharma" in result.render()


def test_a_soft_preference_skips_the_feasibility_check():
    """
    A preference cannot make a timetable impossible — it is priced, not
    enforced — so paying for an oracle solve would be wasted work.
    """
    instance = _school([MONDAY_ON_FILE])
    result = interpret(
        _draft(days=("Tue",), whole_day=True, strength="soft"),
        "Rajesh Sharma would rather not teach Tuesday",
        instance, constraint_id="c-soft",
    )
    assert result.status == "ok"
    assert result.strength == "soft"


# --- end to end -----------------------------------------------------------------------------


def test_a_whole_message_is_read_and_accepted():
    instance = _school()
    client = FakeChatClient([
        _reply([{"person": "Rajesh Sharma", "days": ["Mon"], "whole_day": True,
                 "strength": "hard", "quote": "can't do Mondays"}])
    ])
    outcome = parse_constraints(
        "Rajesh Sharma can't do Mondays", instance, client
    )
    assert not outcome.fell_back
    assert len(outcome.accepted) == 1
    assert outcome.accepted[0].constraint.id == "parsed:0"


def test_the_model_is_given_the_message_and_the_week():
    instance = _school()
    client = FakeChatClient([_reply([])])
    parse_constraints("Anita Nair can't do Tuesdays", instance, client)
    system, user = client.prompts[0]
    assert "Anita Nair can't do Tuesdays" in user
    assert "Mon: periods 1-4" in user


def test_an_unreachable_model_falls_back_to_the_form():
    """
    Third guard, same as Phase 7b: degrade to more work for the user, never to
    a wrong constraint.
    """
    class Dead:
        def complete(self, system, user):
            raise LlmError("no key configured")

    outcome = parse_constraints("anything", _school(), Dead())
    assert outcome.fell_back
    assert "model unavailable" in outcome.fallback_reason
    assert "availability form" in outcome.render()


def test_an_unreadable_reply_falls_back():
    outcome = parse_constraints(
        "anything", _school(), FakeChatClient(["I think she means Friday"])
    )
    assert outcome.fell_back
    assert "unreadable reply" in outcome.fallback_reason


def test_a_message_with_no_availability_statement_falls_back():
    outcome = parse_constraints(
        "Good morning, hope you are well", _school(), FakeChatClient([_reply([])])
    )
    assert outcome.fell_back
    assert "no availability statement" in outcome.fallback_reason


def test_a_mixed_message_accepts_the_good_and_questions_the_rest():
    """
    One bad constraint must not discard a good one: they are separate requests
    that happened to arrive together.
    """
    instance = _school()
    client = FakeChatClient([
        _reply([
            {"person": "Rajesh Sharma", "days": ["Mon"], "whole_day": True},
            {"person": "Sharma", "days": ["Tue"], "whole_day": True},
        ])
    ])
    outcome = parse_constraints(
        "Rajesh Sharma can't do Mondays, and Sharma can't do Tuesdays",
        instance, client,
    )
    statuses = [i.status for i in outcome.interpretations]
    assert "ok" in statuses
    assert "needs_confirmation" in statuses


# --- folding into what is already on file ---------------------------------------------------


def test_accepted_constraints_are_coalesced_with_the_existing_ones():
    """
    "I can't do Mondays", arriving after "I can't do Monday period 1", must
    absorb the earlier request rather than sit beside it — otherwise a later
    conflict names two requests where there is one.
    """
    instance = _school([
        {"id": "c-old", "kind": "unavailable", "person": "p1", "days": ["Mon"],
         "periods": [1], "strength": "hard", "stated": "not Monday period 1"}
    ])
    client = FakeChatClient([
        _reply([{"person": "Rajesh Sharma", "days": ["Mon"], "whole_day": True}])
    ])
    outcome = parse_constraints(
        "Rajesh Sharma can't do Mondays at all", instance, client,
        check_feasibility=False,
    )
    assert len(outcome.accepted) == 1

    merged = merge_accepted(instance, outcome)
    assert len(merged) == 1
    assert len(instance.constraints) == 1      # the instance itself is untouched


def test_merging_a_different_persons_request_keeps_both():
    instance = _school([MONDAY_ON_FILE])
    client = FakeChatClient([
        _reply([{"person": "Anita Nair", "days": ["Mon"], "whole_day": True}])
    ])
    outcome = parse_constraints(
        "Anita Nair can't do Mondays", instance, client, check_feasibility=False
    )
    merged = merge_accepted(instance, outcome)
    assert len(merged) == 2
    assert {c.course_id for c in merged} == {"p1", "p3"}


def test_render_never_claims_acceptance_it_did_not_grant():
    instance = _school()
    for draft, text in (
        (_draft(person="Sharma"), "Sharma can't teach Monday"),
        (_draft(days=("Sunday",)), "Rajesh Sharma can't teach Sunday"),
        (_draft(person="Rajesh Sharma"), "Shrama can't teach Monday"),
    ):
        result = interpret(draft, text, instance, constraint_id="c1")
        assert not result.accepted
        assert "Recorded for" not in result.render()

# ==========================================================================
# FIRST PERSON — how a teacher actually writes their own availability
# ==========================================================================
#
# FOUND ON THE LIVE SITE. Anita Desai typed "I cannot teach on Wednesday
# afternoons" and was told it could not be understood.
#
# The cause was a collision between two correct rules. The prompt says to copy
# the person's name exactly from the message and never to supply one; that rule
# is what stops a model attributing a request to whoever it thinks was meant.
# But a teacher writing about themselves puts NO name in the message, so the
# model must supply one, and the guard refused whatever it supplied.
#
# Worse, the module docstring had been using "I can't do Fridays" as an example
# for weeks, so the design clearly intended first person; nothing implemented it.
#
# The fix hands the parser exactly one name -- the sender's, from the signed
# token -- and exempts that single name from the verbatim rule when the message
# is in the first person. The exemption can only ever produce the sender's own
# name, so the worst it permits is somebody blocking themselves.

SPEAKER = "Anita Nair"      # on this roster, and an admin who also teaches


def first_person_reply(person: str, day: str = "Tue") -> str:
    # Tue, because this fixture's week is Mon and Tue only.
    return _reply([{
        "person": person, "days": [day], "periods": [3, 4],
        "whole_day": False, "strength": "hard",
        "quote": "cannot teach on Tuesday afternoons",
    }])


def test_a_teacher_writing_in_the_first_person_is_understood():
    """The exact sentence that failed on the live site."""
    client = FakeChatClient([first_person_reply(SPEAKER)])
    outcome = parse_constraints(
        "I cannot teach on Tuesday afternoons", _school(), client,
        speaker=SPEAKER, check_feasibility=False,
    )

    assert not outcome.fell_back, outcome.fallback_reason
    assert len(outcome.interpretations) == 1
    accepted = outcome.interpretations[0]
    assert accepted.status == "ok", accepted.problems   # ok | needs_confirmation | infeasible | rejected
    assert accepted.person_id == "p3"


def test_the_same_sentence_without_a_speaker_is_still_refused():
    """
    THE GUARD IS INTACT. With no speaker there is nothing the name can be checked
    against, so a model-supplied name must still be refused exactly as before --
    otherwise the fix would have quietly removed the protection it is built on.
    """
    client = FakeChatClient([first_person_reply(SPEAKER)])
    outcome = parse_constraints(
        "I cannot teach on Tuesday afternoons", _school(), client,
        check_feasibility=False,
    )

    assert outcome.interpretations[0].status == "rejected"
    assert any("filled in rather than read from your words" in p
               for p in outcome.interpretations[0].problems)


def test_the_exemption_does_not_cover_a_name_that_is_not_the_speaker():
    """
    THE ATTACK THIS MUST NOT ALLOW. A sender whose model output names somebody
    else gets no exemption at all: the name has to be in the message, as before.
    Without this the whole verbatim rule would be bypassable by writing one "I".
    """
    client = FakeChatClient([first_person_reply("Rajesh Sharma")])
    outcome = parse_constraints(
        "I cannot teach on Tuesday afternoons", _school(), client,
        speaker=SPEAKER, check_feasibility=False,
    )

    assert outcome.interpretations[0].status == "rejected"
    assert any("filled in rather than read from your words" in p
               for p in outcome.interpretations[0].problems)


def test_a_message_in_the_third_person_gets_no_exemption_either():
    """
    "Anita Desai cannot teach Wednesday" names her, so it takes the ordinary
    verbatim path -- the exemption is for sentences with no name in them. A
    message with neither a name nor a first-person word gets nothing.
    """
    client = FakeChatClient([first_person_reply(SPEAKER)])
    outcome = parse_constraints(
        "the afternoon slot will not work", _school(), client,
        speaker=SPEAKER, check_feasibility=False,
    )

    assert outcome.interpretations[0].status == "rejected"


def test_the_speaker_is_matched_without_regard_to_case_or_spacing():
    client = FakeChatClient([first_person_reply("  anita nair ")])
    outcome = parse_constraints(
        "I cannot teach on Tuesday afternoons", _school(), client,
        speaker=SPEAKER, check_feasibility=False,
    )

    assert outcome.interpretations[0].status == "ok"


def test_only_whole_words_count_as_speaking_of_oneself():
    """
    A closed list of whole words, because a looser test would match the "i" in
    almost anything. "Vikram" contains no first-person word; "my colleague" is
    deliberately excluded from the list even though it contains "my"... which it
    does not, as a whole word, in "myself" or "my" alone -- so this pins exactly
    which strings qualify.
    """
    assert speaks_of_self("I cannot teach Wednesday")
    assert speaks_of_self("my afternoons are gone")
    assert speaks_of_self("I'm away on Monday")
    assert speaks_of_self("Wednesday does not work for me")

    assert not speaks_of_self("Rajesh Sharma cannot teach Monday")
    assert not speaks_of_self("the lab is unavailable")
    assert not speaks_of_self("Mia cannot do Fridays")


def test_the_prompt_names_the_sender_and_still_withholds_the_roster():
    """
    ONE name, not a staff list. The whole design rests on the model being unable
    to disambiguate a colleague's name on its own; handing it the sender's name
    must not become handing it everybody's.
    """
    _system, user = build_prompt(
        "I cannot teach Tuesday afternoons", _school(), speaker=SPEAKER
    )

    assert SPEAKER in user
    assert "first person" in user
    assert "Rajesh" not in user, "the roster must stay withheld"


def test_without_a_speaker_the_prompt_says_nothing_about_one():
    _system, user = build_prompt("I cannot teach Tuesday afternoons", _school())
    assert "sent by" not in user


# ==========================================================================
# SOFT MEANS SOFT
# ==========================================================================
#
# FOUND ON THE LIVE SITE. Anita Desai submitted "I would prefer not to teach
# Monday mornings" and was told, correctly, that it was recorded as (soft).
# What was stored was a constraint described as "cannot teach Mon periods 1-2"
# whose forbidden_atoms blocked those periods absolutely, with no strength
# field anywhere on it. The solver could not have told a preference from a
# refusal even in principle.
#
# Three separate consequences, all from one root -- strength was reported to
# the teacher and then discarded:
#
#   1. a preference blocked atoms outright, so a politely phrased request was
#      MORE restrictive than a blunt one;
#   2. preferences counted against the two-hard-block limit, so three mild
#      requests locked a teacher out while two blunt ones did not;
#   3. the limit's message said "3 hard blocks" when one of them was a
#      preference -- which is how it was noticed.
#
# This is the Session 8 shape again: a request accepted, reported recorded, and
# then treated as something other than what the reply said.

def soft_reply(person: str = "Anita Nair", day: str = "Mon", periods=(1, 2)) -> str:
    return _reply([{
        "person": person, "days": [day], "periods": list(periods),
        "whole_day": False, "strength": "soft",
        "quote": "would prefer not to teach Monday mornings",
    }])


def hard_reply(person: str = "Anita Nair", day: str = "Tue", periods=(1,)) -> str:
    return _reply([{
        "person": person, "days": [day], "periods": list(periods),
        "whole_day": False, "strength": "hard",
        "quote": "cannot teach Tuesday period 1",
    }])


def test_a_preference_is_stored_as_a_preference_not_a_refusal():
    instance = _school()
    client = FakeChatClient([soft_reply()])
    outcome = parse_constraints(
        "I would prefer not to teach Monday mornings", instance, client,
        speaker="Anita Nair", check_feasibility=False,
    )
    stored = outcome.interpretations[0].constraint

    assert outcome.interpretations[0].strength == "soft"
    assert stored.strength == "soft"
    assert stored.is_hard is False
    assert "would prefer not to" in stored.description
    assert "cannot teach" not in stored.description, (
        "the stored description contradicted the word the teacher was given"
    )


def test_a_preference_removes_nothing_from_the_solver_s_domain():
    """
    THE TEST THAT MATTERS. A preference that narrowed a domain would be a
    refusal wearing a softer word: it could make a week infeasible, and it
    would surface in a conflict report as a cause the teacher never intended.
    """
    instance = _school()
    before = {
        event_id: len(event.allowed_atoms)
        for event_id, event in problem_with(instance, [], frozenset()).events.items()
    }

    # RAJESH, who is the only person on this fixture who teaches. My first
    # version put the preference on Anita, who teaches nothing -- so no event
    # could change whatever the code did, and the test passed against a
    # deliberately broken build. A fixture that cannot trigger the behaviour it
    # names is not a test. (Third time in this project; see the build log.)
    outcome = parse_constraints(
        "I would prefer not to teach Monday mornings", instance,
        FakeChatClient([soft_reply(person="Rajesh Sharma")]),
        speaker="Rajesh Sharma", check_feasibility=False,
    )
    kept = list(merge_accepted(instance, outcome))
    after = {
        event_id: len(event.allowed_atoms)
        for event_id, event in problem_with(
            instance, kept, frozenset(c.id for c in kept)
        ).events.items()
    }

    assert kept, "the preference must still be recorded"
    assert after == before, "a preference forbade atoms"

    # GUARD THE GUARD: the same atoms as a HARD block must move this fixture,
    # or "nothing changed" proves nothing.
    hard = parse_constraints(
        "I cannot teach Monday mornings", instance,
        FakeChatClient([hard_reply(person="Rajesh Sharma", day="Mon", periods=(1, 2))]),
        speaker="Rajesh Sharma", check_feasibility=False,
    )
    both = list(merge_accepted(instance, hard))
    moved = problem_with(instance, both, frozenset(c.id for c in both)).events
    assert any(len(moved[e].allowed_atoms) < before[e] for e in before), (
        "this fixture cannot be changed by any constraint, so the test above is inert"
    )


def test_a_refusal_still_removes_exactly_its_own_atoms():
    """
    The other half: making soft harmless must not make hard harmless.

    RAJESH, not Anita. On this fixture only Rajesh Sharma teaches anything, so
    a constraint on anyone else forbids nothing and the test would pass against
    a broken implementation -- which is how my first version of it passed
    nothing at all.
    """
    instance = _school()
    before = {
        event_id: len(event.allowed_atoms)
        for event_id, event in problem_with(instance, [], frozenset()).events.items()
    }

    outcome = parse_constraints(
        "I cannot teach Tuesday period 1", instance,
        FakeChatClient([hard_reply(person="Rajesh Sharma")]),
        speaker="Rajesh Sharma", check_feasibility=False,
    )
    kept = list(merge_accepted(instance, outcome))
    after = problem_with(instance, kept, frozenset(c.id for c in kept)).events

    assert kept[0].is_hard
    hit = [e for e in before if len(after[e].allowed_atoms) < before[e]]
    assert hit, "a refusal forbade nothing"


def test_a_constraint_with_no_strength_given_is_hard():
    """
    Backward compatibility, and the safe default. Every constraint read from a
    schema file, and every one built before the field existed, must keep the
    meaning it already had -- defaulting to soft would silently unblock real
    refusals.
    """
    bare = RelaxableConstraint(
        id="c1", kind="unavailability", description="x cannot teach Mon",
        course_id="p3", forbidden_atoms=frozenset({0, 1}),
    )
    assert bare.strength == "hard"
    assert bare.is_hard is True


def test_preferences_do_not_count_against_the_hard_block_limit():
    """
    A teacher who phrases three requests politely was locked out after two,
    while one who phrased them bluntly was not. Backwards, and the message said
    "3 hard blocks" when one was a preference.
    """
    instance = _school()

    for reply in (soft_reply(periods=(1,)), soft_reply(day="Tue", periods=(2,)),
                  soft_reply(day="Mon", periods=(3,))):
        outcome = parse_constraints(
            "I would prefer not to teach then", instance, FakeChatClient([reply]),
            speaker="Anita Nair", check_feasibility=False,
        )
        instance.constraints = list(merge_accepted(instance, outcome))

    assert len([c for c in instance.constraints if not c.is_hard]) >= 1

    # Three preferences on file; a first HARD block must still be allowed.
    outcome = parse_constraints(
        "I cannot teach Tuesday period 1", instance, FakeChatClient([hard_reply()]),
        speaker="Anita Nair", check_feasibility=False,
    )
    assert outcome.interpretations[0].status == "ok", (
        outcome.interpretations[0].questions or outcome.interpretations[0].problems
    )


def test_the_limit_still_counts_real_refusals():
    """The guard must not have been removed, only corrected."""
    instance = _school()
    # Mon and Tue only: this fixture's week has no Wednesday, and asking for one
    # is rejected long before the limit is ever consulted.
    for day, period in (("Mon", 1), ("Tue", 2), ("Mon", 3)):
        outcome = parse_constraints(
            f"I cannot teach {day} period {period}", instance,
            FakeChatClient([hard_reply(day=day, periods=(period,))]),
            speaker="Anita Nair", check_feasibility=False,
        )
        last = outcome.interpretations[0]
        if outcome.accepted:
            instance.constraints = list(merge_accepted(instance, outcome))

    assert last.status == "needs_confirmation", "the third hard block was not questioned"
    assert "hard blocks" in " ".join(last.questions)


def test_week_help_names_a_day_the_school_does_not_run():
    """
    FOUND IN THE LIVE WALKTHROUGH. "I cannot teach on Friday" in a school that
    runs Monday to Wednesday answered "Nothing was understood from that."

    The sentence was understood perfectly well. The Friday does not exist, and
    only the server knew that -- the page's message was a client-side fallback
    with no knowledge of the institution at all.
    """
    from llm.parse import week_help

    inst = _greenfield()
    said = week_help("I cannot teach on Friday", inst)
    assert "Fri" in said
    assert "does not run" in said
    assert "Mon, Tue, Wed" in said


def test_week_help_names_a_period_past_the_end_of_the_day():
    from llm.parse import week_help

    inst = _greenfield()
    said = week_help("I cannot teach period 9", inst)
    assert "no period 9" in said
    assert "period 4" in said


def test_week_help_still_describes_the_week_when_nothing_is_recognisable():
    """`banana` names no day and no period, so there is nothing to correct --
    but the week itself is still the useful thing to say."""
    from llm.parse import week_help

    said = week_help("banana", _greenfield())
    assert "Mon, Tue, Wed" in said and "periods 1-4" in said
    assert "does not run" not in said


def test_week_help_is_silent_about_days_the_school_does_run():
    """A sentence naming only real days must not be told anything is wrong with
    them -- the guard-the-guard assertion, since a message that cries wolf on a
    valid day is worse than the generic one it replaced."""
    from llm.parse import week_help

    said = week_help("I cannot teach Monday or Wednesday", _greenfield())
    assert "does not run" not in said
    assert "no period" not in said


def _greenfield():
    import json
    from pathlib import Path

    from core.schema import parse_institution_text

    raw = json.loads(
        Path("examples/greenfield-school.json").read_text(encoding="utf-8")
    )
    return parse_institution_text(json.dumps(raw.get("institution", raw)))