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
from llm.parse import (
    Draft,
    build_prompt,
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
    assert "does not appear in the message" in result.problems[0]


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