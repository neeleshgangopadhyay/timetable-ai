"""
Day names a human would write, resolved to the ones an institution uses.

FOUND BY USING IT. A teacher typed *"Rajesh Sharma cannot teach on Friday
afternoons"* on the deployed instance and was told:

    'Friday' is not one of Fri, Mon, Thu, Tue, Wed

True, and useless. The parse prompt already lists an institution's exact day
names and instructs the model to use only those; the model copied "Friday" out
of the teacher's own sentence instead. **A prompt instruction is a request; a
deterministic match is a guarantee**, so the guarantee is in the resolver.

AND IT STILL REFUSES WHAT IT CANNOT RESOLVE, which is the half worth testing
hardest. A prefix that fits more than one day returns None rather than a guess:
in a week with Saturday and Sunday, "S" names neither, and quietly picking one
would block the wrong day of somebody's week.

ONE IMPLEMENTATION. The schema reader and the English parser both call it. The
same rule written twice is how the period-versus-atom adjacency bug reached two
modules before anyone noticed, so these tests cover all three entry points:
the resolver, a drafted fixed block, and a drafted constraint.
"""

import json

import pytest

from core.schema import (
    SchemaError,
    day_candidates,
    parse_institution,
    resolve_day_name,
)

WEEK = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4}
WEEKEND = {"Mon": 0, "Sat": 1, "Sun": 2}
WRITTEN_OUT = {"Monday": 0, "Tuesday": 1, "Friday": 2}

SCHOOL = {
    "institution": {"name": "Day Name School", "type": "school"},
    "grid": {"day_start": "09:00", "period_minutes": 60,
             "days": [{"name": "Mon", "periods": 4}, {"name": "Tue", "periods": 4},
                      {"name": "Fri", "periods": 4}],
             "breaks": []},
    "people": [{"id": "t1", "name": "Rajesh Sharma", "roles": ["teacher"]},
               {"id": "t2", "name": "Meera Iyer", "roles": ["teacher"]}],
    "rooms": [{"id": "r1", "name": "Room 1", "kind": "classroom", "capacity": 45},
              {"id": "hall", "name": "Hall", "kind": "hall", "capacity": 300}],
    "groups": [{"id": "g9", "name": "Class 9A", "size": 40}],
    "activities": [{"id": "m9", "subject": "Mathematics", "teacher": "t1",
                    "group": "g9", "sessions": 3, "duration_periods": 1}],
}


def school(**extra) -> dict:
    payload = json.loads(json.dumps(SCHOOL))
    payload.update(extra)
    return payload


# --- 1. the resolver ------------------------------------------------------


@pytest.mark.parametrize("written", ["Fri", "Friday", "friday", "FRIDAY", " Fri ", "  friday"])
def test_a_day_is_found_however_it_is_written(written):
    assert resolve_day_name(written, WEEK) == 4


def test_a_short_name_resolves_against_a_week_written_out_in_full():
    """Neither side is assumed to be the longer one: a week may be written either way."""
    assert resolve_day_name("Fri", WRITTEN_OUT) == 2
    assert resolve_day_name("Mon", WRITTEN_OUT) == 0


def test_an_exact_match_wins_without_any_guessing():
    assert resolve_day_name("Mon", WEEK) == 0


def test_a_prefix_fitting_two_days_resolves_to_neither():
    """
    THE HALF THAT MATTERS. Guessing between Saturday and Sunday would silently
    block the wrong day of a teacher's week, and nothing downstream could tell.
    """
    assert resolve_day_name("S", WEEKEND) is None
    assert day_candidates("S", WEEKEND) == ["Sat", "Sun"]


def test_a_day_that_is_not_in_the_week_resolves_to_nothing():
    assert resolve_day_name("Caturday", WEEK) is None
    assert day_candidates("Caturday", WEEK) == []


def test_an_empty_name_resolves_to_nothing_rather_than_the_first_day():
    assert resolve_day_name("", WEEK) is None
    assert resolve_day_name("   ", WEEK) is None


def test_the_resolver_never_returns_a_day_outside_the_week():
    for written in ("Fri", "Friday", "x", "", "S", "Mond"):
        got = resolve_day_name(written, WEEK)
        assert got is None or got in WEEK.values()


# --- 2. a drafted fixed block --------------------------------------------


def test_a_fixed_block_may_name_the_day_in_full():
    payload = school(fixed_blocks=[{
        "id": "assembly", "name": "Assembly", "day": "Monday", "period": 1,
        "groups": ["g9"], "people": ["t1"], "room": "hall",
    }])
    instance = parse_institution(payload)
    assert "fixed:assembly" in instance.problem.events


def test_a_fixed_block_on_a_day_that_does_not_exist_is_still_refused():
    payload = school(fixed_blocks=[{
        "id": "assembly", "name": "Assembly", "day": "Caturday", "period": 1,
        "groups": ["g9"], "people": ["t1"], "room": "hall",
    }])
    with pytest.raises(SchemaError, match="Caturday"):
        parse_institution(payload)


def test_an_ambiguous_fixed_block_day_names_both_candidates():
    payload = school()
    payload["grid"]["days"] = [{"name": "Sat", "periods": 4}, {"name": "Sun", "periods": 4}]
    payload["activities"][0]["sessions"] = 1
    payload["fixed_blocks"] = [{
        "id": "assembly", "name": "Assembly", "day": "S", "period": 1,
        "groups": ["g9"], "people": ["t1"], "room": "hall",
    }]
    with pytest.raises(SchemaError, match="could mean Sat or Sun"):
        parse_institution(payload)


# --- 3. a drafted constraint ---------------------------------------------


def test_a_constraint_may_name_the_day_in_full():
    payload = school(constraints=[
        {"id": "req-1", "person": "t1", "days": ["Friday"]},
    ])
    instance = parse_institution(payload)
    assert len(instance.constraints) == 1
    # and it actually narrowed the week rather than being merely recorded
    assert instance.constraints[0].forbidden_atoms


def test_a_constraint_naming_a_day_that_does_not_exist_is_refused():
    payload = school(constraints=[
        {"id": "req-1", "person": "t1", "days": ["Caturday"]},
    ])
    with pytest.raises(SchemaError, match="Caturday"):
        parse_institution(payload)


def test_a_constraint_written_in_full_blocks_the_same_atoms_as_the_short_form():
    """
    The two spellings must mean the same thing, not merely both be accepted.
    Accepting a request and then blocking a different day is the failure this
    whole area is arranged to avoid.
    """
    long_form = parse_institution(school(constraints=[
        {"id": "req-1", "person": "t1", "days": ["Friday"]}]))
    short_form = parse_institution(school(constraints=[
        {"id": "req-1", "person": "t1", "days": ["Fri"]}]))

    assert (long_form.constraints[0].forbidden_atoms
            == short_form.constraints[0].forbidden_atoms)