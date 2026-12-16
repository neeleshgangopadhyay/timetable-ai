"""
Tests for deterministic name resolution (Phase 7a.2).

The one that matters most is test_two_people_with_the_same_surname_are_ambiguous.
Everything else here is about matching well; that one is about refusing to match
when matching would be a guess. A roster with two Sharmas must produce a
question, because a constraint bound to the wrong teacher is undetectable —
the timetable stays feasible, every hard check passes, and the error surfaces
in week one of term.
"""

import pytest

from core.resolve import (
    ACCEPT_THRESHOLD,
    Resolution,
    edit_distance,
    normalise,
    resolve_person,
    score_name,
    tokens,
)


class _Person:
    """Structural stand-in: resolve_person only needs `.name`."""

    def __init__(self, name: str) -> None:
        self.name = name


ROSTER = {
    "p1": _Person("Rajesh Sharma"),
    "p2": _Person("Anita Nair"),
    "p3": _Person("Kuldeep Das"),
}

TWO_SHARMAS = {
    "p1": _Person("Rajesh Sharma"),
    "p2": _Person("Kavita Sharma"),
    "p3": _Person("Anita Nair"),
}


# --- edit distance -----------------------------------------------------------


def test_identical_strings_cost_nothing():
    assert edit_distance("sharma", "sharma") == 0


def test_empty_string_costs_the_whole_other_one():
    assert edit_distance("", "nair") == 4
    assert edit_distance("nair", "") == 4


def test_single_substitution_insertion_and_deletion():
    assert edit_distance("nair", "nait") == 1
    assert edit_distance("nair", "naire") == 1
    assert edit_distance("naire", "nair") == 1


def test_a_transposition_costs_one_not_two():
    """
    The reason this is optimal string alignment and not plain Levenshtein.
    Transposed letters are the commonest typing error, and plain Levenshtein
    charges two edits for one slip — enough to push a real teacher under the
    acceptance threshold and turn a near miss into a stranger.
    """
    assert edit_distance("shrama", "sharma") == 1
    assert edit_distance("naimrani", "nairmani") == 1


def test_the_cutoff_stops_early_without_changing_near_answers():
    """
    Below the cutoff the answer must be exact; above it, only the fact that it
    exceeded matters. The row minimum never decreases, so once it passes the
    cutoff no later row can come back under it.
    """
    assert edit_distance("sharma", "sharmb", max_distance=3) == 1
    assert edit_distance("sharma", "wittgenstein", max_distance=3) > 3


def test_distance_is_symmetric():
    for a, b in (("sharma", "shrama"), ("nair", "naire"), ("das", "")):
        assert edit_distance(a, b) == edit_distance(b, a)


# --- normalisation -------------------------------------------------------------


def test_honorifics_and_punctuation_are_stripped():
    """
    A title carries no identity and varies by who is typing. Keeping it would
    make "Mrs Sharma" and "Dr Sharma" look like two people, and make either a
    poor match for a roster that just says "R. Sharma".
    """
    assert normalise("Mrs. Sharma") == "sharma"
    assert normalise("Dr R. Sharma") == "r sharma"
    assert normalise("Prof. Anita Nair") == "anita nair"
    assert normalise("Smt Kavita Sharma") == "kavita sharma"


def test_case_and_spacing_do_not_matter():
    assert normalise("  RAJESH   sharma ") == "rajesh sharma"
    assert tokens("Rajesh  Sharma") == ("rajesh", "sharma")


def test_a_name_that_is_only_a_title_normalises_to_nothing():
    assert normalise("Dr.") == ""
    assert score_name("Dr.", "Rajesh Sharma")[0] == 0.0


# --- scoring --------------------------------------------------------------------


def test_exact_name_scores_one():
    assert score_name("Rajesh Sharma", "Rajesh Sharma")[0] == 1.0
    assert score_name("rajesh sharma", "Rajesh Sharma")[0] == 1.0


def test_an_initial_matches_the_spelled_out_name():
    """
    A staff roster and the person it describes very often disagree about
    whether to spell out a first name. "R. Sharma" and "Rajesh Sharma" are one
    person, and treating them as two is the most common way this would fail in
    an actual school.
    """
    score, reason = score_name("R. Sharma", "Rajesh Sharma")
    assert score >= 0.95
    assert reason == "same name words"


def test_reordered_name_words_still_match():
    score, reason = score_name("Sharma, Rajesh", "Rajesh Sharma")
    assert score >= 0.95
    assert reason == "same name words"


def test_a_surname_alone_scores_below_a_full_name():
    """
    One word out of two identifies a person less well than two out of two, and
    that gap is exactly what the ambiguity guard reads.
    """
    partial, _ = score_name("Sharma", "Rajesh Sharma")
    full, _ = score_name("Rajesh Sharma", "Rajesh Sharma")
    assert partial < full
    assert partial >= ACCEPT_THRESHOLD


def test_an_approximate_spelling_never_outranks_a_real_word_match():
    """
    Tier 4 is capped below tier 3 deliberately: a guessed spelling must not
    beat a word that actually matched, or a typo would be able to steer the
    resolution away from the person it was aimed at.
    """
    typo, typo_reason = score_name("Shrama", "Rajesh Sharma")
    contained, contained_reason = score_name("Sharma", "Rajesh Sharma")
    assert typo_reason == "approximate spelling"
    assert contained_reason == "name words contained"
    assert typo < contained


def test_an_unrelated_name_scores_near_zero():
    score, _ = score_name("Wittgenstein", "Anita Nair")
    assert score < 0.4


# --- resolution -------------------------------------------------------------------


def test_an_exact_id_short_circuits_everything():
    """Ids come from the system itself; there is nothing to guess about."""
    result = resolve_person("p2", ROSTER)
    assert result.is_resolved
    assert result.person_id == "p2"
    assert result.candidates[0].reason == "exact id"


def test_a_full_name_resolves():
    result = resolve_person("Rajesh Sharma", ROSTER)
    assert result.is_resolved
    assert result.person_id == "p1"


def test_a_title_and_surname_resolve_when_unique():
    result = resolve_person("Mrs Sharma", ROSTER)
    assert result.is_resolved
    assert result.person_id == "p1"


def test_an_initial_resolves():
    result = resolve_person("R. Sharma", ROSTER)
    assert result.is_resolved
    assert result.person_id == "p1"


def test_two_people_with_the_same_surname_are_ambiguous():
    """
    THE TEST. Both Sharmas match "Sharma" equally well, so choosing between
    them would be a coin flip, and a coin flip here is undetectable downstream:
    the timetable stays feasible and every hard check passes while the wrong
    teacher's Friday is blocked.

    Asking costs one round trip. Guessing costs a term.
    """
    result = resolve_person("Sharma", TWO_SHARMAS)
    assert result.status == "ambiguous"
    assert result.person_id is None
    returned = {c.person_id for c in result.candidates}
    assert returned == {"p1", "p2"}
    assert "did you mean" in result.render()


def test_a_first_name_disambiguates_two_surnames():
    """The flip side: once the query pins the person down, it resolves."""
    assert resolve_person("Kavita Sharma", TWO_SHARMAS).person_id == "p2"
    assert resolve_person("Rajesh Sharma", TWO_SHARMAS).person_id == "p1"


def test_an_unknown_name_is_refused_but_still_offers_the_closest():
    """
    Refusing is not the same as having nothing to say. The caller shows these
    to a human as "did you mean…?", which is a question somebody can answer.
    """
    result = resolve_person("Shrama", ROSTER)
    assert result.status == "unknown"
    assert result.person_id is None
    assert result.candidates
    assert result.candidates[0].person_id == "p1"
    assert "Closest" in result.render()


def test_a_completely_unrelated_name_matches_nobody():
    result = resolve_person("Wittgenstein", ROSTER)
    assert result.status == "unknown"
    assert result.person_id is None


def test_an_empty_query_is_refused_rather_than_matched():
    for query in ("", "   "):
        result = resolve_person(query, ROSTER)
        assert result.status == "unknown"
        assert result.detail == "empty name"


def test_an_empty_roster_refuses_without_crashing():
    result = resolve_person("Sharma", {})
    assert result.status == "unknown"
    assert result.candidates == ()


def test_resolution_is_deterministic_for_tied_scores():
    """
    Two identically-named people must tie the same way every run, or the same
    input would produce different questions on different days.
    """
    roster = {"pb": _Person("Same Name"), "pa": _Person("Same Name")}
    first = resolve_person("Same Name", roster)
    second = resolve_person("Same Name", roster)
    assert first.status == second.status == "ambiguous"
    assert [c.person_id for c in first.candidates] == [
        c.person_id for c in second.candidates
    ]


def test_tightening_the_margin_turns_ambiguity_into_a_decision():
    """
    The guard is a policy, not a law, and the policy is visible and adjustable.
    With no margin at all the leader wins outright — which is precisely the
    behaviour the default margin exists to prevent.
    """
    lax = resolve_person("Sharma", TWO_SHARMAS, ambiguity_margin=0.0)
    assert lax.is_resolved
    strict = resolve_person("Sharma", TWO_SHARMAS)
    assert strict.status == "ambiguous"


def test_raising_the_threshold_refuses_a_partial_match():
    assert resolve_person("Sharma", ROSTER).is_resolved
    assert resolve_person("Sharma", ROSTER, accept_threshold=0.99).status == "unknown"


def test_render_never_claims_a_person_it_did_not_pick():
    for query in ("Sharma", "Shrama", "Wittgenstein", ""):
        result: Resolution = resolve_person(query, TWO_SHARMAS)
        rendered = result.render()
        if not result.is_resolved:
            assert "->" not in rendered