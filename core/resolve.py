"""
Resolving a typed name to a person — deterministically, and never by guessing.

WHY THIS IS NOT THE LANGUAGE MODEL'S JOB. Phase 7a.3 will ask a model to turn
"Mrs Sharma can't teach Friday afternoons" into a structured constraint. The
model is good at the *shape* of that sentence and has no business deciding
*who* Mrs Sharma is. If it binds the constraint to the wrong person, nothing
downstream can detect it: the timetable is still feasible, still optimal, still
passes every hard check — it simply blocks the wrong teacher's Friday, and the
first anyone hears of it is in week one of term.

So the model emits a name and this module decides, with three possible answers
rather than two:

    resolved   exactly one person is a clear match
    ambiguous  two or more are close enough that choosing would be a coin flip
    unknown    nothing matches well enough to act on

**`ambiguous` is the whole point.** A roster with two Sharmas is not a failure
of this function; picking one of them silently would be. Asking "did you mean
R. Sharma or K. Sharma?" costs one round trip and is the only honest answer.
This is the same shape as Phase 6's `undecided`: a procedure that can fail to
decide must be able to SAY it failed to decide, because a confident wrong
answer is worse than no answer.

THE ALGORITHM, in tiers, cheapest and most certain first:

  1. exact id, or exact normalised name                     -> 1.00
  2. the same name words, allowing initials                 -> 0.95
     ("R. Sharma" and "Rajesh Sharma" are one person; a roster written one way
     and a teacher typing it the other is the normal case, not an edge case)
  3. every typed word found among the name's words          -> 0.85-0.95
     ("Sharma" inside "R. Sharma", scored by how much of the name it pins down)
  4. approximate spelling, by edit distance                 -> scaled

Tier 4 uses **optimal string alignment** rather than plain Levenshtein, because
it counts a transposition as one edit instead of two, and transposed letters are
the most common typing error there is — "Shrama" for "Sharma" should look like a
near miss, not like a different name.

The distance is computed with two rows instead of a full table, so space is
O(min(m, n)) rather than O(mn), with an early cutoff: once every entry in the
current row exceeds the distance we care about, no later row can come back under
it, so the walk stops. Names are short, so this is not about asymptotics — it is
because a roster of 200 staff is scored on every lookup and the cutoff turns most
of those comparisons into a few cells instead of a few hundred.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Titles carry no identity and vary by who is typing, so they are stripped
# before anything is compared. Keeping them would make "Mrs Sharma" and
# "Dr Sharma" look like different people, and "Mrs Sharma" a poor match for a
# roster that just says "R. Sharma".
HONORIFICS = frozenset(
    {
        "mr", "mrs", "ms", "miss", "mx",
        "dr", "doctor", "prof", "professor",
        "sir", "madam", "maam",
        "shri", "shrimati", "smt", "kumari", "sri",
        "fr", "father", "sister", "sr", "rev",
    }
)

ACCEPT_THRESHOLD = 0.80
"""Below this nothing is resolved. Deliberately high: asking is cheap, a
mis-attributed constraint is not."""

AMBIGUITY_MARGIN = 0.08
"""If the runner-up is within this of the leader, refuse and list both. A roster
with two Sharmas must produce a question, not a coin flip."""


def normalise(text: str) -> str:
    """Lowercase, strip punctuation and honorifics, collapse whitespace."""
    lowered = re.sub(r"[^\w\s]", " ", text.lower())
    words = [w for w in lowered.split() if w and w not in HONORIFICS]
    return " ".join(words)


def tokens(text: str) -> tuple[str, ...]:
    """Normalised words, order preserved, duplicates kept."""
    normalised = normalise(text)
    return tuple(normalised.split()) if normalised else ()


def edit_distance(left: str, right: str, max_distance: int | None = None) -> int:
    """
    Optimal string alignment distance: insert, delete, substitute, transpose.

    Transposition is the reason this is not plain Levenshtein. "Shrama" for
    "Sharma" is one slip of the fingers and plain Levenshtein charges two edits
    for it, which is enough to push a real teacher below the acceptance
    threshold. OSA counts it as one.

    (OSA is the restricted variant: it does not allow a substring to be edited
    and then transposed again. True Damerau-Levenshtein handles that and needs a
    full table plus an alphabet-sized index. For names the restriction never
    bites, and the memory saving is worth having when scoring a whole roster.)

    `max_distance` is a cutoff, not a hint: the row minimum never decreases as
    the walk proceeds, so once it exceeds the cutoff the answer can only get
    worse and the walk stops.
    """
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)

    # Index the shorter string across the row so the rows stay small.
    if len(left) > len(right):
        left, right = right, left

    previous_previous: list[int] | None = None
    previous = list(range(len(left) + 1))

    for j, right_char in enumerate(right, start=1):
        current = [j] + [0] * len(left)
        row_minimum = j

        for i, left_char in enumerate(left, start=1):
            cost = 0 if left_char == right_char else 1
            value = min(
                previous[i] + 1,          # delete
                current[i - 1] + 1,       # insert
                previous[i - 1] + cost,   # substitute
            )
            if (
                previous_previous is not None
                and i > 1
                and left_char == right[j - 2]
                and left[i - 2] == right_char
            ):
                value = min(value, previous_previous[i - 2] + 1)   # transpose

            current[i] = value
            row_minimum = min(row_minimum, value)

        if max_distance is not None and row_minimum > max_distance:
            return max_distance + 1

        previous_previous, previous = previous, current

    return previous[-1]


def _initial_compatible(left: str, right: str) -> bool:
    """
    Whether two name words could be the same word.

    Equal, or one is a single letter that begins the other. This is what makes
    "R. Sharma" and "Rajesh Sharma" the same person, which matters because a
    staff roster and the person it describes very often disagree about whether
    to spell out a first name.
    """
    if left == right:
        return True
    if len(left) == 1 and right.startswith(left):
        return True
    if len(right) == 1 and left.startswith(right):
        return True
    return False


def _every_token_found(needles: tuple[str, ...], haystack: tuple[str, ...]) -> bool:
    """Every needle has a compatible partner, each partner used at most once."""
    remaining = list(haystack)
    for needle in needles:
        for index, candidate in enumerate(remaining):
            if _initial_compatible(needle, candidate):
                remaining.pop(index)
                break
        else:
            return False
    return True


def _equivalent_tokens(left: tuple[str, ...], right: tuple[str, ...]) -> bool:
    if len(left) != len(right):
        return False
    return _every_token_found(left, right) and _every_token_found(right, left)


def score_name(query: str, name: str) -> tuple[float, str]:
    """
    How well a typed name matches a roster name: a score in 0..1 and the reason.

    The reason is not decoration. When this returns `ambiguous`, the caller
    shows the candidates to a human, and "same name words" versus "approximate
    spelling" is the difference between a question someone can answer at a
    glance and one they have to think about.
    """
    normalised_query = normalise(query)
    normalised_name = normalise(name)

    if not normalised_query or not normalised_name:
        return 0.0, "nothing to compare"

    if normalised_query == normalised_name:
        return 1.0, "exact name"

    query_tokens = tokens(query)
    name_tokens = tokens(name)

    if _equivalent_tokens(query_tokens, name_tokens):
        return 0.95, "same name words"

    if _every_token_found(query_tokens, name_tokens):
        # Scored by how much of the roster name the query actually pins down:
        # one word out of three identifies a person less well than two out of
        # two, and the gap is what the ambiguity guard reads.
        coverage = len(query_tokens) / len(name_tokens)
        return 0.85 + 0.10 * coverage, "name words contained"

    # Approximate spelling. Compare whole strings AND word by word, because a
    # typo inside a surname should still find that surname even when the query
    # omits an initial the roster has.
    longest = max(len(normalised_query), len(normalised_name))
    whole = 1.0 - edit_distance(normalised_query, normalised_name) / longest

    per_token = 0.0
    if query_tokens and name_tokens:
        total = 0.0
        for needle in query_tokens:
            total += max(
                1.0 - edit_distance(needle, candidate)
                / max(len(needle), len(candidate), 1)
                for candidate in name_tokens
            )
        per_token = total / len(query_tokens)

    # Capped below tier 3 on purpose: a guessed spelling must never outrank a
    # word that actually matched.
    return max(0.0, max(whole, per_token * 0.90)), "approximate spelling"


@dataclass(frozen=True)
class Candidate:
    person_id: str
    name: str
    score: float
    reason: str


@dataclass(frozen=True)
class Resolution:
    """
    Three answers, not two. See the module docstring on why `ambiguous` exists.
    """

    query: str
    status: str                                  # resolved | ambiguous | unknown
    person_id: str | None = None
    candidates: tuple[Candidate, ...] = ()
    detail: str = ""

    @property
    def is_resolved(self) -> bool:
        return self.status == "resolved"

    def render(self) -> str:
        if self.status == "resolved":
            top = self.candidates[0]
            return f"'{self.query}' -> {top.name} ({top.person_id}), {top.reason}"
        if self.status == "ambiguous":
            names = " or ".join(f"{c.name} ({c.person_id})" for c in self.candidates)
            return f"'{self.query}' is ambiguous — did you mean {names}?"
        if self.candidates:
            near = ", ".join(f"{c.name} ({c.person_id})" for c in self.candidates)
            return f"'{self.query}' matched nobody. Closest: {near}"
        return f"'{self.query}' matched nobody"


def resolve_person(
    query: str,
    people: dict[str, object],
    *,
    accept_threshold: float = ACCEPT_THRESHOLD,
    ambiguity_margin: float = AMBIGUITY_MARGIN,
    shortlist: int = 3,
) -> Resolution:
    """
    Decide which person a typed name refers to, or refuse.

    `people` maps id -> anything with a `.name`, which is `InstitutionInstance.
    people` in practice but is kept structural so this module does not import
    the schema and the schema does not import this.

    An exact id match short-circuits everything: ids come from the system
    itself, so there is nothing to guess about.
    """
    if not query or not query.strip():
        return Resolution(query=query, status="unknown", detail="empty name")

    stripped = query.strip()
    if stripped in people:
        person = people[stripped]
        name = getattr(person, "name", stripped)
        return Resolution(
            query=query,
            status="resolved",
            person_id=stripped,
            candidates=(Candidate(stripped, name, 1.0, "exact id"),),
            detail="matched an id, not a name",
        )

    scored: list[Candidate] = []
    for person_id, person in people.items():
        name = getattr(person, "name", person_id)
        score, reason = score_name(stripped, str(name))
        scored.append(Candidate(person_id, str(name), score, reason))

    scored.sort(key=lambda c: (-c.score, c.person_id))
    top = scored[: max(shortlist, 2)]

    if not top or top[0].score < accept_threshold:
        return Resolution(
            query=query,
            status="unknown",
            candidates=tuple(c for c in top[:shortlist] if c.score > 0.0),
            detail=(
                f"best score {top[0].score:.2f} is below the "
                f"{accept_threshold:.2f} threshold"
                if top
                else "no people to match against"
            ),
        )

    runner_up = top[1] if len(top) > 1 else None
    if runner_up is not None and top[0].score - runner_up.score < ambiguity_margin:
        tied = tuple(
            c for c in top if top[0].score - c.score < ambiguity_margin
        )
        return Resolution(
            query=query,
            status="ambiguous",
            candidates=tied,
            detail=(
                f"{len(tied)} names score within {ambiguity_margin:.2f} "
                "of each other"
            ),
        )

    return Resolution(
        query=query,
        status="resolved",
        person_id=top[0].person_id,
        candidates=tuple(top[:shortlist]),
        detail=top[0].reason,
    )