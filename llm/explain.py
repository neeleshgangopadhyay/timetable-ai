"""
Turning a minimal conflict into advice a human can act on — and verifying it.

WHAT THE LANGUAGE MODEL IS FOR HERE, AND WHAT IT IS NOT.

Phase 6 produces the facts: a minimal set of requests that cannot all be met,
proven minimal against a feasibility oracle. That is already correct and
already complete. What it is not is *useful* — it names five requests without
saying which one to go and renegotiate, and that judgement is the one thing no
cost function can express. Asking the junior lecturer is easier than asking the
dean. Giving up a Friday afternoon is easier than giving up a Monday morning.
Moving a lecture is easier than cancelling a medical appointment. None of that
is in the data, and all of it decides what an administrator actually does next.

So: the solver decides what is *possible*; the model advises on what is
*reasonable*. The model never decides feasibility.

THREE GUARDS, BECAUSE A FLUENT WRONG ANSWER IS WORSE THAN NO ANSWER.

  1. FAITHFULNESS. Every constraint the model names must be one of the ids it
     was given. Anything else is a hallucination: it is counted, dropped, and
     never shown to the user. An explanation that blames a teacher who is not
     implicated would send someone into an awkward conversation for no reason,
     and it is the exact failure a plausible-sounding model makes.

  2. VERIFICATION. Every proposal is applied and re-solved. For a true minimal
     conflict, dropping any single member restores feasibility by definition,
     so a bare "drop this one" proposal is guaranteed to verify — that check is
     a regression test on Phase 6 rather than on the model. It stops being
     guaranteed in the two cases that matter: a *narrowed* proposal (give back
     only part of a day), and a core that Phase 6 marked `approximate` because
     its oracle ran out of budget. Those are exactly when a wrong proposal
     could reach a user, so the check runs always.

  3. FALLBACK. If the model is unreachable, returns nothing usable, or
     hallucinates everything, the deterministic explanation from Phase 6 is
     returned instead. The feature degrades to "correct but blunt" rather than
     to an error page. That is the delete-the-LLM test made operational: pull
     the model out and the system still tells the truth, just less helpfully.

NARROWED RELAXATIONS. A proposal may include `keep_periods` — the periods the
person would still be unavailable for. "You do not need all of Friday back,
only periods 0 and 1" is both a better ask and a genuinely falsifiable claim,
because the narrowed constraint might still leave the timetable impossible. It
is the one place the model can be wrong about feasibility, and the one place
verification earns its cost.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from core.constraints import RelaxableConstraint
from core.itc import ItcInstance
from llm.client import ChatClient, ChatReply, LlmError
from solver.mus import FeasibilityOracle, MusResult

SYSTEM_PROMPT = """\
You advise the administrator of an educational institution whose timetable \
cannot be built. A solver has already proved which requests collide; your job \
is to say which one is easiest to renegotiate, and why.

Rules you must follow:
- Only ever refer to the constraint ids you are given. Never invent one.
- Do not claim a timetable is possible or impossible. That is the solver's job.
- Rank proposals by how easy the change is for real people, not by size.
- Reply with JSON only, no prose outside it, no markdown fences.

Reply shape:
{
  "diagnosis": "two or three sentences an administrator would understand",
  "proposals": [
    {
      "constraint_id": "<one of the given ids>",
      "rationale": "why this is the easiest one to ask for",
      "effort": "low" | "medium" | "high",
      "keep_periods": [0, 1]
    }
  ]
}

"keep_periods" is optional. Include it to propose giving back only part of the \
blocked time: list the periods the person would still be unavailable for. Omit \
it or use [] to propose dropping the request entirely.
"""


@dataclass
class Relaxation:
    constraint_id: str
    rationale: str = ""
    effort: str = "unknown"
    keep_periods: tuple[int, ...] = ()
    restores_feasibility: bool | None = None   # None = not verified

    @property
    def is_narrowed(self) -> bool:
        return bool(self.keep_periods)


@dataclass
class Explanation:
    diagnosis: str = ""
    proposals: list[Relaxation] = field(default_factory=list)
    hallucinated_ids: list[str] = field(default_factory=list)
    fell_back: bool = False
    fallback_reason: str = ""
    reply: ChatReply | None = None
    raw: str = ""

    @property
    def faithful(self) -> bool:
        """Did the model confine itself to the constraints it was given?"""
        return not self.hallucinated_ids

    @property
    def verified(self) -> int:
        return sum(1 for p in self.proposals if p.restores_feasibility is not None)

    @property
    def restored(self) -> int:
        return sum(1 for p in self.proposals if p.restores_feasibility)

    def render(self) -> str:
        if self.fell_back:
            return self.diagnosis

        lines = [self.diagnosis, ""]
        for n, proposal in enumerate(self.proposals, 1):
            mark = {True: "verified", False: "DOES NOT FIX IT", None: "unverified"}[
                proposal.restores_feasibility
            ]
            scope = (
                f" (keeping periods {', '.join(map(str, proposal.keep_periods))} blocked)"
                if proposal.is_narrowed
                else ""
            )
            lines.append(
                f"{n}. {proposal.constraint_id}{scope} — {proposal.effort} effort, {mark}"
            )
            lines.append(f"   {proposal.rationale}")
        if self.hallucinated_ids:
            lines.append("")
            lines.append(
                f"Dropped {len(self.hallucinated_ids)} invented reference(s): "
                + ", ".join(self.hallucinated_ids)
            )
        return "\n".join(lines)


def build_prompt(result: MusResult) -> tuple[str, str]:
    """
    The facts, stated plainly, with the ids the model is allowed to use.

    Deliberately no solver internals and no jargon: the model is being asked
    for a judgement about people, and feeding it atom indices or domain sizes
    invites it to reason about feasibility, which is not its job.
    """
    lines = [
        "A timetable cannot be built. The solver proved that these requests "
        "cannot all be satisfied at the same time, and that dropping any single "
        "one of them makes the timetable possible.",
        "",
        "The colliding requests:",
    ]
    for constraint in result.core:
        lines.append(f'  id: {constraint.id}')
        lines.append(f'    "{constraint.description}"')
    lines.append("")
    if result.approximate:
        lines.append(
            "Note: the solver's check was cut short, so this set may contain "
            "requests that are not strictly necessary."
        )
        lines.append("")
    lines.append(
        "Which single request should the administrator renegotiate first, and why?"
    )
    return SYSTEM_PROMPT, "\n".join(lines)


def _extract_json(text: str) -> dict:
    """
    Pull the JSON object out of a reply, tolerantly.

    Models wrap JSON in markdown fences, add a sentence before it, or both,
    however firmly the prompt says not to. Being strict here would turn a
    cosmetic deviation into a failed explanation, so the outermost braces are
    located by scanning rather than by trusting the whole string to parse.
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


def parse_reply(text: str, allowed_ids: set[str]) -> tuple[str, list[Relaxation], list[str]]:
    """
    Returns (diagnosis, proposals, hallucinated_ids).

    Anything referencing an id outside `allowed_ids` is removed rather than
    corrected. There is no safe way to guess what the model meant, and showing
    a user a constraint that is not in the conflict is worse than showing fewer.
    """
    payload = _extract_json(text)
    diagnosis = str(payload.get("diagnosis", "")).strip()

    proposals: list[Relaxation] = []
    hallucinated: list[str] = []

    for raw in payload.get("proposals") or []:
        if not isinstance(raw, dict):
            continue
        constraint_id = str(raw.get("constraint_id", "")).strip()
        if constraint_id not in allowed_ids:
            if constraint_id:
                hallucinated.append(constraint_id)
            continue

        keep = raw.get("keep_periods") or []
        try:
            keep_periods = tuple(sorted({int(p) for p in keep}))
        except (TypeError, ValueError):
            keep_periods = ()

        effort = str(raw.get("effort", "unknown")).strip().lower()
        if effort not in ("low", "medium", "high"):
            effort = "unknown"

        proposals.append(
            Relaxation(
                constraint_id=constraint_id,
                rationale=str(raw.get("rationale", "")).strip(),
                effort=effort,
                keep_periods=keep_periods,
            )
        )

    return diagnosis, proposals, hallucinated


def verify_proposal(
    instance: ItcInstance,
    constraints: list[RelaxableConstraint],
    proposal: Relaxation,
    *,
    time_budget: float = 2.0,
) -> bool:
    """
    Apply one proposal and ask the solver whether the timetable becomes possible.

    Dropping the constraint entirely is modelled by leaving it inactive.
    Narrowing it is modelled by substituting a constraint that forbids only the
    periods the person would still be unavailable for — which is why a narrowed
    proposal can genuinely fail, and why this check is not decoration.
    """
    grid = instance.problem.grid
    by_id = {c.id: c for c in constraints}
    target = by_id.get(proposal.constraint_id)
    if target is None:
        return False

    active = {c.id for c in constraints} - {target.id}
    pool = list(constraints)

    if proposal.keep_periods:
        day, _ = grid.day_period(min(target.forbidden_atoms))
        kept = frozenset(
            grid.atom_index(day, period)
            for period in proposal.keep_periods
            if 0 <= period < grid.atoms_per_day
        ) & target.forbidden_atoms
        if kept:
            narrowed = RelaxableConstraint(
                id=f"{target.id}:narrowed",
                kind=target.kind,
                description=f"{target.description} (narrowed)",
                course_id=target.course_id,
                forbidden_atoms=kept,
            )
            pool.append(narrowed)
            active.add(narrowed.id)

    oracle = FeasibilityOracle(instance, pool, time_budget=time_budget)
    return not oracle.is_infeasible(active)


def explain_conflict(
    result: MusResult,
    client: ChatClient,
    *,
    instance: ItcInstance | None = None,
    constraints: list[RelaxableConstraint] | None = None,
    verify: bool = True,
    time_budget: float = 2.0,
) -> Explanation:
    """
    Ask for advice, strip anything invented, verify what remains.

    Falls back to Phase 6's deterministic explanation whenever the model cannot
    be used — unreachable, unparseable, or left with nothing faithful to say.
    The user always gets a true answer; the model only ever makes it a more
    useful one.
    """
    if result.status != "conflict" or not result.core:
        return Explanation(
            diagnosis=result.explain(),
            fell_back=True,
            fallback_reason=f"nothing to advise on: status is '{result.status}'",
        )

    system, user = build_prompt(result)

    try:
        reply = client.complete(system, user)
    except LlmError as exc:
        return Explanation(
            diagnosis=result.explain(),
            fell_back=True,
            fallback_reason=f"model unavailable: {exc}",
        )

    allowed = {c.id for c in result.core}
    try:
        diagnosis, proposals, hallucinated = parse_reply(reply.text, allowed)
    except (ValueError, json.JSONDecodeError) as exc:
        return Explanation(
            diagnosis=result.explain(),
            fell_back=True,
            fallback_reason=f"unparseable reply: {exc}",
            reply=reply,
            raw=reply.text,
        )

    if not proposals:
        return Explanation(
            diagnosis=result.explain(),
            proposals=[],
            hallucinated_ids=hallucinated,
            fell_back=True,
            fallback_reason="no faithful proposals survived",
            reply=reply,
            raw=reply.text,
        )

    if verify and instance is not None and constraints is not None:
        for proposal in proposals:
            proposal.restores_feasibility = verify_proposal(
                instance, constraints, proposal, time_budget=time_budget
            )

    return Explanation(
        diagnosis=diagnosis or result.explain(),
        proposals=proposals,
        hallucinated_ids=hallucinated,
        reply=reply,
        raw=reply.text,
    )