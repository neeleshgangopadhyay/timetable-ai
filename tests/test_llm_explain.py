"""
Tests for the LLM explanation layer (Phase 7b).

Every test runs against FakeChatClient or a stubbed transport, so none of them
touches a network or needs an API key — including CI. That is the point of
putting the seam at a one-method interface: the parts of this phase that could
be *wrong* (prompt construction, parsing, faithfulness, verification, fallback)
are all on this side of it.

The four that matter most:
  test_invented_constraints_are_dropped_not_shown — a plausible wrong answer is
  the characteristic failure of a language model, and showing a user a teacher
  who is not implicated is worse than showing them nothing.
  test_a_narrowed_proposal_that_does_not_help_is_caught — the one case where
  the model can genuinely be wrong about feasibility, and therefore the one
  that makes verification more than decoration.
  test_deleting_the_llm_still_tells_the_truth — the system must degrade to
  blunt-but-correct, never to an error.
  test_client_identifies_itself_in_its_user_agent — the only test here written
  in response to a live failure rather than ahead of one.
"""

import json
import os
import urllib.error

from core.constraints import extract_unavailability
from core.itc import parse_itc_text
from llm.client import (
    ChatReply,
    FakeChatClient,
    HttpChatClient,
    LlmError,
    LlmStats,
    _load_dotenv,
)
from llm.explain import (
    build_prompt,
    explain_conflict,
    parse_reply,
    verify_proposal,
)
from solver.mus import FeasibilityOracle, quickxplain

# Course A needs two distinct periods and is barred from both whole days, so
# its domain is empty. The conflict is the two day-long bans; dropping either
# frees three periods, which is more than enough. Narrowing one of them to give
# back a *single* period is not enough — which is what makes verification able
# to fail.
TWO_DAYS = """Name: TwoDays
Courses: 1
Rooms: 1
Days: 2
Periods_per_day: 3
Curricula: 1
Constraints: 6

COURSES:
A T1 2 1 10

ROOMS:
R1 100

CURRICULA:
Cur1 1 A

UNAVAILABILITY_CONSTRAINTS:
A 0 0
A 0 1
A 0 2
A 1 0
A 1 1
A 1 2

END.
"""


def _conflict():
    instance = parse_itc_text(TWO_DAYS)
    constraints = extract_unavailability(instance, granularity="day")
    result = quickxplain(FeasibilityOracle(instance, constraints), constraints)
    assert result.status == "conflict"
    return instance, constraints, result


def _reply(proposals, diagnosis="Dr T1 is marked unavailable all week.") -> str:
    return json.dumps({"diagnosis": diagnosis, "proposals": proposals})


# --- the prompt ------------------------------------------------------------


def test_prompt_states_every_colliding_request_and_its_id():
    _, _, result = _conflict()
    system, user = build_prompt(result)

    for constraint in result.core:
        assert constraint.id in user
        assert constraint.description in user
    assert "JSON" in system
    assert "Never invent one" in system


def test_prompt_warns_when_the_core_is_approximate():
    """
    An approximate core may contain innocent requests, and the model should not
    present them with the same confidence as a proven one.
    """
    _, _, result = _conflict()
    result.approximate = True
    _, user = build_prompt(result)
    assert "cut short" in user


# --- parsing ---------------------------------------------------------------


def test_parses_a_clean_reply():
    diagnosis, proposals, hallucinated = parse_reply(
        _reply([{"constraint_id": "unavail:A:0", "rationale": "nearest", "effort": "low"}]),
        {"unavail:A:0", "unavail:A:1"},
    )
    assert diagnosis.startswith("Dr T1")
    assert [p.constraint_id for p in proposals] == ["unavail:A:0"]
    assert proposals[0].effort == "low"
    assert hallucinated == []


def test_parses_json_wrapped_in_markdown_fences():
    """Models fence their JSON however firmly the prompt says not to."""
    body = _reply([{"constraint_id": "unavail:A:1", "rationale": "x", "effort": "high"}])
    _, proposals, _ = parse_reply(
        f"```json\n{body}\n```", {"unavail:A:0", "unavail:A:1"}
    )
    assert [p.constraint_id for p in proposals] == ["unavail:A:1"]


def test_parses_json_preceded_by_prose():
    body = _reply([{"constraint_id": "unavail:A:0", "rationale": "x", "effort": "low"}])
    _, proposals, _ = parse_reply(
        f"Here is my analysis.\n\n{body}", {"unavail:A:0", "unavail:A:1"}
    )
    assert len(proposals) == 1


def test_unrecognised_effort_becomes_unknown_rather_than_being_trusted():
    _, proposals, _ = parse_reply(
        _reply([{"constraint_id": "unavail:A:0", "effort": "trivial"}]),
        {"unavail:A:0"},
    )
    assert proposals[0].effort == "unknown"


def test_invented_constraints_are_dropped_not_shown():
    """
    The characteristic failure of a language model is a plausible wrong answer.
    An id that was never in the conflict must be counted and discarded, never
    corrected and never displayed — there is no safe way to guess what was meant,
    and naming an uninvolved teacher sends someone into a pointless conversation.
    """
    _, proposals, hallucinated = parse_reply(
        _reply(
            [
                {"constraint_id": "unavail:A:0", "rationale": "real", "effort": "low"},
                {"constraint_id": "unavail:Z:9", "rationale": "invented", "effort": "low"},
            ]
        ),
        {"unavail:A:0", "unavail:A:1"},
    )
    assert [p.constraint_id for p in proposals] == ["unavail:A:0"]
    assert hallucinated == ["unavail:Z:9"]


# --- verification ----------------------------------------------------------


def test_dropping_a_core_member_restores_feasibility():
    """
    Guaranteed for a true minimal conflict, so this is a regression test on
    Phase 6 rather than on the model — but it stops being guaranteed when the
    core is approximate, which is when it matters.
    """
    instance, constraints, result = _conflict()
    from llm.explain import Relaxation

    for constraint in result.core:
        proposal = Relaxation(constraint_id=constraint.id)
        assert verify_proposal(instance, constraints, proposal) is True


def test_a_narrowed_proposal_that_does_not_help_is_caught():
    """
    The one place the model can be genuinely wrong about feasibility. Giving
    back a single period when the course needs two is a reasonable-sounding
    suggestion that does not work, and only re-solving reveals that.
    """
    instance, constraints, result = _conflict()
    from llm.explain import Relaxation

    # Give back only period 2 of day 0: one free period for two lectures.
    stingy = Relaxation(constraint_id="unavail:A:0", keep_periods=(0, 1))
    assert verify_proposal(instance, constraints, stingy) is False


def test_a_narrowed_proposal_that_gives_back_enough_is_accepted():
    instance, constraints, result = _conflict()
    from llm.explain import Relaxation

    # Keep only period 0 blocked: periods 1 and 2 free, enough for two lectures.
    generous = Relaxation(constraint_id="unavail:A:0", keep_periods=(0,))
    assert verify_proposal(instance, constraints, generous) is True


def test_a_proposal_naming_an_unknown_constraint_fails_verification():
    instance, constraints, _ = _conflict()
    from llm.explain import Relaxation

    assert verify_proposal(instance, constraints, Relaxation("nope")) is False


# --- end to end, with a scripted model -------------------------------------


def test_explanation_verifies_every_surviving_proposal():
    instance, constraints, result = _conflict()
    client = FakeChatClient(
        [
            _reply(
                [
                    {"constraint_id": "unavail:A:0", "rationale": "Monday is quieter",
                     "effort": "low"},
                    {"constraint_id": "unavail:A:1", "rationale": "harder ask",
                     "effort": "medium"},
                ]
            )
        ]
    )
    explanation = explain_conflict(
        result, client, instance=instance, constraints=constraints
    )

    assert not explanation.fell_back
    assert explanation.faithful
    assert explanation.verified == 2
    assert explanation.restored == 2
    assert "Monday is quieter" in explanation.render()


def test_explanation_reports_a_proposal_that_does_not_fix_anything():
    """The user must be told which advice was checked and which failed."""
    instance, constraints, result = _conflict()
    client = FakeChatClient(
        [
            _reply(
                [
                    {"constraint_id": "unavail:A:0", "rationale": "partial",
                     "effort": "low", "keep_periods": [0, 1]}
                ]
            )
        ]
    )
    explanation = explain_conflict(
        result, client, instance=instance, constraints=constraints
    )

    assert explanation.verified == 1
    assert explanation.restored == 0
    assert "DOES NOT FIX IT" in explanation.render()


# --- the fallbacks ---------------------------------------------------------


def test_deleting_the_llm_still_tells_the_truth():
    """
    The delete-the-LLM test, made operational. With the model unreachable the
    system must still say something correct, just less helpful — never an error.
    """
    instance, constraints, result = _conflict()

    class Dead:
        def complete(self, system, user):
            raise LlmError("no key configured")

    explanation = explain_conflict(
        result, Dead(), instance=instance, constraints=constraints
    )
    assert explanation.fell_back
    assert "model unavailable" in explanation.fallback_reason
    assert "cannot all be met at once" in explanation.render()


def test_an_unparseable_reply_falls_back():
    instance, constraints, result = _conflict()
    explanation = explain_conflict(
        result, FakeChatClient(["I think the Monday one, probably."]),
        instance=instance, constraints=constraints,
    )
    assert explanation.fell_back
    assert "unparseable" in explanation.fallback_reason
    assert "cannot all be met at once" in explanation.render()


def test_an_entirely_invented_reply_falls_back_and_counts_the_inventions():
    instance, constraints, result = _conflict()
    explanation = explain_conflict(
        result,
        FakeChatClient([_reply([{"constraint_id": "unavail:Q:3", "effort": "low"}])]),
        instance=instance, constraints=constraints,
    )
    assert explanation.fell_back
    assert explanation.hallucinated_ids == ["unavail:Q:3"]
    assert not explanation.faithful


def test_nothing_to_advise_on_when_there_is_no_conflict():
    instance = parse_itc_text(TWO_DAYS.replace("A 1 2\n", ""))
    constraints = extract_unavailability(instance, granularity="day")
    result = quickxplain(FeasibilityOracle(instance, constraints), constraints)

    explanation = explain_conflict(result, FakeChatClient([]))
    assert explanation.fell_back
    assert result.status in ("satisfiable", "conflict")


# --- the client ------------------------------------------------------------


class _StubResponse:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _ok_payload(text: str = '{"diagnosis":"d","proposals":[]}') -> dict:
    return {
        "model": "stub-model",
        "choices": [{"message": {"content": text}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7},
    }


def test_client_sends_a_well_formed_openai_compatible_request():
    captured = {}

    def opener(request, timeout=None):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["auth"] = request.get_header("Authorization")
        return _StubResponse(_ok_payload())

    client = HttpChatClient(
        base_url="https://example.test/v1", model="m", api_key="k", opener=opener
    )
    reply = client.complete("sys", "usr")

    assert captured["url"] == "https://example.test/v1/chat/completions"
    assert captured["auth"] == "Bearer k"
    assert captured["body"]["messages"][0] == {"role": "system", "content": "sys"}
    assert captured["body"]["temperature"] == 0.0, "eval harnesses need determinism"
    assert reply.prompt_tokens == 11 and reply.completion_tokens == 7
    assert reply.total_tokens == 18


def test_client_identifies_itself_in_its_user_agent():
    """
    Load-bearing, not cosmetic. api.groq.com is fronted by Cloudflare, which
    rejects urllib's default Python-urllib/3.x signature with a 403 *before*
    Groq reads the key — so a correct key looks revoked, and the body that
    names the cause is not even JSON. Cost a live debugging round on
    2026-12-15, and is the one test in this file written after a failure
    rather than ahead of one.

    Asserted three ways on purpose: that a header is sent at all, that it is
    not the urllib default, and that it names this project. A refactor that
    drops the header fails here instead of in production.
    """
    captured = {}

    def opener(request, timeout=None):
        captured["agent"] = request.get_header("User-agent")
        captured["accept"] = request.get_header("Accept")
        return _StubResponse(_ok_payload())

    HttpChatClient(api_key="k", opener=opener).complete("s", "u")

    assert captured["agent"]
    assert "Python-urllib" not in captured["agent"]
    assert "timetable-ai" in captured["agent"]
    assert captured["accept"] == "application/json"


def test_client_retries_a_rate_limit_and_then_succeeds():
    """Rate limits are the normal case on a free tier, not an exception."""
    calls = {"n": 0}

    def opener(request, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(
                request.full_url, 429, "Too Many Requests", {}, None
            )
        return _StubResponse(_ok_payload())

    client = HttpChatClient(api_key="k", opener=opener, sleep=lambda _: None)
    reply = client.complete("s", "u")

    assert calls["n"] == 2
    assert reply.attempts == 2


def test_client_fails_fast_on_a_bad_request():
    """Retrying a malformed request burns quota and hides the bug."""
    calls = {"n": 0}

    def opener(request, timeout=None):
        calls["n"] += 1
        raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", {}, None)

    client = HttpChatClient(api_key="k", opener=opener, sleep=lambda _: None)
    try:
        client.complete("s", "u")
    except LlmError as exc:
        assert "400" in str(exc)
    else:
        raise AssertionError("expected LlmError")
    assert calls["n"] == 1, "a 400 must not be retried"


def test_client_gives_up_after_its_attempt_budget():
    def opener(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 503, "Unavailable", {}, None)

    client = HttpChatClient(
        api_key="k", opener=opener, sleep=lambda _: None, max_attempts=3
    )
    try:
        client.complete("s", "u")
    except LlmError as exc:
        assert "3 attempts" in str(exc)
    else:
        raise AssertionError("expected LlmError")


def test_client_rejects_an_unexpected_response_shape():
    client = HttpChatClient(
        api_key="k", opener=lambda r, timeout=None: _StubResponse({"oops": True})
    )
    try:
        client.complete("s", "u")
    except LlmError as exc:
        assert "unexpected response shape" in str(exc)
    else:
        raise AssertionError("expected LlmError")


def test_stats_report_nearest_rank_percentiles():
    stats = LlmStats()
    for seconds in (0.1, 0.2, 0.3, 0.4, 5.0):
        stats.record(ChatReply(text="", seconds=seconds, prompt_tokens=1))

    assert stats.calls == 5
    assert stats.percentile(50) == 0.3
    assert stats.percentile(100) == 5.0
    assert stats.prompt_tokens == 5


def test_missing_api_key_says_what_to_set(tmp_path, monkeypatch):
    """
    Runs in an empty directory on purpose.

    from_env() now reads a .env file from the working directory, so without the
    chdir this test would pass in CI and fail on any machine that actually has a
    key configured — the worst kind of test, one whose verdict depends on the
    developer's filesystem rather than on the code.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    try:
        HttpChatClient.from_env()
    except LlmError as exc:
        assert "LLM_API_KEY" in str(exc)
    else:
        raise AssertionError("expected LlmError")


# --- the .env loader -------------------------------------------------------


def test_dotenv_fills_a_missing_variable(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        'LLM_API_KEY="from_file"\n# a comment\n\nLLM_MODEL=some/model\n'
    )
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    _load_dotenv(env_file)

    assert os.environ["LLM_API_KEY"] == "from_file"
    assert os.environ["LLM_MODEL"] == "some/model"


def test_a_real_environment_variable_beats_the_file(tmp_path, monkeypatch):
    """
    Precedence matters in deployment: in Docker or CI the real secret arrives
    through the environment, and a stale .env must never override it. Getting
    this backwards is silent — the wrong credential is used and everything
    still appears to work until it doesn't.
    """
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_API_KEY=the_file_value_must_lose\n")
    monkeypatch.setenv("LLM_API_KEY", "the_environment_value_must_win")

    _load_dotenv(env_file)

    assert os.environ["LLM_API_KEY"] == "the_environment_value_must_win"