"""
Explaining why a week cannot be built (Phase 11b).

THE CLAIM: the model can never be the reason an answer is wrong.

QuickXplain runs first and alone against a real feasibility oracle, and what it
returns is ground truth -- a minimal set of requests such that dropping any one
makes the week solvable. Only then is a model asked to put that into prose, and
its reply is checked against the core it was given. Anything it invented is
stripped and REPORTED; if nothing faithful survives, the deterministic answer is
returned instead.

So there are three outcomes and the user gets a true answer in all three:
useful prose, or the plain explanation plus a reason the model was not used.

The tests are ordered by what getting them wrong would cost. A model inventing a
constraint id and having it shown to a principal is the worst case here: they
would go and renegotiate with a colleague about a request that does not exist.
"""

import json

import pytest

fastapi = pytest.importorskip("fastapi", reason="only the API layer needs FastAPI")
pytest.importorskip("jwt", reason="only the API layer needs PyJWT")

from fastapi.testclient import TestClient                  # noqa: E402

from api.main import AppState, create_app                  # noqa: E402
from llm.client import FakeChatClient                      # noqa: E402

SECRET = "x" * 32
PASSWORD = "diagnose-password"
TEST_ITERATIONS = 1_000

# Five lessons, three two-period days, and two of Mr Sharma's days requested off.
# Granting both leaves one day for five lessons, so the week is impossible --
# and req-3 belongs to somebody else entirely, so a correct minimal core must
# leave it out.
TIGHT = {
    "institution": {"name": "Tight School", "type": "school"},
    "grid": {"day_start": "09:00", "period_minutes": 60,
             "days": [{"name": "Mon", "periods": 2}, {"name": "Tue", "periods": 2},
                      {"name": "Wed", "periods": 2}],
             "breaks": []},
    "people": [{"id": "t_sharma", "name": "Rajesh Sharma", "roles": ["teacher"]},
               {"id": "t_iyer", "name": "Meera Iyer", "roles": ["teacher"]}],
    "rooms": [{"id": "r1", "name": "Room 1", "kind": "classroom", "capacity": 45}],
    "groups": [{"id": "g9", "name": "Class 9A", "size": 40}],
    "activities": [{"id": "m9", "subject": "Mathematics", "teacher": "t_sharma",
                    "group": "g9", "sessions": 5, "duration_periods": 1}],
    "constraints": [
        {"id": "req-1", "person": "t_sharma", "days": ["Mon"]},
        {"id": "req-2", "person": "t_sharma", "days": ["Tue"]},
        {"id": "req-3", "person": "t_iyer", "days": ["Wed"]},
    ],
}

ROOMY = json.loads(json.dumps(TIGHT))
ROOMY["activities"][0]["sessions"] = 1
ROOMY["constraints"] = [{"id": "req-1", "person": "t_sharma", "days": ["Mon"]}]


def build(reply: str | None = None, institution: dict | None = None):
    client = TestClient(create_app(AppState(
        secret=SECRET,
        password_iterations=TEST_ITERATIONS,
        client=FakeChatClient([reply]) if reply is not None else None,
    )))
    admin = client.post("/register/admin", json={
        "name": "Anita Nair", "password": PASSWORD, "title": "principal",
        "institution": json.loads(json.dumps(institution or TIGHT)),
    }).json()
    headers = {"Authorization": f"Bearer {admin['access_token']}"}
    return client, headers, admin["code"]


def advice(diagnosis: str, proposals: list[dict] | None = None) -> str:
    return json.dumps({"diagnosis": diagnosis, "proposals": proposals or []})


# --- 1. the model cannot make the answer wrong ----------------------------


def test_a_constraint_id_the_model_invented_is_discarded_and_reported():
    """
    The worst case: a principal is shown a request that does not exist and goes
    to renegotiate it with a colleague who never made it.
    """
    client, headers, _ = build(advice(
        "Drop the request from Mrs Patel.",
        [{"constraint_id": "req-999", "effort": "low", "rationale": "invented"}],
    ))
    body = client.get("/diagnose", headers=headers).json()

    assert body["faithful"] is False
    assert body["invented_and_discarded"] == ["req-999"]
    assert body["proposals"] == []
    assert body["model_used"] is False
    # and the user still gets a true answer
    assert "Rajesh Sharma" in body["diagnosis"]


def test_an_unparseable_reply_falls_back_to_the_deterministic_explanation():
    client, headers, _ = build("this is not JSON at all")
    body = client.get("/diagnose", headers=headers).json()

    assert body["fell_back"] is True
    assert "unparseable" in body["fallback_reason"]
    assert body["core"], "the core is deterministic and must survive a bad reply"
    assert "cannot all be met" in body["diagnosis"]


def test_with_no_model_configured_the_answer_is_still_complete():
    client, headers, _ = build(reply=None)
    body = client.get("/diagnose", headers=headers).json()

    assert body["status"] == "conflict"
    assert body["model_used"] is False
    assert "no model is configured" in body["fallback_reason"]
    assert body["core"]


def test_a_faithful_reply_is_used_and_its_proposal_kept():
    client, headers, _ = build(advice(
        "Mr Sharma has five lessons but one day left once both requests are granted.",
        [{"constraint_id": "req-1", "effort": "low",
          "rationale": "Monday is the lighter of the two to give back."}],
    ))
    body = client.get("/diagnose", headers=headers).json()

    assert body["model_used"] is True
    assert body["faithful"] is True
    assert body["invented_and_discarded"] == []
    assert [p["constraint_id"] for p in body["proposals"]] == ["req-1"]
    assert "five lessons" in body["diagnosis"]


# --- 2. the core itself ---------------------------------------------------


def test_the_core_excludes_a_request_that_is_not_part_of_the_conflict():
    """
    req-3 is Mrs Iyer's and has nothing to do with Mr Sharma's impossible week.
    A core that included it would send a principal to the wrong conversation.
    """
    client, headers, _ = build(reply=None)
    body = client.get("/diagnose", headers=headers).json()
    assert "req-3" not in [c["id"] for c in body["core"]]


def test_a_week_that_works_is_reported_as_such_rather_than_as_a_conflict():
    client, headers, _ = build(reply=None, institution=ROOMY)
    body = client.get("/diagnose", headers=headers).json()
    assert body["status"] != "conflict"
    assert body["core"] == []


def test_an_institution_with_no_requests_is_structural_not_infeasible():
    """
    "Infeasible" would be true and useless. With nothing relaxable there is
    nothing to give back, and the honest answer is over-subscription.
    """
    bare = json.loads(json.dumps(TIGHT))
    bare.pop("constraints")
    client, headers, _ = build(reply=None, institution=bare)
    body = client.get("/diagnose", headers=headers).json()

    assert body["status"] == "structural"
    assert "more sessions than" in body["diagnosis"]


def test_every_path_returns_the_same_keys():
    """
    A caller that must ask which shape it got is a caller that will one day
    forget to.
    """
    expected = {"status", "diagnosis", "core", "proposals", "oracle_calls",
                "cache_hits", "seconds", "model_used", "fell_back",
                "fallback_reason", "invented_and_discarded", "faithful"}

    bare = json.loads(json.dumps(TIGHT))
    bare.pop("constraints")

    for reply, institution in [
        (None, TIGHT),                              # no model
        (None, bare),                               # structural
        (None, ROOMY),                              # satisfiable
        ("not json", TIGHT),                        # unparseable
        (advice("fine", [{"constraint_id": "req-1", "effort": "low",
                          "rationale": "ok"}]), TIGHT),          # faithful
    ]:
        client, headers, _ = build(reply, institution)
        assert set(client.get("/diagnose", headers=headers).json()) >= expected


# --- 3. who may read it ---------------------------------------------------


def test_a_teacher_cannot_read_the_conflict():
    """
    A minimal core is a list of named colleagues' requests. Which of Mr Sharma's
    Fridays collide with Mrs Iyer's is management information.
    """
    client, headers, code = build(reply=None)
    joined = client.post("/register/teacher", json={
        "code": code, "name": "Rajesh Sharma", "password": PASSWORD,
    }).json()

    teacher = {"Authorization": f"Bearer {joined['access_token']}"}
    assert client.get("/diagnose", headers=teacher).status_code == 403