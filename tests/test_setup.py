"""
Drafting an institution from plain English (Phase 11c).

THE CLAIM: a drafted institution is a PROPOSAL, never a creation.

A model inventing a school and having it silently created would be the worst
failure this project could have, because every timetable built afterwards would
rest on fiction nobody checked. So drafting and creating are two separate acts
with a human in between, and the tests below are ordered by that:

**1. A draft creates nothing.** No institution, no account, no join code.

**2. Invented names are declared.** A draft containing six plausible invented
staff reads exactly like one containing six real ones, and an admin skimming it
would not catch the difference unless told where to look.

**3. A draft that cannot be created is reported, not handed over.** It is run
through the same parse_institution registration uses, so a pretty draft that
422s on submission never reaches the admin.
"""

import json

import pytest

fastapi = pytest.importorskip("fastapi", reason="only the API layer needs FastAPI")
pytest.importorskip("jwt", reason="only the API layer needs PyJWT")

from fastapi.testclient import TestClient                  # noqa: E402

from api.main import AppState, create_app                  # noqa: E402
from llm.client import FakeChatClient                      # noqa: E402
from llm.setup import draft_institution                    # noqa: E402

SECRET = "x" * 32
DESCRIPTION = (
    "We are Rosewood Secondary School, Monday to Friday, seven forty-minute "
    "periods with a break after period two."
)

SCHOOL = {
    "institution": {"name": "Rosewood Secondary School", "type": "school"},
    "grid": {"day_start": "08:30", "period_minutes": 40,
             "days": [{"name": d, "periods": 7}
                      for d in ("Mon", "Tue", "Wed", "Thu", "Fri")],
             "breaks": [{"after_period": 2, "minutes": 20, "name": "Break"}]},
    "people": [{"id": "t_sharma", "name": "Rajesh Sharma", "roles": ["teacher"]},
               {"id": "t_iyer", "name": "Meera Iyer", "roles": ["teacher"]}],
    "rooms": [{"id": "r_1", "name": "Room 1", "kind": "classroom", "capacity": 45},
              {"id": "r_lab", "name": "Science Lab", "kind": "lab", "capacity": 30}],
    "groups": [{"id": "g_9a", "name": "Class 9A", "size": 42}],
    "activities": [
        {"id": "a1", "subject": "Mathematics", "teacher": "t_sharma",
         "group": "g_9a", "sessions": 6, "duration_periods": 1, "min_days": 4},
        {"id": "a2", "subject": "Science practical", "teacher": "t_iyer",
         "group": "g_9a", "sessions": 2, "duration_periods": 2, "room_kind": "lab"},
    ],
}


def drafted(institution=None, assumptions=None, placeholders=None) -> str:
    return json.dumps({
        "institution": institution if institution is not None else SCHOOL,
        "assumptions": assumptions or [],
        "placeholders": placeholders or [],
    })


def build(reply: str | None) -> TestClient:
    return TestClient(create_app(AppState(
        secret=SECRET,
        password_iterations=1_000,
        client=FakeChatClient([reply]) if reply is not None else None,
    )))


def altered(**changes) -> dict:
    payload = json.loads(json.dumps(SCHOOL))
    for key, value in changes.items():
        payload[key] = value
    return payload


# --- 1. a draft creates nothing ------------------------------------------


def test_drafting_creates_no_institution_and_no_account():
    client = build(drafted())
    before = len(client.app.state.store.registry)

    body = client.post("/setup/draft", json={"text": DESCRIPTION}).json()

    assert body["usable"] is True
    assert len(client.app.state.store.registry) == before
    assert "access_token" not in body
    assert "code" not in body


def test_a_draft_can_then_be_registered_unchanged():
    """The handover has to actually work, or the feature is decorative."""
    client = build(drafted())
    draft = client.post("/setup/draft", json={"text": DESCRIPTION}).json()

    created = client.post("/register/admin", json={
        "name": "Anita Nair", "password": "rosewood-2026", "title": "principal",
        "institution": draft["institution"],
    })
    assert created.status_code == 201
    assert created.json()["code"]


def test_an_admin_may_edit_the_draft_before_registering_it():
    client = build(drafted(placeholders=["r_1"]))
    draft = client.post("/setup/draft", json={"text": DESCRIPTION}).json()

    draft["institution"]["rooms"][0]["name"] = "Room 12 (ground floor)"
    created = client.post("/register/admin", json={
        "name": "Anita Nair", "password": "rosewood-2026", "title": "principal",
        "institution": draft["institution"],
    })
    assert created.status_code == 201

    # The edit must survive into the created institution, or "review before
    # creating" is a story rather than a feature. `or True` was here first and
    # made this assertion unconditionally pass, which is worse than no test.
    headers = {"Authorization": f"Bearer {created.json()['access_token']}"}
    rooms = client.get("/institution", headers=headers).json()["rooms"]
    names = [room["name"] for room in rooms]
    assert "Room 12 (ground floor)" in names
    assert "Room 1" not in names


# --- 2. invented facts are declared ---------------------------------------


def test_invented_names_are_announced_even_if_the_model_buries_them():
    """
    Rule 1 of the prompt says to declare placeholders, and a model that ignored
    it would hand over invented staff silently. So the warning is added here
    rather than trusted to the reply.
    """
    client = build(drafted(placeholders=["t_sharma", "t_iyer"], assumptions=[]))
    body = client.post("/setup/draft", json={"text": DESCRIPTION}).json()

    assert body["placeholders"] == ["t_sharma", "t_iyer"]
    assert body["assumptions"], "a draft with invented names must say so"
    assert "almost certainly wrong" in body["assumptions"][0]


def test_the_models_own_assumptions_are_passed_through():
    client = build(drafted(assumptions=[
        "You did not say when the day starts; I used 08:30."]))
    body = client.post("/setup/draft", json={"text": DESCRIPTION}).json()
    assert any("08:30" in a for a in body["assumptions"])


def test_the_summary_reports_what_was_drafted():
    client = build(drafted())
    summary = client.post("/setup/draft", json={"text": DESCRIPTION}).json()["summary"]
    assert summary["days"] == 5
    assert summary["staff"] == 2
    assert summary["classes"] == 1
    assert summary["subjects"] == 2


# --- 3. an uncreatable draft is reported ----------------------------------


def test_a_draft_naming_a_teacher_who_does_not_exist_is_refused():
    broken = json.loads(json.dumps(SCHOOL))
    broken["activities"][0]["teacher"] = "t_nobody"
    client = build(drafted(broken))

    body = client.post("/setup/draft", json={"text": DESCRIPTION}).json()
    assert body["usable"] is False
    assert body["errors"]
    assert "t_nobody" in body["errors"][0]


def test_a_practical_with_no_laboratory_is_refused():
    broken = json.loads(json.dumps(SCHOOL))
    broken["rooms"] = [broken["rooms"][0]]                  # the lab removed
    client = build(drafted(broken))

    body = client.post("/setup/draft", json={"text": DESCRIPTION}).json()
    assert body["usable"] is False
    assert "lab" in body["errors"][0]


def test_a_class_with_more_lessons_than_its_week_is_refused_as_arithmetic():
    """
    Catching this here saves an admin registering a school, closing the window
    and only discovering at the first solve that no timetable can exist.
    """
    broken = json.loads(json.dumps(SCHOOL))
    broken["activities"][0]["sessions"] = 60
    client = build(drafted(broken))

    body = client.post("/setup/draft", json={"text": DESCRIPTION}).json()
    assert body["usable"] is False
    assert "more lessons than its week holds" in body["errors"][0]


def test_a_nearly_full_week_warns_but_is_still_usable():
    tight = json.loads(json.dumps(SCHOOL))
    tight["activities"][0]["sessions"] = 30
    client = build(drafted(tight))

    body = client.post("/setup/draft", json={"text": DESCRIPTION}).json()
    assert body["usable"] is True
    assert body["warnings"]
    assert "slack" in body["warnings"][0]


def test_a_reply_that_is_not_json_is_an_error_not_a_crash():
    client = build("Sure! Here is a lovely school for you.")
    body = client.post("/setup/draft", json={"text": DESCRIPTION}).json()
    assert body["usable"] is False
    assert "JSON" in body["errors"][0]


def test_json_inside_a_code_fence_is_read_anyway():
    """Models fence their JSON however firmly they are told not to."""
    client = build("```json\n" + drafted() + "\n```")
    body = client.post("/setup/draft", json={"text": DESCRIPTION}).json()
    assert body["usable"] is True


# --- 4. the route's own guards --------------------------------------------


def test_without_a_model_the_route_says_to_use_the_form():
    client = build(None)
    response = client.post("/setup/draft", json={"text": DESCRIPTION})
    assert response.status_code == 503
    assert "form" in response.json()["detail"]


def test_the_draft_budget_is_capped_per_process():
    """
    Unauthenticated by necessity -- it runs before anyone has an account -- so
    the abuse budget is counted rather than guarded by a login that cannot exist.
    """
    client = build(drafted())
    client.app.state.store.drafts_remaining = 1

    assert client.post("/setup/draft", json={"text": DESCRIPTION}).status_code == 200
    second = client.post("/setup/draft", json={"text": DESCRIPTION})
    assert second.status_code == 429
    assert "form" in second.json()["detail"]


def test_a_description_too_short_to_mean_anything_is_rejected_before_the_model():
    client = build(drafted())
    assert client.post("/setup/draft", json={"text": "hi"}).status_code == 422


def test_an_empty_description_never_reaches_the_model():
    """Checked in the library too, so the guard holds off the HTTP layer."""
    draft = draft_institution("   ", FakeChatClient([drafted()]))
    assert draft.usable is False
    assert draft.reply is None