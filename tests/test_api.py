"""
The HTTP surface (Phase 8).

Three claims, in order of how much damage getting them wrong would do.

**1. A teacher's token cannot reach an admin route.** The claim api/auth.py was
built to make, now asserted through the actual routes rather than against the
token helpers in isolation.

**2. A teacher cannot submit a constraint about somebody else.** This is the
authorisation hole that is reached through a TEXT BOX rather than a route: the
parser resolves whichever name the message contains, so without an attribution
check a teacher could type a colleague's name and block that colleague's week.
Every role guard in the world does not catch it, because the request is to an
endpoint the caller is perfectly entitled to use.

**3. Nobody can ask for anybody else's timetable.** Not because the handler
compares two ids, but because there is no person parameter to pass -- the filter
is the caller's own `sub` claim.
"""

import time
import json

import pytest

fastapi = pytest.importorskip("fastapi", reason="only the API layer needs FastAPI")
pytest.importorskip("jwt", reason="only the API layer needs PyJWT")

from fastapi.testclient import TestClient            # noqa: E402

from api.auth import MIN_SECRET_BYTES, UserStore     # noqa: E402
from api.main import AppState, create_app            # noqa: E402
from core.schema import parse_institution            # noqa: E402
from llm.client import FakeChatClient                # noqa: E402

SECRET = "x" * MIN_SECRET_BYTES
PASSWORD = "pw-for-the-demo"

SCHOOL = {
    "institution": {"name": "API School", "type": "school"},
    "grid": {
        "day_start": "08:30",
        "period_minutes": 40,
        "days": [{"name": "Mon", "periods": 4}, {"name": "Tue", "periods": 4}],
        "breaks": [{"after_period": 2, "minutes": 20, "name": "break"}],
    },
    "people": [
        {"id": "t1", "name": "Rajesh Sharma", "roles": ["teacher"]},
        {"id": "t2", "name": "Kavita Sharma", "roles": ["teacher"]},
        {"id": "dean", "name": "Anita Nair", "roles": ["admin", "teacher"]},
        {"id": "s1", "name": "Priya Das", "roles": ["student"], "group": "g9"},
        {"id": "s2", "name": "Arjun Rao", "roles": ["student", "lab_assistant"],
         "group": "g8"},
        {"id": "s3", "name": "Unplaced Child", "roles": ["student"]},
    ],
    "rooms": [
        {"id": "c1", "name": "Room 1", "kind": "classroom", "capacity": 45},
        {"id": "c2", "name": "Room 2", "kind": "classroom", "capacity": 45},
    ],
    "groups": [
        {"id": "g9", "name": "Class 9A", "size": 42},
        {"id": "g8", "name": "Class 8B", "size": 28},
    ],
    "activities": [
        {"id": "m9", "subject": "Maths", "teacher": "t1", "group": "g9",
         "sessions": 2, "duration_periods": 1},
        {"id": "e8", "subject": "English", "teacher": "t2", "group": "g8",
         "sessions": 2, "duration_periods": 1},
    ],
}


def reply(constraints: list[dict]) -> str:
    return json.dumps({"constraints": constraints})


# Six seeded accounts at the production 600,000 iterations cost 0.7 s PER TEST
# before a single route is called -- measured as essentially the whole runtime of
# this file. The hash is self-describing, so lowering the cost here changes only
# how long the fixture takes, and
# test_the_production_default_is_still_the_owasp_figure guards the real setting.
TEST_ITERATIONS = 1_000


# Only characters the join-code alphabet allows: no vowels, and none of 0/O/1/I/L.
# A code that cannot exist in production is a fixture that tests nothing real.
CODE = "TSTBCD"


def build(client_reply: str | None = None, **overrides) -> TestClient:
    """
    One institution, pre-registered, with six accounts.

    Since Phase 11 the institution lives in a registry rather than on AppState,
    so the overrides a test passes (`window_open=False` and the like) belong to
    the TENANT. They are applied there, and an unknown name raises rather than
    being silently set on an object nobody reads -- the quiet failure that would
    otherwise make a test pass while asserting nothing.
    """
    users = UserStore(iterations=TEST_ITERATIONS)
    users.add("t1", "Rajesh Sharma", {"teacher"}, PASSWORD)
    users.add("t2", "Kavita Sharma", {"teacher"}, PASSWORD)
    users.add("dean", "Anita Nair", {"admin", "teacher"}, PASSWORD)
    users.add("s1", "Priya Das", {"student"}, PASSWORD)
    users.add("s2", "Arjun Rao", {"student", "lab_assistant"}, PASSWORD)
    users.add("s3", "Unplaced Child", {"student"}, PASSWORD)

    state = AppState(
        secret=SECRET,
        client=FakeChatClient([client_reply]) if client_reply else None,
        password_iterations=TEST_ITERATIONS,
    )
    tenant = state.registry.create(
        parse_institution(json.loads(json.dumps(SCHOOL))), users, code=CODE
    )
    for key, value in overrides.items():
        if not hasattr(tenant, key):
            raise AttributeError(
                f"a Tenant has no {key!r}; the fixture would have set it silently"
            )
        setattr(tenant, key, value)
    return TestClient(create_app(state))


def token(client: TestClient, person_id: str) -> dict:
    response = client.post(
        "/auth/login",
        json={"code": CODE, "person_id": person_id, "password": PASSWORD},
    )
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


# --- authentication -------------------------------------------------------


def test_a_correct_login_returns_a_token_and_the_full_role_set():
    client = build()
    body = client.post(
        "/auth/login", json={"code": CODE, "person_id": "dean", "password": PASSWORD}
    ).json()
    assert body["roles"] == ["admin", "teacher"]
    assert body["token_type"] == "bearer"


def test_a_wrong_password_and_an_unknown_person_look_identical():
    client = build()
    wrong = client.post("/auth/login", json={"code": CODE, "person_id": "t1", "password": "nope"})
    missing = client.post("/auth/login", json={"code": CODE, "person_id": "nobody", "password": "nope"})

    assert wrong.status_code == missing.status_code == 401
    assert wrong.json()["detail"] == missing.json()["detail"]


def test_no_token_and_a_bad_token_both_give_401():
    client = build()
    assert client.get("/me").status_code == 401
    assert client.get(
        "/me", headers={"Authorization": "Bearer rubbish"}
    ).status_code == 401


# --- the role boundary ----------------------------------------------------


def test_a_teacher_token_cannot_reach_an_admin_route():
    """**CLAIM 1.** Asserted through the routes, not just the token helpers."""
    client = build()
    teacher = token(client, "t1")

    # httpx's get() takes no json kwarg, so the body only goes where it belongs.
    for method, path, body in [
        ("post", "/window", {"open": False}),
        ("get", "/constraints", None),
        ("post", "/solve", None),
        ("get", "/metrics", None),
    ]:
        kwargs = {"headers": teacher}
        if body is not None:
            kwargs["json"] = body
        response = getattr(client, method)(path, **kwargs)
        assert response.status_code == 403, f"{method} {path} allowed a teacher"
        assert "admin" in response.json()["detail"]


def test_a_student_cannot_submit_a_constraint():
    client = build()
    response = client.post(
        "/constraints", headers=token(client, "s1"), json={"text": "no Mondays"}
    )
    assert response.status_code == 403


def test_the_dean_who_teaches_reaches_both_sides():
    """
    The case the role SET exists for. One person, two roles, both routes -- and
    no second account, which would not clash with the first and would let the
    dean be double-booked against himself.
    """
    client = build()
    dean = token(client, "dean")

    assert client.get("/metrics", headers=dean).status_code == 200
    assert client.get("/window", headers=dean).json()["open"] is True


# --- the attribution hole -------------------------------------------------


def test_a_teacher_cannot_submit_a_constraint_about_a_colleague():
    """
    **CLAIM 2, and the subtle one.** t1 is entitled to POST /constraints -- the
    role guard passes. The attack is in the BODY: naming Kavita Sharma would
    block her week on t1's say-so. Every route-level check in the world misses
    this, because the request is to an endpoint the caller may legitimately use.
    """
    client = build(
        reply([{
            "person": "Kavita Sharma",
            "days": ["Mon"],
            "strength": "hard",
            "stated": "Kavita Sharma cannot teach Monday",
        }])
    )
    response = client.post(
        "/constraints",
        headers=token(client, "t1"),
        json={"text": "Kavita Sharma cannot teach Monday"},
    )

    assert response.status_code == 403
    assert "somebody else" in response.json()["detail"]


def test_a_teacher_may_submit_their_own_availability():
    client = build(
        reply([{
            "person": "Rajesh Sharma",
            "days": ["Mon"],
            "strength": "hard",
            "stated": "Rajesh Sharma cannot teach Monday",
        }])
    )
    response = client.post(
        "/constraints",
        headers=token(client, "t1"),
        json={"text": "Rajesh Sharma cannot teach Monday"},
    )

    assert response.status_code == 200, response.text
    assert response.json()["results"][0]["status"] == "ok"


def test_submitting_marks_the_teacher_as_answered():
    client = build(
        reply([{
            "person": "Rajesh Sharma",
            "days": ["Mon"],
            "strength": "hard",
            "stated": "Rajesh Sharma cannot teach Monday",
        }])
    )
    teacher = token(client, "t1")
    assert client.get("/window", headers=teacher).json()["submitted"] is False

    client.post(
        "/constraints", headers=teacher,
        json={"text": "Rajesh Sharma cannot teach Monday"},
    )
    assert client.get("/window", headers=teacher).json()["submitted"] is True


def test_with_no_model_configured_the_route_says_so_rather_than_failing_opaquely():
    client = build()
    response = client.post(
        "/constraints", headers=token(client, "t1"), json={"text": "no Mondays"}
    )
    assert response.status_code == 503
    assert "structured constraint" in response.json()["detail"]


# --- the window as a state machine ----------------------------------------


def test_a_closed_window_refuses_submissions():
    client = build(reply([]), window_open=False)
    response = client.post(
        "/constraints", headers=token(client, "t1"), json={"text": "no Mondays"}
    )
    assert response.status_code == 409
    assert "closed" in response.json()["detail"]


def test_an_open_window_refuses_to_generate():
    """
    The half people leave out. Generating from a partly-collected set produces a
    timetable that looks finished, gets published, and is wrong for whoever had
    not answered. The refusal names how many are outstanding.
    """
    client = build()
    response = client.post("/solve", headers=token(client, "dean"))

    assert response.status_code == 409
    assert "have not submitted" in response.json()["detail"]


def test_only_an_admin_can_close_the_window():
    client = build()
    assert client.post(
        "/window", headers=token(client, "t1"), json={"open": False}
    ).status_code == 403
    assert client.post(
        "/window", headers=token(client, "dean"), json={"open": False}
    ).status_code == 200


def test_the_outstanding_roster_is_shown_only_to_an_admin():
    """
    A list of colleagues who have not done a task yet is management information,
    not something every teacher should read about every other.
    """
    client = build()
    assert "outstanding" in client.get("/window", headers=token(client, "dean")).json()
    assert "outstanding" not in client.get("/window", headers=token(client, "t1")).json()


# --- solving --------------------------------------------------------------


def solved(client: TestClient) -> dict:
    """Close the window, solve, and poll to completion."""
    dean = token(client, "dean")
    client.post("/window", headers=dean, json={"open": False})

    started = client.post("/solve", headers=dean)
    assert started.status_code == 202, started.text
    poll_url = started.json()["poll"]

    for _ in range(300):
        body = client.get(poll_url, headers=dean).json()
        if body["status"] in ("done", "failed"):
            return body
    raise AssertionError("the solve never finished")


def test_solving_returns_202_and_a_poll_url_rather_than_blocking():
    client = build()
    body = solved(client)
    assert body["status"] == "done"
    assert body["hard_violations"] == 0


def test_the_poll_reports_every_stage_including_the_skipped_ones():
    client = build()
    stages = {s["name"]: s for s in solved(client)["stages"]}
    assert set(stages) == {"construction", "search", "improvement"}
    for stage in stages.values():
        if not stage["ran"]:
            assert stage["skipped_because"]


def test_an_unknown_job_id_is_a_404():
    client = build()
    assert client.get(
        "/solve/not-a-real-job", headers=token(client, "dean")
    ).status_code == 404


# --- the timetable --------------------------------------------------------


def test_there_is_no_timetable_before_one_is_generated():
    client = build()
    assert client.get("/timetable", headers=token(client, "s1")).status_code == 404


def test_a_student_sees_only_their_own_class():
    """
    **CLAIM 3.** Priya is in 9A and Arjun in 8B, and neither can see the other's
    lessons -- not because a handler compares ids, but because the filter is
    their own token's `sub` claim and there is no parameter to pass.
    """
    client = build()
    solved(client)

    priya = client.get("/timetable", headers=token(client, "s1")).json()
    arjun = client.get("/timetable", headers=token(client, "s2")).json()

    assert {r["subject"] for r in priya["rows"]} == {"Maths"}
    assert {r["subject"] for r in arjun["rows"]} == {"English"}
    assert priya["count"] == arjun["count"] == 2


def test_a_teacher_sees_their_own_lessons():
    client = build()
    solved(client)

    rows = client.get("/timetable", headers=token(client, "t1")).json()["rows"]
    assert {r["subject"] for r in rows} == {"Maths"}
    assert all(r["teacher"] == "Rajesh Sharma" for r in rows)


def test_an_admin_sees_everything():
    client = build()
    solved(client)

    everything = client.get("/timetable", headers=token(client, "dean")).json()
    assert everything["count"] == 4


def test_a_student_with_no_class_is_told_so_rather_than_shown_a_free_week():
    """
    An empty list looks like a free week. Saying "you are not assigned to a
    class yet" is the difference between a bug report and a correction.
    """
    client = build()
    solved(client)

    body = client.get("/timetable", headers=token(client, "s3")).json()
    assert body["count"] == 0
    assert "not assigned to a class" in body["note"]


def test_each_row_carries_its_duration_alongside_the_subject():
    """Asked for directly: "40 min" says more than "1 period" on a printed sheet."""
    client = build()
    solved(client)

    row = client.get("/timetable", headers=token(client, "s1")).json()["rows"][0]
    assert row["minutes"] == 40
    assert row["starts"].count(":") == 1
    assert row["room"] in {"Room 1", "Room 2"}


# --- metrics --------------------------------------------------------------


def test_metrics_report_the_institution_the_window_and_the_last_solve():
    client = build()
    solved(client)

    body = client.get("/metrics", headers=token(client, "dean")).json()
    assert body["institution"]["events"] == 4
    assert body["window"]["expected"] == 3        # t1, t2 and the dean who teaches
    assert body["last_solve"]["status"] == "done"
    assert body["jobs_run"] >= 1


# --- the constraints must actually bind ------------------------------------


def test_a_submitted_constraint_is_honoured_by_the_solve():
    """
    **THE BUG THE FIRST END-TO-END WALKTHROUGH FOUND**, and the reason that
    walkthrough was worth running even with 24 tests already green.

    "Rajesh Sharma cannot teach Monday" was accepted, reported back as
    "Recorded ... unavailable Mon all day (hard)" -- and his Monday lessons were
    then scheduled on Monday. parse_institution narrows allowed_atoms for hard
    requests it reads from the FILE; a constraint arriving later through the API
    only landed in the constraints list, and /solve read the un-narrowed problem.

    No test caught it because every test asserted the request was accepted, and
    acceptance was exactly the part that worked. Nothing asserted the timetable
    then respected it.
    """
    client = build(
        reply([{
            "person": "Rajesh Sharma",
            "days": ["Mon"],
            "strength": "hard",
            "stated": "Rajesh Sharma cannot teach Monday",
        }])
    )
    teacher = token(client, "t1")
    accepted = client.post(
        "/constraints", headers=teacher,
        json={"text": "Rajesh Sharma cannot teach Monday"},
    )
    assert accepted.json()["results"][0]["status"] == "ok"

    body = solved(client)
    assert body["status"] == "done"
    assert body["hard_violations"] == 0

    mine = client.get("/timetable", headers=teacher).json()["rows"]
    assert mine, "the teacher ended up with no lessons at all"
    assert all(row["day"] != "Mon" for row in mine), (
        f"scheduled on Monday despite an accepted Monday block: {mine}"
    )


def test_an_unconstrained_teacher_is_unaffected_by_somebody_elses_request():
    """
    The other half: applying constraints must narrow only the person who asked.
    A rebuild that widened or narrowed everyone would pass the test above while
    being completely wrong.
    """
    client = build(
        reply([{
            "person": "Rajesh Sharma",
            "days": ["Mon"],
            "strength": "hard",
            "stated": "Rajesh Sharma cannot teach Monday",
        }])
    )
    client.post(
        "/constraints", headers=token(client, "t1"),
        json={"text": "Rajesh Sharma cannot teach Monday"},
    )
    solved(client)

    others = client.get("/timetable", headers=token(client, "t2")).json()
    assert others["count"] == 2, "the untouched teacher lost lessons"

def test_signing_in_returns_the_join_code_as_registering_does():
    """
    FOUND ON THE LIVE SITE, by signing in instead of registering.

    RegisterResponse carried `code`; TokenResponse did not. So the page's header
    rendered "Signed in as t_anita_desai at join code" followed by an EMPTY
    element -- which reads as broken rather than merely absent, and leaves a
    returning teacher unable to see which institution they are in. On a
    deliberately multi-tenant system, where the code is the only thing naming
    the tenant to a human, that is the one field worth returning.

    It gives nothing away: the caller has just typed that code and proved a
    password against it, and it is already a signed claim inside the very token
    being handed back.
    """
    client = build()
    body = client.post(
        "/auth/login", json={"code": CODE, "person_id": "dean", "password": PASSWORD}
    ).json()

    assert body["code"] == CODE, "the join code must come back with the token"
    assert body["person_id"] == "dean"


def test_the_code_returned_on_sign_in_matches_the_one_inside_the_token():
    """
    Two sources for one fact, so they must agree. The header shows `code`, while
    every later request is authorised from the token's `tenant` claim. If those
    ever disagreed the page would name one institution and act on another.
    """
    import jwt as pyjwt

    client = build()
    body = client.post(
        "/auth/login", json={"code": CODE, "person_id": "dean", "password": PASSWORD}
    ).json()

    claims = pyjwt.decode(body["access_token"], options={"verify_signature": False})
    assert claims["tenant"] == body["code"]


def test_closing_the_window_answers_in_the_same_shape_as_reading_it():
    """
    FOUND ON THE LIVE SITE. "2 of 2 submitted." became "2 of 0 submitted." the
    moment the admin closed the window.

    POST /window returned open/received/outstanding and omitted "expected",
    while GET /window returns it. The page renders `${win.expected || 0}`, so a
    MISSING field became a confident zero rather than a blank -- the worst way
    for a gap to show, because it reads as a fact.

    Asserting the KEY SETS match, rather than listing them here, so a field
    added to one and not the other fails immediately. This is the third bug of
    exactly this shape today: TokenResponse without the join code, adopt()
    without "signin", and this.
    """
    client = build()
    head = token(client, "dean")

    reading = client.get("/window", headers=head).json()
    closing = client.post("/window", json={"open": False}, headers=head).json()

    assert closing["expected"] == reading["expected"]
    assert set(reading) - {"submitted"} <= set(closing), (
        f"POST /window is missing {sorted(set(reading) - {'submitted'} - set(closing))}"
    )


def test_a_timetable_row_says_which_class_the_lesson_is_for():
    """
    On an administrator's whole-week view every cell read "Mathematics / Room 2
    / Anita Desai" with no way to tell one class's maths from another's. For a
    teacher or a student the class is implicit; for the person looking at the
    whole school it is the single most important field.
    """
    client = build()
    head = token(client, "dean")
    client.post("/window", json={"open": False}, headers=head)

    started = client.post("/solve", headers=head)
    assert started.status_code == 202, started.text
    for _ in range(300):
        poll = client.get(f"/solve/{started.json()['job_id']}", headers=head).json()
        if poll.get("status") in ("done", "failed", "error"):
            break
        time.sleep(0.1)
    assert poll["status"] == "done", poll

    rows = client.get("/timetable", headers=head).json()["rows"]
    assert rows, "no rows to check"
    assert all("group" in r for r in rows), "a row omits the class"
    assert any(r["group"] for r in rows), "every row's class is empty"