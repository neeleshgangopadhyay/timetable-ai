"""
Registration and institution isolation (Phase 11).

The claim worth testing here is not "registration works". It is that **one
institution cannot reach another**, which is a new failure mode the server did
not have while it served exactly one school. Getting it wrong would not raise an
error or look broken: a teacher would simply see somebody else's timetable, and
every existing test would still pass.

So the tests below are ordered by what getting them wrong would cost:

**1. A token for one institution cannot read another.** The code lives in the
signed token, so there is no parameter to tamper with -- the same argument as
the timetable filter, one level up.

**2. A person id is unique within an institution, not across the server.** Two
schools may both have a `t_rajesh_sharma`, so sign-in takes the join code too.
Without it, the first school to register a name would own that login everywhere.

**3. What a teacher says they teach is not an assignment.** Inventing activities
from a registration form would put lessons on a timetable nobody approved.
"""

import json

import pytest

fastapi = pytest.importorskip("fastapi", reason="only the API layer needs FastAPI")
pytest.importorskip("jwt", reason="only the API layer needs PyJWT")

from fastapi.testclient import TestClient              # noqa: E402

from api.main import AppState, create_app              # noqa: E402
from api.tenants import CODE_LENGTH                    # noqa: E402

SECRET = "x" * 32
PASSWORD = "a-long-enough-password"
TEST_ITERATIONS = 1_000

SCHOOL = {
    "institution": {"name": "Rosewood Secondary", "type": "school"},
    "grid": {
        "day_start": "08:30",
        "period_minutes": 40,
        "days": [{"name": "Mon", "periods": 6}, {"name": "Tue", "periods": 6},
                 {"name": "Wed", "periods": 6}, {"name": "Thu", "periods": 6}],
        "breaks": [{"after_period": 3, "minutes": 20, "name": "Break"}],
    },
    "people": [{"id": "t1", "name": "Existing Teacher", "roles": ["teacher"]}],
    "rooms": [{"id": "c1", "name": "Room 1", "kind": "classroom", "capacity": 45}],
    "groups": [{"id": "g9", "name": "Class 9A", "size": 42}],
    "activities": [{"id": "m9", "subject": "Maths", "teacher": "t1", "group": "g9",
                    "sessions": 4, "duration_periods": 1}],
}


def client() -> TestClient:
    return TestClient(
        create_app(AppState(secret=SECRET, password_iterations=TEST_ITERATIONS))
    )


def school(name: str = "Rosewood Secondary") -> dict:
    payload = json.loads(json.dumps(SCHOOL))
    payload["institution"]["name"] = name
    return payload


def register_admin(c: TestClient, name="Anita Nair", *, title="principal",
                   teaches=False, institution=None, password=PASSWORD):
    return c.post("/register/admin", json={
        "name": name, "password": password, "title": title, "teaches": teaches,
        "institution": institution if institution is not None else school(),
    })


def auth(body: dict) -> dict:
    return {"Authorization": f"Bearer {body['access_token']}"}


# --- 1. isolation ---------------------------------------------------------


def test_a_token_for_one_institution_cannot_read_another():
    c = client()
    rosewood = register_admin(c, "Anita Nair").json()
    hillview = register_admin(
        c, "Vikram Reddy", title="dean", institution=school("Hillview Academy")
    ).json()

    assert rosewood["code"] != hillview["code"]
    assert c.get("/institution", headers=auth(rosewood)).json()["name"] == "Rosewood Secondary"
    assert c.get("/institution", headers=auth(hillview)).json()["name"] == "Hillview Academy"


def test_a_teacher_cannot_sign_in_at_an_institution_they_did_not_join():
    c = client()
    rosewood = register_admin(c, "Anita Nair").json()
    hillview = register_admin(
        c, "Vikram Reddy", title="dean", institution=school("Hillview Academy")
    ).json()

    joined = c.post("/register/teacher", json={
        "code": rosewood["code"], "name": "Rajesh Sharma", "password": PASSWORD,
    }).json()

    elsewhere = c.post("/auth/login", json={
        "code": hillview["code"], "person_id": joined["person_id"], "password": PASSWORD,
    })
    assert elsewhere.status_code == 401

    at_home = c.post("/auth/login", json={
        "code": rosewood["code"], "person_id": joined["person_id"], "password": PASSWORD,
    })
    assert at_home.status_code == 200


def test_a_wrong_password_and_an_unknown_institution_are_indistinguishable():
    """Otherwise the login form doubles as a way to enumerate join codes."""
    c = client()
    admin = register_admin(c).json()

    wrong_password = c.post("/auth/login", json={
        "code": admin["code"], "person_id": admin["person_id"], "password": "nope",
    })
    unknown_code = c.post("/auth/login", json={
        "code": "ZZZZZZ", "person_id": admin["person_id"], "password": PASSWORD,
    })

    assert wrong_password.status_code == unknown_code.status_code == 401
    assert wrong_password.json()["detail"] == unknown_code.json()["detail"]


def test_a_token_whose_institution_has_vanished_asks_for_a_fresh_sign_in():
    """
    The free host sleeps and the registry goes with it. From the holder's side
    an evaporated institution and an expired token are the same event, so they
    get the same answer rather than a message about hosting.
    """
    c = client()
    admin = register_admin(c).json()
    app_state: AppState = c.app.state.store
    app_state.registry = type(app_state.registry)()          # everything gone

    response = c.get("/institution", headers=auth(admin))
    assert response.status_code == 401
    assert response.json()["detail"] == "sign in again"


# --- 2. identity ----------------------------------------------------------


def test_the_registering_admin_is_a_real_person_in_the_institution():
    """
    Not a login bolted on beside the schema. If the admin is not in `people`,
    nothing can ever be scheduled against them.
    """
    c = client()
    admin = register_admin(c, "Anita Nair").json()
    body = c.get("/institution", headers=auth(admin)).json()
    assert admin["person_id"].startswith("p_")
    assert body["name"] == "Rosewood Secondary"


def test_a_principal_who_teaches_is_one_account_holding_both_capabilities():
    """
    Two accounts would not clash with each other, so she could be booked into a
    lecture and a meeting in the same period.
    """
    c = client()
    admin = register_admin(c, "Anita Nair", teaches=True).json()
    assert "admin" in admin["roles"]
    assert "teacher" in admin["roles"]
    assert "principal" in admin["roles"]

    me = c.get("/me", headers=auth(admin)).json()
    assert set(me["roles"]) == set(admin["roles"])


def test_two_people_with_the_same_name_get_different_accounts():
    c = client()
    admin = register_admin(c).json()
    first = c.post("/register/teacher", json={
        "code": admin["code"], "name": "Rajesh Sharma", "password": PASSWORD}).json()
    second = c.post("/register/teacher", json={
        "code": admin["code"], "name": "Rajesh Sharma", "password": PASSWORD}).json()

    assert first["person_id"] != second["person_id"]
    assert second["person_id"].endswith("_2")


def test_only_a_recognised_administrative_title_is_accepted():
    c = client()
    for title in ("principal", "dean", "student_welfare", "registrar"):
        assert register_admin(c, f"Someone {title}", title=title).status_code == 201
    refused = register_admin(c, "Imposter", title="caretaker")
    assert refused.status_code == 422
    assert "principal" in refused.json()["detail"]


def test_a_short_password_is_refused_before_an_account_exists():
    c = client()
    assert register_admin(c, "Anita Nair", password="short").status_code == 422


# --- 3. joining -----------------------------------------------------------


def test_a_student_joins_by_the_class_name_they_actually_know():
    """`Class 9A` is what is on their timetable; `g9` is an internal id."""
    c = client()
    admin = register_admin(c).json()
    joined = c.post("/register/student", json={
        "code": admin["code"], "name": "Priya Das", "password": PASSWORD,
        "group": "Class 9A",
    })
    assert joined.status_code == 201
    assert joined.json()["person_id"].startswith("s_")


def test_a_student_without_a_class_is_refused_rather_than_shown_an_empty_week():
    c = client()
    admin = register_admin(c).json()
    refused = c.post("/register/student", json={
        "code": admin["code"], "name": "Lost Child", "password": PASSWORD})
    assert refused.status_code == 422
    assert "which class" in refused.json()["detail"]


def test_a_class_that_does_not_exist_is_named_along_with_the_ones_that_do():
    c = client()
    admin = register_admin(c).json()
    refused = c.post("/register/student", json={
        "code": admin["code"], "name": "Priya Das", "password": PASSWORD,
        "group": "Class 12Z",
    })
    assert refused.status_code == 404
    assert "Class 9A" in refused.json()["detail"]


def test_an_unknown_join_code_is_a_404_not_a_new_institution():
    c = client()
    refused = c.post("/register/teacher", json={
        "code": "ZZZZZZ", "name": "Nobody", "password": PASSWORD})
    assert refused.status_code == 404


def test_a_join_code_is_accepted_however_a_human_types_it():
    c = client()
    admin = register_admin(c).json()
    code = admin["code"]
    for spelling in (code.lower(), f" {code} ", f"{code[:3]}-{code[3:]}"):
        assert c.post("/register/teacher", json={
            "code": spelling, "name": "Rajesh Sharma", "password": PASSWORD,
        }).status_code == 201


def test_join_codes_contain_no_character_a_human_would_misread():
    """
    Codes get read down a phone. O/0 and I/1/L are the pairs people reliably
    confuse, and mapping one to the other would let two codes name one school.
    """
    c = client()
    codes = [register_admin(c, f"Admin {n}").json()["code"] for n in range(25)]
    assert all(len(code) == CODE_LENGTH for code in codes)
    assert not set("".join(codes)) & set("AEIOU01IL")


# --- 4. what registration does NOT do -------------------------------------


def test_the_subjects_a_teacher_names_do_not_become_lessons():
    """
    How many sessions a subject gets, for which class, and how long each runs is
    the admin's decision. Inventing activities from a registration form would
    put lessons on a timetable nobody approved -- so the teacher's own week is
    empty until an admin assigns them something.
    """
    c = client()
    admin = register_admin(c).json()
    before = len(c.get("/institution", headers=auth(admin)).json().get("activities", []) or [])

    joined = c.post("/register/teacher", json={
        "code": admin["code"], "name": "Rajesh Sharma", "password": PASSWORD,
        "subjects": ["Maths", "Physics", "Chemistry"],
    }).json()

    after = len(c.get("/institution", headers=auth(admin)).json().get("activities", []) or [])
    assert after == before

    tenant = c.app.state.store.registry.get(admin["code"])
    assert tenant.declared_subjects[joined["person_id"]] == ["Maths", "Physics", "Chemistry"]
    assert tenant.institution.events_for(joined["person_id"]) == []


def test_registering_students_does_not_shrink_the_class():
    """
    A class of 42 is a class of 42 whether three children have signed up or all
    of them. Resizing a group to the number of sign-ups would shrink the problem
    and make a too-small room look adequate.
    """
    c = client()
    admin = register_admin(c).json()
    tenant = c.app.state.store.registry.get(admin["code"])
    assert tenant.institution.groups["g9"].size == 42

    for name in ("Priya Das", "Arjun Rao", "Sunil Menon"):
        c.post("/register/student", json={
            "code": admin["code"], "name": name, "password": PASSWORD,
            "group": "Class 9A"})

    assert tenant.institution.groups["g9"].size == 42


def test_a_newly_joined_student_sees_their_cohorts_lessons_without_a_rebuild():
    """
    A student is not a resource on any event -- their cohort is -- so being in
    `people` with a group is all it takes. This is the step that looks missing.
    """
    c = client()
    admin = register_admin(c).json()
    joined = c.post("/register/student", json={
        "code": admin["code"], "name": "Priya Das", "password": PASSWORD,
        "group": "Class 9A"}).json()

    tenant = c.app.state.store.registry.get(admin["code"])
    assert tenant.institution.events_for(joined["person_id"]) == ["m9#0", "m9#1", "m9#2", "m9#3"]