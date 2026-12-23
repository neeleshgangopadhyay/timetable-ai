"""
The demo seeder.

WHAT IS WORTH TESTING HERE, and what is not. `api/seed.py` prints a table and
exits; the table is not worth asserting line by line. Two things are:

  1. IT IS A CLIENT, NOT A BACKDOOR. Its whole design claim is that it registers
     through the same public routes a browser uses, with no privileged access
     and no import of AppState. If that claim ever stopped being true -- if
     somebody "fixed" a failure by reaching into the process -- registration
     would be silently untested by the one path that exercises it end to end.
     The tests below drive `main()` against a REAL application, so the claim is
     checked rather than described.
  2. ITS ERROR HANDLING IS THE INTERESTING PART. A seeder that reports success
     having registered nobody is worse than one that crashes, and the HTTP error
     path is the branch nobody exercises by hand because it needs a broken
     server to reach.

NO SOCKETS. `post()` is redirected through a TestClient, so these tests need no
listening port and cannot hang on one. `post()` itself is then tested directly
against a fake urlopen, which is the only way to reach the URLError branch.
"""

from __future__ import annotations

import json
import urllib.error
from io import BytesIO

import pytest

pytest.importorskip("fastapi", reason="seeding registers through the API")
pytest.importorskip("jwt")

from fastapi.testclient import TestClient            # noqa: E402

from api import seed                                 # noqa: E402
from api.main import AppState, create_app            # noqa: E402


@pytest.fixture
def served(monkeypatch):
    """
    A real application, reached the way the seeder reaches a server.

    `password_iterations` is dropped to 1,000 from the production 600,000. The
    seeder creates five accounts, and at production cost that is five PBKDF2
    derivations -- the measured cause of this suite once being nine times too
    slow. The hashing itself is tested in tests/test_auth.py; paying for it
    again here would buy nothing.
    """
    client = TestClient(create_app(AppState(secret="s" * 32, password_iterations=1_000)))
    calls: list[tuple[str, dict]] = []

    def through_the_app(url: str, path: str, body: dict) -> tuple[int, dict]:
        calls.append((path, body))
        response = client.post(path, json=body)
        return response.status_code, response.json()

    monkeypatch.setattr(seed, "post", through_the_app)
    return client, calls


def run(monkeypatch, *args) -> int:
    monkeypatch.setattr("sys.argv", ["api.seed", *args])
    return seed.main()


# --- 1. the happy path, against a real application -----------------------

def test_seeding_registers_the_admin_every_teacher_and_one_pupil_per_group(served, monkeypatch, capsys):
    """
    Rosewood has one admin, two teachers and two classes, so five accounts. The
    count is asserted by ROLE rather than as a total, because a loop that
    silently registered nobody and a loop that registered everybody twice would
    both pass a bare total.
    """
    client, calls = served
    assert run(monkeypatch) == 0

    paths = [path for path, _ in calls]
    assert paths.count("/register/admin") == 1
    assert paths.count("/register/teacher") == 2
    assert paths.count("/register/student") == 2

    out = capsys.readouterr().out
    assert "Rosewood Secondary School" in out
    assert "Rajesh Sharma" in out and "Meera Iyer" in out
    assert "Class 9A" in out and "Class 10A" in out


def test_every_account_is_created_through_a_public_route_and_can_sign_in(served, monkeypatch, capsys):
    """
    THE CLAIM IN THE MODULE DOCSTRING, CHECKED. Registering is only half of it:
    an account that exists but cannot sign in would still print a tidy table.
    So the join code and one id are read back out of the seeder's own output and
    used to sign in, exactly as a person reading that table would.
    """
    client, _ = served
    assert run(monkeypatch, "--password", "a-test-password") == 0

    lines = capsys.readouterr().out.splitlines()
    code = next(l.split()[-1] for l in lines if "join code" in l)
    teachers = [l.split()[1] for l in lines if l.strip().startswith("teacher")]
    assert teachers, "no teacher row was printed"

    signed_in = client.post("/auth/login", json={
        "code": code, "person_id": teachers[0], "password": "a-test-password",
    })
    assert signed_in.status_code == 200
    assert "teacher" in signed_in.json()["roles"]


def test_the_password_given_on_the_command_line_is_the_one_that_works(served, monkeypatch, capsys):
    """
    The payload file carries a `password` field of its own. `--password` has to
    REPLACE it, not sit beside it -- otherwise the table prints one password and
    the accounts have another, and every sign-in fails for a reason nobody can
    see.
    """
    client, calls = served
    run(monkeypatch, "--password", "chosen-on-the-command-line")

    for path, body in calls:
        assert body["password"] == "chosen-on-the-command-line", path


def test_a_different_institution_file_can_be_seeded(served, monkeypatch, tmp_path, capsys):
    """`--file` is why this is a tool rather than a script with a constant in it."""
    payload = json.loads(open("examples/rosewood-school.json", encoding="utf-8").read())
    payload["institution"]["institution"]["name"] = "Hillcrest Kindergarten"
    other = tmp_path / "hillcrest.json"
    other.write_text(json.dumps(payload), encoding="utf-8")

    assert run(monkeypatch, "--file", str(other)) == 0
    assert "Hillcrest Kindergarten" in capsys.readouterr().out


# --- 2. the failure branches -------------------------------------------

def test_a_missing_file_is_reported_and_nothing_is_registered(served, monkeypatch, capsys):
    client, calls = served
    assert run(monkeypatch, "--file", "no/such/school.json") == 2

    assert calls == [], "a missing file must not reach the server at all"
    assert "no such file" in capsys.readouterr().err


def test_a_refused_admin_registration_stops_rather_than_seeding_orphans(monkeypatch, capsys):
    """
    THE BRANCH THAT MATTERS. Without the join code from the admin's reply there
    is nothing to attach teachers to, so carrying on would register nobody while
    printing a table that looks almost right. It must stop, and say why.
    """
    def refused(url, path, body):
        return 409, {"detail": "that institution already exists"}

    monkeypatch.setattr(seed, "post", refused)
    assert run(monkeypatch) == 1

    err = capsys.readouterr().err
    assert "the admin could not be registered" in err
    assert "409" in err
    assert "that institution already exists" in err, "the server's reason must survive"


def test_one_failed_teacher_does_not_abandon_the_remaining_accounts(served, monkeypatch, capsys):
    """
    A duplicate name or a claimed person makes ONE registration fail. The run
    should report that row and keep going: a half-seeded school you can still
    sign in to beats no school at all, and the exit code stays 0 because the
    institution itself was created.
    """
    client, calls = served
    real = seed.post

    def fail_the_first_teacher(url, path, body):
        if path == "/register/teacher" and body["name"] == "Rajesh Sharma":
            return 409, {"detail": "two people of that name are unclaimed"}
        return real(url, path, body)

    monkeypatch.setattr(seed, "post", fail_the_first_teacher)
    assert run(monkeypatch) == 0

    out = capsys.readouterr().out
    assert "Rajesh Sharma failed (409)" in out
    assert "Meera Iyer" in out, "the second teacher must still be registered"
    assert "Class 10A" in out, "the students must still be registered"


# --- 3. post(), which only a fake transport can reach --------------------

def fake_urlopen(status=201, payload=b'{"ok": true}'):
    class Response:
        def __init__(self):
            self.status = status
        def read(self):
            return payload
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return False
    return lambda request, timeout=None: Response()


def test_post_returns_the_status_and_the_decoded_body(monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen())
    assert seed.post("http://x", "/register/admin", {"a": 1}) == (201, {"ok": True})


def test_post_sends_json_to_the_joined_url_without_a_doubled_slash(monkeypatch):
    seen = {}

    def capture(request, timeout=None):
        seen["url"] = request.full_url
        seen["body"] = json.loads(request.data)
        seen["type"] = request.headers.get("Content-type")
        return fake_urlopen()(request)

    monkeypatch.setattr("urllib.request.urlopen", capture)
    seed.post("http://host:8000/", "/register/admin", {"name": "Anita"})

    assert seen["url"] == "http://host:8000/register/admin"
    assert seen["body"] == {"name": "Anita"}
    assert seen["type"] == "application/json"


def test_an_http_error_yields_its_code_and_its_json_detail(monkeypatch):
    """
    A 409 from FastAPI carries the reason in its BODY. urllib raises on 4xx, so
    reading the body off the exception is the only way to keep it -- and losing
    it is precisely the Cloudflare incident of Session 6, where a diagnostic
    discarded the plain-text error that said what was wrong.
    """
    def raise_409(request, timeout=None):
        raise urllib.error.HTTPError(
            request.full_url, 409, "Conflict", {},
            BytesIO(b'{"detail": "that name is ambiguous"}'),
        )

    monkeypatch.setattr("urllib.request.urlopen", raise_409)
    assert seed.post("http://x", "/p", {}) == (409, {"detail": "that name is ambiguous"})


def test_an_http_error_with_an_html_body_still_reports_something_readable(monkeypatch):
    """
    A proxy or a sleeping host answers with HTML, not JSON. Parsing that as JSON
    raises, and an unhandled raise here would hide the status code -- the one
    piece of information that says what to do next.
    """
    def raise_502(request, timeout=None):
        raise urllib.error.HTTPError(
            request.full_url, 502, "Bad Gateway", {},
            BytesIO(b"<html><body>Bad Gateway</body></html>" + b"x" * 500),
        )

    monkeypatch.setattr("urllib.request.urlopen", raise_502)
    status, body = seed.post("http://x", "/p", {})

    assert status == 502
    assert "Bad Gateway" in body["detail"]
    assert len(body["detail"]) <= 300, "a wall of HTML must be truncated"


def test_an_unreachable_server_says_how_to_start_one(monkeypatch, capsys):
    """
    The commonest failure by far: running the seeder before the server. The
    message names the command to fix it, because "connection refused" alone
    sends people looking for a network problem they do not have.
    """
    def refuse(request, timeout=None):
        raise urllib.error.URLError("Connection refused")

    monkeypatch.setattr("urllib.request.urlopen", refuse)
    with pytest.raises(SystemExit) as exit_info:
        seed.post("http://127.0.0.1:8000", "/p", {})

    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "could not reach" in err
    assert "uvicorn api.server:app" in err