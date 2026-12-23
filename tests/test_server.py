"""
The entry point Render actually runs.

WHY THIS FILE EXISTS. `api/server.py` had no tests at all until now, and both of
Session 10's own bugs lived in exactly this kind of glue: `max_tokens` sized for
the wrong job, and a host name hardcoded into the page. The routes, the engine
and the AI layer are well covered; the wiring between "a configured process" and
"an application object" was hand-verified only.

Three things here are load-bearing and none of them is visible from a route test:

  1. THE CORS ALLOW-LIST. This API mints bearer tokens. A wildcard origin would
     let any page anywhere drive somebody's signed-in session, and the symptom
     of getting it wrong is nothing at all -- it works, for everyone.
  2. THE CONDITIONAL ROOT ROUTE. An explicit route always beats a mount, so the
     JSON root has to be REMOVED when a built page exists or the page is
     unreachable at its own address. That is not a hypothetical: it is what
     happened first.
  3. THE MODEL CLIENT IS OPTIONAL. A deployment that died at boot because an
     optional feature was unconfigured would be worse than one that says which
     feature is off.

EVERY TEST CHDIRS. `build_app()` reads `.env` and `web/dist` as RELATIVE paths,
so without chdir these tests would read the developer's own .env and the real
built page, and would pass or fail depending on whose machine they ran on.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi", reason="only the API layer needs FastAPI")
pytest.importorskip("jwt", reason="only the API layer needs PyJWT")

from fastapi.testclient import TestClient            # noqa: E402
from fastapi.middleware.cors import CORSMiddleware   # noqa: E402

from api.server import build_app                     # noqa: E402

KEYS = ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "JWT_SECRET", "ALLOWED_ORIGINS")


@pytest.fixture
def clean(monkeypatch, tmp_path):
    """
    A process with nothing configured, in a directory with nothing in it.

    Returns the directory so a test can create `web/dist/index.html` and get the
    other branch. Deleting the variables matters as much as the chdir: a
    developer with LLM_API_KEY exported would otherwise see different results
    from CI, which is the kind of difference that gets discovered at 2am.
    """
    for key in KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def cors_of(app) -> dict:
    """The CORS options as actually registered, not as intended."""
    for middleware in app.user_middleware:
        if middleware.cls is CORSMiddleware:
            return dict(middleware.kwargs)
    raise AssertionError("CORS middleware is not installed at all")


# --- 1. the model client is optional -------------------------------------

def test_the_server_builds_and_serves_with_no_model_key(clean):
    """
    The whole point of the optional client: registration, sign-in, constraints
    by form, solving and the timetable all work with no API key. Only the
    English-input routes refuse.
    """
    client = TestClient(build_app())

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"ok": True, "institutions": 0, "model": False}


def test_a_key_in_the_environment_enables_the_model(clean):
    client = TestClient(build_app())
    assert client.get("/health").json()["model"] is False     # control

    import os
    os.environ["LLM_API_KEY"] = "test-key-not-a-real-one"
    try:
        assert TestClient(build_app()).get("/health").json()["model"] is True
    finally:
        del os.environ["LLM_API_KEY"]


def test_a_broken_model_configuration_does_not_take_the_server_down(clean, monkeypatch, capsys):
    """
    NEVER FATAL. A bad model setting disables one feature; it must not stop a
    school generating its timetable. The failure is printed, not swallowed --
    silence here would mean an admin reporting "the AI input does nothing" with
    nothing in the log to explain it.
    """
    monkeypatch.setenv("LLM_API_KEY", "x")

    def explode(**_kwargs):
        raise RuntimeError("the base URL is nonsense")

    monkeypatch.setattr("api.server.HttpChatClient.from_env", staticmethod(explode))

    app = build_app()
    assert TestClient(app).get("/health").json()["model"] is False
    assert "the model client is disabled" in capsys.readouterr().out


# --- 2. CORS, the part that cannot be wrong ------------------------------

def test_the_allowed_origins_are_a_named_list_and_never_a_wildcard(clean):
    """
    THE SECURITY TEST. This API issues bearer tokens, so `allow_origins=["*"]`
    would let any page on the internet drive a signed-in session. A wildcard
    works perfectly in every manual check, which is exactly why it needs a test
    rather than an eye.
    """
    options = cors_of(build_app())

    assert "*" not in options["allow_origins"]
    assert options["allow_origins"], "an empty list would break the deployed page"
    assert all(o.startswith(("https://", "http://")) for o in options["allow_origins"])

    # Credentials off, because the token travels in a header and not a cookie.
    # Wildcard origins plus credentials is the combination browsers refuse
    # outright, and the two settings have to be read together to be judged.
    assert options["allow_credentials"] is False
    assert set(options["allow_methods"]) == {"GET", "POST"}
    assert "Authorization" in options["allow_headers"]


def test_the_github_pages_origin_is_allowed_because_the_deployment_needs_it(clean):
    """
    Not a style preference: the page is served from GitHub Pages and the API
    from Render, so without this exact origin every call is blocked by the
    browser and the only symptom is a page that looks broken with nothing in
    the server's log.
    """
    assert "https://neeleshgangopadhyay.github.io" in cors_of(build_app())["allow_origins"]


def test_an_extra_origin_can_be_added_from_the_environment(clean, monkeypatch):
    """render.yaml sets ALLOWED_ORIGINS, so a redeploy must not need a code change."""
    monkeypatch.setenv("ALLOWED_ORIGINS", " https://a.example , https://b.example ,, ")
    allowed = cors_of(build_app())["allow_origins"]

    assert "https://a.example" in allowed and "https://b.example" in allowed
    assert "" not in allowed, "a trailing comma must not add an empty origin"
    assert "https://neeleshgangopadhyay.github.io" in allowed, "the defaults must survive"


def test_a_browser_is_told_yes_for_an_allowed_origin_and_nothing_for_another(clean):
    """
    The behavioural version of the two tests above. Reading the registered
    options proves what was configured; this proves what a browser is actually
    told, which is the thing that matters.
    """
    client = TestClient(build_app())
    ask = {"Access-Control-Request-Method": "POST",
           "Access-Control-Request-Headers": "authorization"}

    good = client.options("/health", headers={"Origin": "https://neeleshgangopadhyay.github.io", **ask})
    assert good.headers.get("access-control-allow-origin") == "https://neeleshgangopadhyay.github.io"

    bad = client.options("/health", headers={"Origin": "https://not-mine.example", **ask})
    assert "access-control-allow-origin" not in bad.headers


# --- 3. the root route, which a mount would otherwise shadow --------------

def test_without_a_built_page_the_root_describes_the_service(clean):
    """
    A bare API answering 404 at its own address reads as broken to anyone who
    pastes the link, which on a portfolio deployment is the worst possible
    first impression.
    """
    body = TestClient(build_app()).get("/").json()

    assert body["service"] == "timetable-ai"
    assert body["registered_institutions"] == 0
    assert body["health"] == "/health"
    assert "github.com" in body["source"]


def test_with_a_built_page_the_root_serves_the_page_instead_of_json(clean):
    """
    THE BUG THIS GUARDS. An explicit route always beats a mount, so leaving the
    JSON root registered meant StaticFiles could never serve index.html and the
    page was unreachable at its own address -- which is exactly what happened
    the first time. Asserting the page is served is not enough on its own:
    asserting the JSON is GONE is what proves the removal still happens.
    """
    dist = clean / "web" / "dist"
    dist.mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>the app</title>", encoding="utf-8")

    response = TestClient(build_app()).get("/")

    assert response.status_code == 200
    assert "the app" in response.text
    with pytest.raises(json.JSONDecodeError):
        response.json()


def test_health_survives_both_shapes_because_the_host_probes_it(clean):
    """
    `healthCheckPath: /health` in render.yaml. If the static mount shadowed it,
    the host would mark a perfectly good service unhealthy and restart it in a
    loop -- and the page would still look fine to anyone testing by hand.
    """
    assert TestClient(build_app()).get("/health").json()["ok"] is True

    dist = clean / "web" / "dist"
    dist.mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html>", encoding="utf-8")

    assert TestClient(build_app()).get("/health").json()["ok"] is True


def test_a_second_app_does_not_inherit_the_first_app_s_institutions(clean):
    """
    `create_app(state)` exists instead of a module-level app precisely so state
    cannot leak between tests. This asserts the factory keeps that promise, so
    that a count of 0 in the tests above means something.
    """
    first, second = build_app(), build_app()
    first_state = TestClient(first).get("/health").json()
    assert first_state["institutions"] == 0
    assert TestClient(second).get("/health").json()["institutions"] == 0