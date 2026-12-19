"""
The entry point uvicorn and Render actually run.

`api/main.py` deliberately exposes `create_app(state)` and no module-level app:
a test that cannot build a fresh application is a test that leaks state into the
next one. But a factory is not something `uvicorn api.main:app` can import, so
the wiring between "a configured process" and "an application object" lives
here, in one small file with no logic in it.

WHY THERE IS NO INSTITUTION HERE. The server starts empty. Institutions arrive
by registration -- an admin signs up and creates theirs -- so there is nothing
to seed and no demo school baked into the deployment. A fresh process knows
about no schools at all, and that is the correct state rather than a missing step.

WHAT IS LOST ON RESTART, stated plainly because the deployment target makes it
certain rather than theoretical: everything. Render's free web service has an
ephemeral filesystem and spins down after fifteen idle minutes, taking every
registered account and institution with it. That is a chosen trade-off for a
portfolio deployment, not an oversight; swapping the registry and UserStore for
a real store is the whole of the work to change it.
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.auth import load_secret
from api.main import AppState, create_app
from llm.client import HttpChatClient, _load_dotenv


def build_app() -> FastAPI:
    """
    Assemble the application from the environment.

    The model client is OPTIONAL and its absence is not an error. Without
    LLM_API_KEY the English-input routes refuse with a clear message and every
    other route -- registration, sign-in, constraints by form, solving, the
    timetable -- works exactly as it does with one. A deployment that fell over
    at boot because an optional feature was unconfigured would be worse than one
    that tells you which feature is off.
    """
    # Load .env BEFORE testing for the key. from_env() loads it too, but by
    # then this check has already decided there is no key and skipped the
    # client entirely -- the first version of this file did exactly that, and
    # a key sitting in .env would have been silently ignored on every boot.
    _load_dotenv()

    client = None
    if os.environ.get("LLM_API_KEY"):
        try:
            # 4000, not the 1200 default. That default was sized for parsing
            # ONE sentence into a constraint; drafting a whole institution is a
            # couple of thousand tokens of JSON, and a reasoning model spends
            # more before it starts. Running out mid-reply produced text with no
            # JSON in it at all, reported as "the model's answer could not be
            # read" -- which blames the model for a budget this code set.
            #
            # A ceiling costs nothing when the reply is short, so raising it is
            # free for the constraint path.
            client = HttpChatClient.from_env(max_tokens=4000)
        except Exception as exc:                     # noqa: BLE001 - reported, not hidden
            # Never fatal: a bad model configuration disables one feature, it
            # does not take the timetabling server down with it.
            print(f"[server] the model client is disabled: {exc}", flush=True)

    state = AppState(secret=load_secret(), client=client)

    app = create_app(state)

    # CORS, for the one deployment shape that needs it: the page served from
    # GitHub Pages (which never sleeps, so it appears instantly) calling the API
    # on Render (which does). Same-origin serving below needs none of this, but
    # a browser will block every cross-origin call without it and the only
    # symptom is a page that looks broken with nothing in the server's log.
    #
    # Not a wildcard. Allowing any origin on an API that mints tokens means any
    # page anywhere can drive somebody's signed-in session.
    allowed = [
        "https://neeleshgangopadhyay.github.io",
        "http://localhost:8001",
        "http://127.0.0.1:8001",
    ]
    extra = os.environ.get("ALLOWED_ORIGINS", "").strip()
    if extra:
        allowed += [o.strip() for o in extra.split(",") if o.strip()]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed,
        allow_credentials=False,          # the token travels in a header, not a cookie
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
    )

    # Registered ONLY when there is no built page to serve at / instead. An
    # explicit route always beats a mount, so leaving this in unconditionally
    # meant the static mount below could never serve index.html and the page was
    # unreachable at its own address -- which is exactly what happened first.
    dist = Path("web/dist")
    has_page = (dist / "index.html").exists()

    @app.get("/", include_in_schema=False)
    def root() -> dict:
        """
        Something useful at the root instead of a 404.

        A bare API answering "Not Found" at its own address reads as broken to
        anyone who pastes the link, which on a portfolio deployment is the worst
        possible first impression. This costs four lines and says what the
        service is, whether it is awake, and where to go next.
        """
        return {
            "service": "timetable-ai",
            "what": ("Timetabling for schools, colleges and kindergartens. "
                     "Graph colouring, backtracking with forward checking and "
                     "simulated annealing, with minimal-conflict explanation "
                     "when a week cannot be built."),
            "docs": "/docs",
            "health": "/health",
            "source": "https://github.com/neeleshgangopadhyay/timetable-ai",
            "registered_institutions": len(state.registry),
        }

    if has_page:
        app.router.routes = [
            route for route in app.router.routes
            if not (getattr(route, "path", None) == "/"
                    and "GET" in (getattr(route, "methods", None) or set()))
        ]

    @app.get("/health", include_in_schema=False)
    def health() -> dict:
        """
        For the host's probe, and for waking a sleeping free instance.

        Reports how many institutions are registered, which is the single most
        useful number when a visitor says their join code stopped working: zero
        means the process restarted and took them with it.
        """
        return {
            "ok": True,
            "institutions": len(state.registry),
            "model": client is not None,
        }

    # Serve the built page from the API itself when it exists, so development is
    # SAME-ORIGIN and needs no CORS at all: one `uvicorn` command gives both the
    # page and the API on one port. Mounted last so it cannot shadow a route.
    #
    # html=True makes / serve index.html, which replaces the JSON root above for
    # anyone with a browser while leaving it for anyone with curl.
    if has_page:
        app.mount("/", StaticFiles(directory=str(dist), html=True), name="app")
        print(f"[server] serving the page from {dist}", flush=True)
    else:
        print("[server] no web/dist -- run `python -m web.build` to serve the page",
              flush=True)

    return app


app = build_app()