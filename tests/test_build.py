"""
The static build (Phase 11b).

WHY THIS FILE EXISTS. `web/build.py` is forty lines of glue, and both of Session
10's bugs lived in glue exactly like it. The one that matters here is the API
base: the page Render serves is same-origin and calls itself, but the copy on a
static host has to be TOLD where the API is. Get that wrong and the build is
green, the deploy is green, and every request goes to github.io — a dead page
with nothing in any log.

The host also carries a suffix (`timetable-ai-hk2l`) because Render had already
taken the plain name, which is precisely why the base is an argument rather than
a constant. A test that only checked "some host is present" would have passed
before that argument existed.
"""

import pathlib
import subprocess
import sys
from pathlib import Path

import pytest

from web.build import DIST, PLACEHOLDER, main

API = "https://timetable-ai-hk2l.onrender.com"


@pytest.fixture
def built(tmp_path, monkeypatch):
    """
    Build into a temporary directory, with the benchmark page STUBBED.

    Building that page runs a real solve. Eight of the tests here are about the
    API substitution in index.html and do not read it at all, and paying for it
    eight times took this file from 2 seconds to 110. That is the third time this
    project has let a test suite pay a production cost -- PBKDF2 at 600,000
    iterations, then the annealing budget, now a solve per test -- so the stub is
    the fix and `test_the_build_also_writes_the_benchmark_page` is the one test
    that pays it.
    """
    target = tmp_path / "dist"
    monkeypatch.setattr("web.build.DIST", target)

    def _stub(out: str):
        path = pathlib.Path(out)
        path.write_text("<!DOCTYPE html><title>Timetable AI</title>", encoding="utf-8")
        return path

    monkeypatch.setattr("web.render.main", _stub)
    return target



def test_a_build_with_no_api_leaves_the_placeholder_for_same_origin(built):
    """
    The page Render serves calls its own origin, so it needs no host written in.
    The placeholder surviving is correct there -- the page checks for it and
    falls through to location.origin.
    """
    main()
    page = (built / "index.html").read_text(encoding="utf-8")
    assert PLACEHOLDER in page
    assert "onrender.com" not in page


def test_a_build_with_an_api_substitutes_the_real_host(built):
    main(api=API)
    page = (built / "index.html").read_text(encoding="utf-8")
    assert PLACEHOLDER not in page, (
        "the placeholder survived --api, so the deployed page would call its own "
        "origin for the API and silently fail"
    )
    assert API in page


def test_a_trailing_slash_is_stripped_so_urls_do_not_double_up(built):
    """`https://host//health` is not the same path, and some hosts 404 on it."""
    main(api=API + "/")
    page = (built / "index.html").read_text(encoding="utf-8")
    assert API + "/" not in page.replace(API + "/health", "")
    assert API in page


def test_the_page_still_falls_back_when_the_placeholder_is_left_in(built):
    """
    The guard inside the page, asserted here rather than only in the browser:
    an unsubstituted value must not be fetched as if it were a host.
    """
    main()
    page = (built / "index.html").read_text(encoding="utf-8")
    assert 'startsWith("__")' in page, (
        "without this check an unbuilt page would fetch a literal underscore"
    )


def test_index_and_results_are_different_documents(built):
    """
    render.main() DEFAULTS to writing index.html. Passing the destination
    explicitly is not tidiness: the default would overwrite the application with
    the benchmark write-up, and the only symptom is a deployed site that looks
    like last week's.
    """
    main()
    index = (built / "index.html").read_text(encoding="utf-8")
    results = (built / "results.html").read_text(encoding="utf-8")
    assert index != results
    assert 'id="gate"' in index, "index.html is not the application"
    assert 'id="gate"' not in results, "results.html got the application"


def test_a_stale_engine_bundle_is_removed(built):
    """
    Left from the superseded Pyodide build. A 240 KB file the page no longer
    fetches would still be deployed and still be served.
    """
    built.mkdir(parents=True, exist_ok=True)
    (built / "engine.json").write_text("{}", encoding="utf-8")
    main()
    assert not (built / "engine.json").exists()


def test_the_real_build_runs_end_to_end_from_the_command_line():
    """
    THE ONE TEST THAT PAYS FOR A REAL SOLVE, so it earns it by checking
    everything the real path produces: the flag the deploy workflow passes, the
    substitution, and the benchmark page with its figures intact.

    Two separate tests each paying 12 seconds for the same build was half the
    suite's runtime for one assertion's worth of extra coverage.

    A function that works while the CLI does not is a build that fails only in
    CI, so this goes through the command line rather than calling main().
    """
    try:
        result = subprocess.run(
            [sys.executable, "-m", "web.build", "--api", API],
            capture_output=True, text=True, cwd=Path.cwd(),
        )
        assert result.returncode == 0, result.stderr
        assert API in result.stdout, "the build does not report which API it wrote in"

        index = (DIST / "index.html").read_text(encoding="utf-8")
        assert PLACEHOLDER not in index
        assert API in index
        assert 'id="gate"' in index, "index.html is not the application"

        results = (DIST / "results.html").read_text(encoding="utf-8")
        assert "Timetable AI" in results
        assert "comp" in results, "the benchmark page lost its ITC figures"
        assert 'id="gate"' not in results, "results.html got the application"
    finally:
        # Put web/dist back to a same-origin build. This test has to run in the
        # real working directory to exercise the CLI, so it is the one test that
        # writes outside tmp_path -- and a developer serving the page in another
        # window would otherwise find it calling Render instead of localhost.
        subprocess.run([sys.executable, "-m", "web.build"],
                       capture_output=True, text=True, cwd=Path.cwd())


def test_no_credential_can_reach_the_built_page(built):
    """
    Anchored prefixes only: a bare "sk-" matches "risk-free" and would fail the
    build on its own prose.
    """
    main(api=API)
    page = (built / "index.html").read_text(encoding="utf-8")
    for leak in ("gsk_", "sk-ant-", "sk-proj-", "LLM_API_KEY="):
        assert leak not in page
    key_field = page.split('id="llm-key"')[1][:200] if 'id="llm-key"' in page else ""
    assert "value=" not in key_field, "the API key field ships with a value in it"