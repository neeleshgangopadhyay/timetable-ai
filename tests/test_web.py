"""
The static build (Phase 9a).

WHY THIS FILE EXISTS. `tests/test_bench.py` has been missing since Phase 5, so
the harnesses that produce every published figure are themselves unchecked. That
is a standing complaint in this project's own build log, and shipping a second
piece of untested generator code would be repeating it on purpose.

The page is also the deliverable an interviewer sees first. A generator that
quietly emits an empty grid, or a figure the pipeline never produced, fails in
the one place where nobody is watching -- there is no runtime, no user, and no
error.

WHAT THESE TESTS DO NOT DO: check that the page looks good. They check that
every claim on it came from the build, that nothing is fetched from the network,
and that the page would rather not exist than exist wrong.
"""

import re

import pytest

from web.data import build
from web.render import render


@pytest.fixture(scope="module")
def page():
    """
    Built once for the whole module: a real solve plus a real conflict
    extraction costs a few seconds, and every test here reads the same output.
    """
    # A short budget: these tests check what the page CONTAINS, not how good the
    # timetable is. The page itself is built with the production budget.
    data = build(anneal_budget=0.5)
    return data, render(data)


# --- the page is self-contained -------------------------------------------


def test_nothing_is_fetched_from_the_network(page):
    """
    **THE PROPERTY THE RESUME LINK DEPENDS ON.** No script, stylesheet, font or
    image from anywhere. A page that fetches on load is a page that shows a
    spinner, or a broken box, to the one reader who matters -- and the API it
    might have called sleeps after fifteen minutes on the free tier.

    Plain <a href> links out are fine: those are navigation, not loading.
    """
    _, html = page

    for attribute in ("src", "data-src", "poster"):
        assert not re.search(rf'{attribute}=[\'"]https?://', html), (
            f"the page loads something over the network via {attribute}"
        )

    for stylesheet in re.findall(r"<link[^>]+>", html):
        if "stylesheet" in stylesheet or "preload" in stylesheet:
            assert "http" not in stylesheet, f"remote stylesheet: {stylesheet}"

    # Links are allowed, and should only go to the repository.
    for href in re.findall(r'href=[\'"](https?://[^\'"]+)', html):
        assert "github.com/neeleshgangopadhyay" in href, f"unexpected link: {href}"


def test_the_page_is_one_document_with_inline_styles_and_one_script(page):
    _, html = page
    assert html.lstrip().startswith("<!DOCTYPE html>")
    assert html.count("<style") == 1
    assert html.count("<script") == 1
    assert "</html>" in html


def test_it_carries_a_title_and_search_metadata(page):
    _, html = page
    assert "<title>" in html
    assert 'name="claude:search"' in html
    assert 'name="description"' in html


# --- every figure came from the build -------------------------------------


def test_the_timetable_on_the_page_is_the_one_that_was_solved(page):
    """
    Not an illustration. Each cohort gets a table, and each placed session
    appears in it, so an empty or partial grid fails here rather than shipping.
    """
    data, html = page
    assert data.timetable["groups"], "no cohorts were rendered"

    for group in data.timetable["groups"].values():
        assert group["cells"], f"{group['name']} has an empty timetable"
        assert group["name"] in html
        for cell in group["cells"].values():
            assert cell["subject"] in html


def test_a_fixed_block_is_marked_as_immovable(page):
    """
    Assembly is shaded rather than looking like an ordinary lesson, because a
    reader cannot otherwise tell what the solver chose from what it was given.
    """
    data, html = page
    fixed = [
        cell
        for group in data.timetable["groups"].values()
        for cell in group["cells"].values()
        if cell["fixed"]
    ]
    assert fixed, "the demo school has no fixed block to show"
    assert "slot fixed" in html
    assert "cannot move" in html


def test_the_short_saturday_renders_as_absent_periods_not_free_ones(page):
    """
    A four-period Saturday has three periods that DO NOT EXIST, which is a
    different thing from existing and being unused. They are rendered as empty
    cells rather than bookable ones.
    """
    data, html = page
    lengths = set(data.timetable["periods_per_day"].values())
    assert len(lengths) > 1, "the demo week has no short day, so this proves nothing"
    assert 'class="empty"' in html


def test_the_stage_table_reports_every_stage(page):
    data, html = page
    assert [s["name"] for s in data.stages] == [
        "construction", "search", "improvement",
    ]
    for stage in data.stages:
        assert stage["name"] in html
        if not stage["ran"]:
            assert stage["skipped_because"], "a skipped stage with no reason"


def test_the_conflict_numbers_on_the_page_are_the_measured_ones(page):
    data, html = page
    conflict = data.conflict

    assert conflict["status"] == "conflict"
    assert conflict["verified_infeasible"] and conflict["verified_minimal"]
    assert conflict["agree"], "the two algorithms disagreed about the core"

    assert str(conflict["deletion_checks"]) in html
    assert str(conflict["quick_checks"]) in html
    assert str(conflict["core_size"]) in html
    for line in conflict["core"]:
        assert line in html


def test_both_oracle_call_counts_and_wall_clock_are_shown(page):
    """
    Step 6.3's wrinkle: QuickXplain can make fewer oracle calls and still take
    longer, because deletion filtering tests near-complete sets that hit the
    empty-domain fast path instantly. Showing calls alone would be the more
    flattering number and the less honest one.
    """
    data, html = page
    assert str(data.conflict["deletion_seconds"]) in html
    assert str(data.conflict["quick_seconds"]) in html


def test_the_soft_cost_before_and_after_are_both_shown(page):
    data, html = page
    assert str(data.cost["before"]) in html
    assert str(data.cost["after"]) in html
    assert data.cost["after"] <= data.cost["before"]


# --- provenance ------------------------------------------------------------


def test_the_competition_figures_are_labelled_as_quoted(page):
    """
    The ITC instance files are not committed -- Phase 5 refused to vendor
    someone else's dataset -- so those numbers cannot be regenerated by this
    build. Telling a reader which kind of number they are looking at is the
    whole difference between a citation and a claim.
    """
    data, html = page
    assert "quoted, not regenerated here" in html
    assert data.itc["measured_at_commit"] in html
    assert "bench.run" in html and "bench.compare" in html


def test_the_limitations_section_is_present_and_specific(page):
    """
    The section that makes the results table believable. If it ever goes missing
    the page becomes a sales document.
    """
    _, html = page
    assert "What it does not do" in html
    assert "comp05" in html
    for admission in ("parsed, validated and then ignored", "thirty-seat room"):
        assert admission in html


def test_the_build_stamps_its_commit(page):
    data, html = page
    assert data.commit in html
    assert data.generated_at in html


# --- the build refuses to produce a broken page ----------------------------


def test_a_demo_that_fails_to_solve_stops_the_build(monkeypatch):
    """
    **THE GUARD THAT MATTERS MOST.** The generator must not write a page around
    a broken timetable -- and this is not hypothetical: building this very demo
    is what exposed two hard-feasibility bugs in annealing, because the first
    run came back with violations instead of a page.

    SystemExit rather than a warning: a CI step that prints a warning and exits
    zero deploys the broken page.
    """
    import web.data as module

    broken = dict(module.SCHOOL)
    broken["activities"] = [
        dict(a, sessions=40) for a in module.SCHOOL["activities"]
    ]
    monkeypatch.setattr(module, "SCHOOL", broken)

    with pytest.raises(SystemExit):
        module.solve_the_school()