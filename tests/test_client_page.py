"""
The application page (Phase 11d).

WHY THIS FILE EXISTS. `web/client.html` is the deliverable a visitor opens, and
until now it had no automated tests at all. Both of Session 10's own bugs lived
in exactly this kind of untested glue: a token budget sized for the wrong job,
and a deployed host name hardcoded into the page.

TWO KINDS OF TEST HERE, for one practical reason. The machine this project is
developed on has `pip` blocked by Device Guard, so no JavaScript test runner can
ever be installed on it. So:

  * **Static checks** read the page as text and run anywhere. Every event
    handler must have a function; every `el("id")` must name an element that
    exists; every API path the page calls must be a route the API actually
    serves. Those three catch the typo class of bug, which is most of them.

  * **Behavioural checks** run the page's REAL functions under node against REAL
    API output, and skip when node is absent. They run in CI, where the runner
    ships node. Extracting the functions and executing them is not elegant, but
    it tests the code that ships rather than a Python reimplementation of it --
    and a reimplementation would have agreed with my mistakes.

THE GRID IS CHECKED BY ACCOUNTING, not by eye: every slot in the week must be
exactly one of booked, free, or closed. A grid that drops a lesson, or draws a
short Saturday as free time somebody could schedule into, fails that sum.
"""

import json
import re
import os
import shutil
import subprocess
import textwrap
import time
from pathlib import Path

import pytest

PAGE = Path("web/client.html")
NODE = shutil.which("node")

# A SKIP THAT CANNOT HAPPEN WHERE IT MATTERS. These tests execute the page's own
# JavaScript, so they need node, which the author's machine does not have -- and
# a skip there is correct, because the alternative is a suite nobody can run.
#
# On CI it is the opposite. This project has already been bitten once by a green
# badge over tests that never ran: tests/test_auth.py opened with
# pytest.importorskip, fastapi was missing, and the ENTIRE authorisation suite
# skipped as a single unit while the run exited 0. The eight tests below are the
# only thing checking the grid arithmetic that an admin actually looks at, so on
# CI their absence is made loud instead of quiet. GitHub's ubuntu-latest ships
# node, and ci.yml installs it explicitly, so this failing means the runner
# changed under us -- which is exactly the thing worth being told about.
ON_CI = bool(os.environ.get("CI"))
if NODE is None and ON_CI:
    raise RuntimeError(
        "node is not on PATH, so the page's JavaScript tests would silently "
        "skip. On CI that is a failure, not a skip: see ci.yml's node step."
    )

needs_node = pytest.mark.skipif(
    NODE is None,
    reason="node is not installed; the page's JavaScript cannot be executed",
)


@pytest.fixture(scope="module")
def html() -> str:
    return PAGE.read_text(encoding="utf-8")


# --------------------------------------------------------------------------
# static: the typo class of bug
# --------------------------------------------------------------------------


def test_every_event_handler_names_a_function_that_exists(html):
    """
    A dangling `onclick` is a button that silently does nothing. This has
    happened once already, when `addTeacher` was renamed to `addStaff`.
    """
    import re

    defined = set(re.findall(r"(?:async )?function (\w+)\(", html))
    called = set(re.findall(r'on(?:click|input)="(\w+)\(', html))
    assert not (called - defined - {"location"}), (
        f"handlers with no function: {sorted(called - defined - {'location'})}"
    )


def test_every_element_lookup_names_an_element_that_exists(html):
    """
    `el("typo")` returns null and the next line throws, taking every later
    handler with it. Cheap to check, and it catches a rename that missed a spot.
    """
    import re

    ids = set(re.findall(r'id="([a-z0-9-]+)"', html))
    looked_up = set(re.findall(r'el\("([a-z0-9-]+)"\)', html))
    assert not (looked_up - ids), f"el() on missing ids: {sorted(looked_up - ids)}"


def test_every_api_path_the_page_calls_is_a_route_the_api_serves():
    """
    THE CROSS-CHECK WORTH HAVING. A mistyped path is a 404 at runtime and
    nothing at build time. Comparing the page's calls against the app's own route
    table catches a renamed route the day it is renamed, rather than the day
    somebody clicks the button.

    Built from `api.server.build_app`, not `create_app`: `/health` is registered
    there, and the page calls it on every load to wake a sleeping instance. A
    test against the wrong factory reports the page's most-used route as unknown.
    """
    pytest.importorskip("fastapi", reason="the route table needs FastAPI")
    pytest.importorskip("jwt")
    import re

    from api.server import build_app

    served = {r.path for r in build_app().routes if hasattr(r, "methods")}

    page = PAGE.read_text(encoding="utf-8")
    # Both call shapes: api("/window") and api(`/solve/${jobId}`). A template
    # expression becomes {} so it can be compared against FastAPI's own
    # {job_id} style without caring what the variable is called.
    literal = set(re.findall(r'api\(\s*"(/[^"]*)"', page))
    templated = {
        re.sub(r"\$\{[^}]*\}", "{}", m)
        for m in re.findall(r"api\(\s*`(/[^`]*)`", page)
    }

    # A templated call must match AT LEAST ONE served route. Two shapes exist and
    # they are not the same:
    #   /solve/${jobId}   -> the API serves a templated /solve/{job_id}
    #   /register/${role} -> the API serves LITERAL /register/teacher and
    #                        /register/student, because the roles differ in what
    #                        they are allowed to send
    # Comparing templates to templates matched the first and missed the second,
    # which is why this is a pattern match rather than a string comparison.
    def matches_something(path: str) -> bool:
        pattern = re.compile("^" + re.escape(path).replace(r"\{\}", "[^/]+") + "$")
        return any(pattern.match(re.sub(r"\{[^}]*\}", "placeholder", r))
                   for r in served)

    unknown = {p for p in literal if p not in served}
    unknown |= {p for p in templated if not matches_something(p)}
    assert not unknown, (
        f"the page calls routes the API does not serve: {sorted(unknown)}. "
        f"served: {sorted(served)}"
    )


def test_the_page_is_one_document_with_one_style_block_and_one_script(html):
    assert html.lstrip().startswith("<!DOCTYPE html>")
    assert html.count("<style") == 1
    assert html.count("<script") == 1
    assert "</html>" in html


def test_no_credential_is_present_in_the_page(html):
    for leak in ("gsk_", "sk-ant-", "sk-proj-", "LLM_API_KEY="):
        assert leak not in html


def test_the_api_base_is_a_build_time_placeholder_not_a_hardcoded_host(html):
    """
    Render appended a suffix because the plain name was taken. A host written
    into the page would have sent the deployed copy to one that does not exist.
    """
    assert "__API_BASE__" in html
    assert 'startsWith("__")' in html, "an unbuilt page would fetch the placeholder"
    assert "https://timetable-ai.onrender.com" not in html, (
        "a host is hardcoded again; it belongs in web/build.py --api"
    )


def test_a_sleeping_server_is_retried_rather_than_reported_as_broken(html):
    """A minute of cold start shown as a failure is how a live deploy reads dead."""
    assert "function wake(" in html
    assert "Waking the server" in html


# --------------------------------------------------------------------------
# behavioural: the real functions, against real API output
# --------------------------------------------------------------------------

_HARNESS = """
const fs = require("fs");
const page = fs.readFileSync(%(page)s, "utf8");
const pick = name => {
  const i = page.indexOf("function " + name + "(");
  if (i < 0) throw new Error("no such function: " + name);
  let depth = 0, started = false;
  for (let j = i; j < page.length; j++) {
    if (page[j] === "{") { depth++; started = true; }
    else if (page[j] === "}") { depth--; if (started && depth === 0) return page.slice(i, j + 1); }
  }
  throw new Error("unterminated function: " + name);
};
const esc = s => String(s == null ? "" : s).replace(/[&<>"']/g,
  c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
let institution = null;
let roles = ["admin"];
const vocab = () => ({ group: "Class", groups: "Classes", subject: "Subject",
                       subjects: "Subjects", teacher: "Teacher" });
eval(pick("hhmm"));
eval(pick("plainList"));
eval(pick("weekGrid"));
const DATA = JSON.parse(fs.readFileSync(%(data)s, "utf8"));
%(body)s
"""


def run_js(body: str, data: dict, tmp_path: Path) -> dict:
    """Execute a snippet against the page's own functions and return its JSON."""
    data_file = tmp_path / "data.json"
    data_file.write_text(json.dumps(data), encoding="utf-8")
    script = tmp_path / "driver.js"
    script.write_text(
        _HARNESS % {
            "page": json.dumps(str(PAGE.resolve())),
            "data": json.dumps(str(data_file)),
            "body": textwrap.dedent(body),
        },
        encoding="utf-8",
    )
    result = subprocess.run(
        [NODE, str(script)], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def solved(days, activities, rooms=None):
    """
    A real institution, really solved, through the real API -- but with the
    annealing budget cut to half a second.

    THE PRODUCTION BUDGET IS 20 SECONDS, and these tests check what the grid
    CONTAINS, not how good the timetable is. Paying it twice took this file from
    2 seconds to 40. That is the fourth time this project has let a test suite
    pay a production cost (PBKDF2 at 600,000 iterations, the annealing budget in
    test_web.py, a solve per test in test_build.py, now this), and it is written
    down as a recurring slip, so the budget is cut here rather than endured.

    `JobStore.submit` already forwards **budgets to run_pipeline; the route
    simply passes none. Wrapping it is enough, and production defaults are
    untouched.
    """
    pytest.importorskip("fastapi")
    pytest.importorskip("jwt")
    from fastapi.testclient import TestClient

    from api.jobs import JobStore
    from api.main import AppState, create_app

    original = JobStore.submit

    def quick(self, instance, **budgets):
        return original(self, instance,
                        **{"search_budget": 2.0, "anneal_budget": 0.5, **budgets})

    JobStore.submit = quick
    try:
        return _solve_through_the_api(
            TestClient, AppState, create_app, days, activities, rooms
        )
    finally:
        JobStore.submit = original


def _solve_through_the_api(TestClient, AppState, create_app, days, activities, rooms):

    institution = {
        "institution": {"name": "Grid School", "type": "school"},
        "grid": {"day_start": "08:30", "period_minutes": 40, "days": days,
                 "breaks": [{"after_period": 2, "minutes": 20, "name": "Break"}]},
        "people": [{"id": "t1", "name": "Rajesh Sharma", "roles": ["teacher"]},
                   {"id": "t2", "name": "Meera Iyer", "roles": ["teacher"]}],
        "rooms": rooms or [
            {"id": "r1", "name": "Room 9A", "kind": "classroom", "capacity": 45},
            {"id": "lab", "name": "Science Lab", "kind": "lab", "capacity": 30}],
        "groups": [{"id": "g9", "name": "9A", "size": 40}],
        "activities": activities,
    }
    client = TestClient(create_app(AppState(secret="x" * 32, password_iterations=1_000)))
    admin = client.post("/register/admin", json={
        "name": "Anita Nair", "password": "grid-school-2026",
        "title": "principal", "institution": institution}).json()
    headers = {"Authorization": f"Bearer {admin['access_token']}"}
    client.post("/window", json={"open": False}, headers=headers)
    started = client.post("/solve", headers=headers).json()
    for _ in range(90):
        poll = client.get(f"/solve/{started['job_id']}", headers=headers).json()
        if poll.get("status") in ("done", "failed", "error"):
            break
        time.sleep(0.2)
    assert poll["status"] == "done", poll
    return {
        "institution": client.get("/institution", headers=headers).json(),
        "rows": client.get("/timetable", headers=headers).json()["rows"],
    }


@pytest.fixture(scope="module")
def plain_week():
    return solved(
        [{"name": d, "periods": 6} for d in ("Mon", "Tue", "Wed", "Thu", "Fri")],
        [{"id": "m", "subject": "Mathematics", "teacher": "t1", "group": "g9",
          "sessions": 5, "duration_periods": 1, "min_days": 3}],
    )


@pytest.fixture(scope="module")
def ragged_week():
    """A short Saturday and two double practicals: what a grid gets wrong."""
    return solved(
        [{"name": d, "periods": 6} for d in ("Mon", "Tue", "Wed", "Thu", "Fri")]
        + [{"name": "Sat", "periods": 3}],
        [{"id": "m", "subject": "Mathematics", "teacher": "t1", "group": "g9",
          "sessions": 5, "duration_periods": 1, "min_days": 3},
         {"id": "p", "subject": "Science practical", "teacher": "t2", "group": "g9",
          "sessions": 2, "duration_periods": 2, "room_kind": "lab"}],
    )


ACCOUNTING = """
institution = DATA.institution;
const html = weekGrid(DATA.rows);
const body = html.slice(0, html.indexOf('class="legend"'));
const count = re => (body.match(re) || []).length;
const spans = [...body.matchAll(/rowspan="(\\d+)"/g)].map(m => +m[1]);
const booked = count(/class="sub"/g) + spans.reduce((n, s) => n + (s - 1), 0);
console.log(JSON.stringify({
  lessons: count(/class="sub"/g),
  booked,
  free: count(/class="free"/g),
  closed: count(/class="closed"/g),
  spans,
  slots: institution.days.reduce((n, d) => n + d.periods, 0),
  breaks: count(/class="brk"/g),
  headers: [...body.matchAll(/<th>(\\w+)<\\/th>/g)].map(m => m[1]),
}));
"""


@needs_node
def test_every_slot_is_booked_free_or_closed_and_nothing_is_lost(plain_week, tmp_path):
    """
    THE LOAD-BEARING TEST. A grid that drops a lesson still looks like a
    timetable. This one adds up.
    """
    got = run_js(ACCOUNTING, plain_week, tmp_path)
    assert got["lessons"] == len(plain_week["rows"])
    assert got["booked"] + got["free"] == got["slots"]
    assert got["closed"] == 0, "no day is short in this week"


@needs_node
def test_a_short_day_is_drawn_as_closed_rather_than_free(ragged_week, tmp_path):
    """
    Free means schedulable. Saturday's missing periods are not, and drawing them
    the same would invite somebody to put a lesson where the school is shut.
    """
    got = run_js(ACCOUNTING, ragged_week, tmp_path)
    days = ragged_week["institution"]["days"]
    longest = max(d["periods"] for d in days)
    expected_closed = sum(longest - d["periods"] for d in days)

    assert got["closed"] == expected_closed
    assert got["booked"] + got["free"] == got["slots"]


@needs_node
def test_a_double_period_is_one_cell_spanning_two_rows(ragged_week, tmp_path):
    """Not two cells: a two-period practical is one lesson, in one room, once."""
    got = run_js(ACCOUNTING, ragged_week, tmp_path)
    assert got["spans"], "no rowspan, so a double period was drawn twice or halved"
    assert all(s == 2 for s in got["spans"]), got["spans"]
    assert got["lessons"] == len(ragged_week["rows"])


@needs_node
def test_the_days_appear_as_columns_in_the_institutions_own_order(ragged_week, tmp_path):
    got = run_js(ACCOUNTING, ragged_week, tmp_path)
    # The first header is the corner cell above the time column.
    assert got["headers"][0] == "Time"
    assert got["headers"][1:7] == ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]


@needs_node
def test_the_break_is_drawn_as_its_own_band(plain_week, tmp_path):
    got = run_js(ACCOUNTING, plain_week, tmp_path)
    assert got["breaks"] == 1, "one break was configured; the grid drew " \
                               f"{got['breaks']}"


@needs_node
def test_a_subject_name_containing_markup_is_escaped(plain_week, tmp_path):
    """
    An institution is described by a user, and a subject called
    `<script>` must render as text. The schema does not forbid it, so the page
    must not trust it.
    """
    data = json.loads(json.dumps(plain_week))
    data["rows"][0]["subject"] = '<script>alert(1)</script>'
    data["rows"][0]["room"] = '<img src=x onerror=alert(2)>'
    got = run_js(
        """
        institution = DATA.institution;
        const html = weekGrid(DATA.rows);
        console.log(JSON.stringify({
          raw_script: html.includes("<script>alert"),
          raw_img: html.includes("<img src=x"),
          escaped: html.includes("&lt;script&gt;"),
        }));
        """,
        data, tmp_path,
    )
    assert got["raw_script"] is False
    assert got["raw_img"] is False
    assert got["escaped"] is True


@needs_node
def test_without_the_weeks_shape_it_falls_back_to_a_readable_list(plain_week, tmp_path):
    """
    `/institution` can fail while `/timetable` succeeds. Showing nothing would be
    worse than showing a list, and the fallback says which it is.
    """
    got = run_js(
        """
        institution = null;
        const html = weekGrid(DATA.rows);
        console.log(JSON.stringify({
          warns: html.includes("can only be listed"),
          has_rows: (html.match(/<tr>/g) || []).length,
          no_grid: !html.includes("weekwrap"),
        }));
        """,
        plain_week, tmp_path,
    )
    assert got["warns"] is True
    assert got["no_grid"] is True
    assert got["has_rows"] >= len(plain_week["rows"])


@needs_node
def test_clock_times_are_parsed_as_minutes(tmp_path):
    """The arithmetic a double period's span is computed from."""
    got = run_js(
        """
        console.log(JSON.stringify({
          morning: hhmm("08:30"), noon: hhmm("12:00"),
          midnight: hhmm("00:00"), junk: hhmm("")
        }));
        """,
        {}, tmp_path,
    )
    assert got == {"morning": 510, "noon": 720, "midnight": 0, "junk": 0}

# ==========================================================================
# 6. THE ADMIN FORM
# ==========================================================================
#
# The form exists because the English path needs a language model and the model
# is optional, so without it a visitor with no API key can register and then do
# nothing. That makes the form the last thing standing between a stranger with
# the live link and a working timetable.
#
# THE TEST THAT MATTERS IS THE LAST ONE. Everything here builds a payload in the
# browser's own code and then feeds it to the REAL API. A form that assembles
# tidy-looking JSON the server rejects is the exact failure this cannot have,
# and no amount of checking the shape in JavaScript would catch it -- only the
# server's own answer does.

_FORM_HARNESS = """
const fs = require("fs");
const page = fs.readFileSync(%(page)s, "utf8");
const pick = name => {
  const i = page.indexOf("function " + name + "(");
  if (i < 0) throw new Error("no such function: " + name);
  let depth = 0, started = false;
  for (let j = i; j < page.length; j++) {
    if (page[j] === "{") { depth++; started = true; }
    else if (page[j] === "}") { depth--; if (started && depth === 0) return page.slice(i, j + 1); }
  }
  throw new Error("unterminated function: " + name);
};
const esc = s => String(s == null ? "" : s).replace(/[&<>"']/g,
  c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));

// The page reads its own inputs, so they need to exist. Values are set by the
// test through FIELDS, which is what a person typing would produce.
const store = {};
const localStorage = {
  getItem: k => (k in store ? store[k] : null),
  setItem: (k, v) => { store[k] = String(v); },
  removeItem: k => { delete store[k]; },
};
const KEEP = "timetable-ai:form";
const FIELDS = %(fields)s;
const el = id => ({
  get value() { return FIELDS[id] === undefined ? "" : String(FIELDS[id]); },
  set value(v) { FIELDS[id] = v; },
  set innerHTML(v) { FIELDS["html:" + id] = v; },
  get innerHTML() { return FIELDS["html:" + id] || ""; },
  set textContent(v) { FIELDS["text:" + id] = v; },
  dataset: {},
});
let kind = %(kind)s;
const KIND_SHAPES = {
  kindergarten: { group: "Group", groups: "Groups", periods: 5, periodMinutes: 30, start: "09:00" },
  school: { group: "Class", groups: "Classes", periods: 7, periodMinutes: 40, start: "08:30" },
  college: { group: "Section", groups: "Sections", periods: 6, periodMinutes: 60, start: "09:00" },
};
const vocab = () => KIND_SHAPES[kind];

eval(pick("blankForm"));
eval(pick("keepForm"));
eval(pick("keptForm"));
eval(pick("slug"));
eval(pick("capacityOf"));
eval(pick("formPayload"));
let form = blankForm();
%(body)s
"""


def _form(body: str, tmp_path: Path, *, fields: dict | None = None, kind: str = "school"):
    """Run JavaScript against the page's own form functions and return its JSON."""
    base = {"f-inst": "Rosewood Secondary School", "f-start": "08:30", "f-mins": 40}
    base.update(fields or {})
    script = _FORM_HARNESS % {
        "page": json.dumps(str(PAGE)),
        "fields": json.dumps(base),
        "kind": json.dumps(kind),
        "body": body,
    }
    path = tmp_path / "form.js"
    path.write_text(script, encoding="utf-8")
    done = subprocess.run([NODE, str(path)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


FILL = """
form.teachers = [{name: "Rajesh Sharma"}, {name: "Meera Iyer"}];
form.rooms = [{name: "Room 9A", kind: "classroom", capacity: 45},
              {name: "Science Lab", kind: "lab", capacity: 30}];
form.groups = [{name: "Class 9A", size: 42}, {name: "Class 10A", size: 38}];
form.lessons = [
  {subject: "Mathematics", group: 0, teacher: 0, sessions: 6, duration_periods: 1, min_days: 4, room_kind: ""},
  {subject: "Mathematics", group: 1, teacher: 0, sessions: 6, duration_periods: 1, min_days: 4, room_kind: ""},
  {subject: "English", group: 0, teacher: 1, sessions: 4, duration_periods: 1, min_days: 3, room_kind: ""},
  {subject: "English", group: 1, teacher: 1, sessions: 4, duration_periods: 1, min_days: 3, room_kind: ""},
  {subject: "Practical", group: 0, teacher: 1, sessions: 2, duration_periods: 2, min_days: 2, room_kind: "lab"},
];
"""


@needs_node
def test_the_form_starts_from_the_defaults_of_the_kind_that_was_chosen(tmp_path):
    """
    A kindergarten's week is not a college's. KINDS already carries a sensible
    week for each, and it is the same data the English example uses -- so the
    form and the paragraph start from one place instead of quietly disagreeing.
    """
    school = _form("console.log(JSON.stringify(form.days));", tmp_path, kind="school")
    kinder = _form("console.log(JSON.stringify(form.days));", tmp_path, kind="kindergarten")

    assert [d["periods"] for d in school] == [7] * 5
    assert [d["periods"] for d in kinder] == [5] * 5


@needs_node
def test_every_generated_id_is_unique_even_when_two_people_share_a_name(tmp_path):
    """
    Two teachers called Rajesh Sharma is not a silly case -- it is the Session 9
    duplicate-person bug in a different costume. Slugging both to `t_rajesh_sharma`
    would make the second silently overwrite the first in the server's dict, and
    the form would report success having registered one of them.
    """
    payload = _form(
        'form.teachers = [{name: "Rajesh Sharma"}, {name: "Rajesh Sharma"}, {name: "R@jesh  Sharma!"}];'
        'form.rooms = [{name: "A", kind: "classroom", capacity: 9}];'
        'form.groups = [{name: "G", size: 9}];'
        'form.lessons = [{subject: "S", group: 0, teacher: 0, sessions: 1,'
        ' duration_periods: 1, min_days: 1, room_kind: ""}];'
        "console.log(JSON.stringify(formPayload()));", tmp_path
    )
    ids = [person["id"] for person in payload["people"]]

    assert len(ids) == len(set(ids)) == 3, ids
    assert all(id_.replace("_", "").isalnum() for id_ in ids), ids
    assert [p["name"] for p in payload["people"]][:2] == ["Rajesh Sharma", "Rajesh Sharma"]


@needs_node
def test_a_lesson_whose_teacher_was_deleted_is_dropped_not_sent_with_a_dead_id(tmp_path):
    """
    The dropdowns hold INDICES, so removing a teacher shifts everything after
    them. A row pointing past the end must be dropped here: sending it would
    make the server refuse the whole institution with "activity names teacher
    t_4, which is not in people" -- true, and baffling to somebody who deleted a
    row five minutes ago.
    """
    payload = _form(
        FILL + 'form.lessons.push({subject: "Orphan", group: 0, teacher: 9,'
        ' sessions: 1, duration_periods: 1, min_days: 1, room_kind: ""});'
        "console.log(JSON.stringify(formPayload()));", tmp_path
    )
    subjects = [a["subject"] for a in payload["activities"]]

    assert "Orphan" not in subjects
    assert len(subjects) == 5, "the valid lessons must survive the invalid one"


@needs_node
def test_blank_rows_are_left_out_rather_than_sent_as_empty_people(tmp_path):
    """The form opens with one empty row of each kind, by design."""
    payload = _form(
        FILL + 'form.teachers.push({name: "   "}); form.rooms.push({name: "", kind: "x", capacity: 1});'
        'form.groups.push({name: "", size: 1});'
        'form.lessons.push({subject: "  ", group: 0, teacher: 0, sessions: 1,'
        ' duration_periods: 1, min_days: 1, room_kind: ""});'
        "console.log(JSON.stringify(formPayload()));", tmp_path
    )

    assert len(payload["people"]) == 2
    assert len(payload["rooms"]) == 2
    assert len(payload["groups"]) == 2
    assert len(payload["activities"]) == 5


@needs_node
def test_the_browser_warns_about_the_kindergarten_that_cannot_fit(tmp_path):
    """
    The same arithmetic the server runs, in the browser, so the answer arrives
    while the number that caused it is still on screen. Neelesh's original
    kindergarten: 24 sessions, one room, a 20-period week.
    """
    report = _form(
        'form.days = [{name: "Mon", periods: 4}, {name: "Tue", periods: 4},'
        ' {name: "Wed", periods: 4}, {name: "Thu", periods: 4}, {name: "Fri", periods: 4}];'
        'form.rooms = [{name: "The Room", kind: "classroom", capacity: 20}];'
        'form.teachers = [{name: "A"}, {name: "B"}, {name: "C"}];'
        'form.groups = [{name: "Butterflies", size: 20}, {name: "Caterpillars", size: 20}];'
        'form.lessons = [{subject: "Story", group: 0, teacher: 0, sessions: 12,'
        ' duration_periods: 1, min_days: 5, room_kind: ""},'
        '{subject: "Music", group: 1, teacher: 1, sessions: 12, duration_periods: 1,'
        ' min_days: 5, room_kind: ""}];'
        "console.log(JSON.stringify(capacityOf()));", tmp_path
    )

    assert report["periods"] == 20 and report["demand"] == 24
    assert any("more lessons than the rooms can hold" in text
               for _cls, text in report["notes"]), report["notes"]


@needs_node
def test_a_sound_week_draws_no_warning_at_all(tmp_path):
    """
    As with the server's own capacity check: one that fires on a healthy school
    teaches an admin to ignore it.
    """
    report = _form(FILL + "console.log(JSON.stringify(capacityOf()));", tmp_path)
    assert report["notes"] == [], report["notes"]


@needs_node
def test_the_payload_the_form_builds_is_accepted_by_the_real_api(tmp_path):
    """
    THE ONE THAT COUNTS. Everything above checks the shape in JavaScript; this
    hands the result to the actual server and requires a join code back. It then
    generates, because an institution that registers and cannot be solved is
    still a dead end for the person who typed it in.

    THE BUDGET IS WRAPPED, NOT REQUESTED. `/solve` takes no budget in its body --
    those are parameters of `run_pipeline`, defaulting to 10 and 20 seconds. I
    first wrote this test passing them as JSON, which FastAPI silently ignored
    while the solve ran the full production budget: 20 seconds for one test, and
    the fifth time this suite has paid a production cost. Wrapping JobStore.submit
    is how the rest of this file does it.
    """
    pytest.importorskip("fastapi")
    pytest.importorskip("jwt")
    from fastapi.testclient import TestClient

    from api.jobs import JobStore
    from api.main import AppState, create_app

    institution = _form(FILL + "console.log(JSON.stringify(formPayload()));", tmp_path)

    original = JobStore.submit

    def quick(self, instance, **budgets):
        return original(self, instance,
                        **{"search_budget": 1.0, "anneal_budget": 0.3, **budgets})

    JobStore.submit = quick
    try:
        client = TestClient(create_app(AppState(secret="z" * 32, password_iterations=1_000)))
        created = client.post("/register/admin", json={
            "name": "Anita Nair", "password": "a-long-enough-password",
            "title": "principal", "teaches": False, "institution": institution,
        })
        assert created.status_code == 201, created.text
        assert created.json()["code"], "a join code is the whole point of registering"

        head = {"Authorization": f"Bearer {created.json()['access_token']}"}
        client.post("/window", json={"open": False}, headers=head)

        started = client.post("/solve", headers=head)
        assert started.status_code == 202, started.text

        for _ in range(150):
            poll = client.get(f"/solve/{started.json()['job_id']}", headers=head).json()
            if poll.get("status") in ("done", "failed", "error"):
                break
            time.sleep(0.2)
    finally:
        JobStore.submit = original

    assert poll["status"] == "done", poll
    assert poll["placed"] == 22, poll
    assert poll["hard_violations"] == 0, poll

@needs_node
def test_a_week_that_only_just_fits_is_warned_about_in_the_browser(tmp_path):
    """
    FOUND BY A HUMAN, ON THE LIVE SITE, AT THE SECOND STEP OF THE WALKTHROUGH.

    Twelve periods of teaching, one room, a twelve-period week. It fits exactly,
    so no error is right -- but it is the most fragile week a school can have,
    and the form said NOTHING. The server has warned at 90% since the paragraph
    path was written; `capacityOf()` never did, so an administrator typing into
    the form was told strictly less than one writing a paragraph.

    One rule, two implementations, drifted apart -- the same shape as the
    period-versus-atom adjacency bug that reached two files.

    MY OWN TESTS MISSED IT because the 90% case was only ever asserted against
    the server (tests/test_setup.py). A rule that exists in two places needs
    asserting in both.
    """
    report = _form(
        'form.days = [{name: "Mon", periods: 4}, {name: "Tue", periods: 4},'
        ' {name: "Wed", periods: 4}];'
        'form.rooms = [{name: "Room 1", kind: "classroom", capacity: 40}];'
        'form.teachers = [{name: "Anita Desai"}, {name: "Vikram Rao"}];'
        'form.groups = [{name: "Class 6", size: 30}, {name: "Class 7", size: 30}];'
        'form.lessons = ['
        '{subject: "Mathematics", group: 0, teacher: 0, sessions: 3, duration_periods: 1, min_days: 3, room_kind: ""},'
        '{subject: "Mathematics", group: 1, teacher: 0, sessions: 3, duration_periods: 1, min_days: 3, room_kind: ""},'
        '{subject: "English", group: 0, teacher: 1, sessions: 2, duration_periods: 1, min_days: 2, room_kind: ""},'
        '{subject: "English", group: 1, teacher: 1, sessions: 2, duration_periods: 1, min_days: 2, room_kind: ""},'
        '{subject: "Science", group: 0, teacher: 1, sessions: 2, duration_periods: 1, min_days: 2, room_kind: ""}];'
        "console.log(JSON.stringify(capacityOf()));", tmp_path
    )

    assert report["periods"] == 12 and report["demand"] == 12 and report["rooms"] == 1
    kinds = [kind for kind, _text in report["notes"]]
    assert "bad" not in kinds, "exactly full is not impossible"
    assert kinds == ["warn"], report["notes"]
    assert "100% full" in report["notes"][0][1]


@needs_node
def test_the_browser_and_the_server_agree_on_where_a_warning_starts(tmp_path):
    """
    THE PARITY TEST, which is the one that would have caught the bug above
    rather than the specific case. Both sides warn above 90% of capacity and
    refuse above 100%, so the boundary is asserted from both directions in the
    browser and compared against llm/setup.py's own thresholds.
    """
    def notes_at(sessions: int):
        return _form(
            'form.days = [{name: "Mon", periods: 10}];'
            'form.rooms = [{name: "R", kind: "classroom", capacity: 40}];'
            'form.groups = [{name: "G", size: 30}];'
            # Spread one session per teacher so NO teacher is near their own
            # ceiling: this test is about the ROOM boundary, and a fixture that
            # trips the teacher warning too would pass while measuring the wrong
            # thing. (My first version gave all ten to one person and returned
            # two warnings -- both correct, which is how I know the check works.)
            'form.teachers = Array.from({length: ' + str(sessions) + '},'
            ' (_, i) => ({name: "T" + i}));'
            'form.lessons = Array.from({length: ' + str(sessions) + '},'
            ' (_, i) => ({subject: "S" + i, group: 0, teacher: i, sessions: 1,'
            ' duration_periods: 1, min_days: 1, room_kind: ""}));'
            "console.log(JSON.stringify(capacityOf().notes.map(n => n[0])));", tmp_path
        )

    assert notes_at(9) == [], "nine of ten is 90%, not above it"
    assert notes_at(10) == ["warn"], "ten of ten fits, but only just"
    assert "bad" in notes_at(11), "eleven of ten cannot be placed"

    source = Path("llm/setup.py").read_text(encoding="utf-8")
    assert "* 0.9" in source, "the server's threshold moved; the browser's has not"

def _function_body(name: str) -> str:
    """
    The source of one named function from the page, by brace matching.

    The JavaScript harness does this in JS for functions it wants to EXECUTE;
    this is the Python side, for the ones worth asserting about without running
    them -- error handling whose trigger is a sleeping server, and storage calls
    whose failure mode is a browser setting. Both are real and neither is
    reachable from node.
    """
    html = PAGE.read_text(encoding="utf-8")
    for opener in (f"async function {name}(", f"function {name}("):
        start = html.find(opener)
        if start >= 0:
            break
    assert start >= 0, f"no such function in the page: {name}"

    depth, started = 0, False
    for i in range(start, len(html)):
        if html[i] == "{":
            depth += 1
            started = True
        elif html[i] == "}":
            depth -= 1
            if started and depth == 0:
                return html[start:i + 1]
    raise AssertionError(f"unterminated function: {name}")


def _function_body_js(name: str) -> str:
    """The function's source, for eval inside a node harness."""
    return _function_body(name)


def _code_of(name: str) -> str:
    """
    A function's source with its `//` comments removed.

    Needed because a test asserting "confirm( is not in this function" matched
    the COMMENT explaining why confirm() was avoided. The prose that documents
    a decision will often name the thing the decision rejects, so a test about
    what the code does has to read the code.
    """
    return "\n".join(
        line.split("//")[0] if "//" in line and not line.strip().startswith("*") else line
        for line in _function_body(name).splitlines()
    )


def _div_span(html: str, div_id: str) -> tuple[int, int]:
    """Character span of a <div id="..."> and its matching close tag."""
    start = html.index(f'<div id="{div_id}"')
    depth, i = 0, start
    while i < len(html):
        if html.startswith("<div", i):
            depth += 1
        elif html.startswith("</div>", i):
            depth -= 1
            if depth == 0:
                return start, i + 6
        i += 1
    raise AssertionError(f"unterminated div: {div_id}")


def test_no_field_the_form_submits_is_hidden_when_the_form_is_showing():
    """
    THE SHOWSTOPPER THIS GUARDS, found by a human on the live site.

    `a-name`, `a-title`, `a-pw` and `a-teaches` sat INSIDE <div id="admin-new">,
    the paragraph pane. `pane('admin-form')` hides that pane, so choosing "fill
    in a form instead" hid the very fields createFromForm() goes on to demand --
    and it refused with "Your own name is needed, further up the page", pointing
    at fields that were no longer on the page. **The form could not be submitted
    at all.**

    WHY EVERY EXISTING TEST MISSED IT, which is the part worth remembering:
      - the static check asserts each el("id") names an element that EXISTS.
        All four existed. They were merely invisible.
      - the node harness stubs el() from a FIELDS dict, so the identity values
        were always present -- the harness supplied what the real page never
        collected.
      - the end-to-end test builds a payload with formPayload() and posts it
        from Python, so createFromForm() -- the whole submit path -- never ran.

    A test asserting a field EXISTS is not a test that a user can reach it.
    """
    html = PAGE.read_text(encoding="utf-8")

    body = html[html.index("async function createFromForm"):]
    body = body[: body.index("\n}\n")]
    reads = set(re.findall(r'el\("([^"]+)"\)\.(?:value|checked)', body))
    assert reads, "createFromForm reads no fields at all; this test is inert"

    hidden_start, hidden_end = _div_span(html, "admin-new")
    hidden = html[hidden_start:hidden_end]

    trapped = sorted(field for field in reads if f'id="{field}"' in hidden)
    assert not trapped, (
        "these fields are inside #admin-new, which pane('admin-form') hides, "
        f"yet createFromForm() requires them: {trapped}"
    )


def test_the_kind_picker_is_reachable_from_the_form_too():
    """
    `formPayload()` stamps `institution.type` from the global `kind`, and
    `blankForm()` takes its whole default week from it. Trapped in the hidden
    pane, an administrator could not see or change the kind they were creating.
    """
    html = PAGE.read_text(encoding="utf-8")
    hidden_start, hidden_end = _div_span(html, "admin-new")

    assert 'id="kinds"' not in html[hidden_start:hidden_end]

# ==========================================================================
# 7. SURVIVING A SLEEPING SERVER
# ==========================================================================
#
# Neelesh lost a fully entered school to an HTTP 502. The instance had slept
# while he filled the form in -- which takes longer than the fifteen idle
# minutes it takes to fall asleep -- the POST hit a dead process, and the reload
# that woke the server took every field with it.
#
# Two separate failures, both ordinary rather than exceptional:
#   1. wake() ran only on page load, so the wake that matters most -- the one
#      before Create -- never happened.
#   2. Nothing kept the typing, so recovering from the first cost all of it.

def test_the_submit_path_wakes_the_server_and_retries_once():
    """
    A sleeping instance answers **502**, not a network error, so api()'s
    friendly "could not be reached" message never fired for it: the user simply
    saw `HTTP 502` after fifteen minutes of typing.
    """
    body = _function_body("createFromForm")

    assert "wake(" in body, "the submit path must wake a sleeping instance"
    assert '"f-msg"' in body, "the waking counter must appear by the button, not on the gate"
    for status in ("502", "503", "504"):
        assert status in body, f"a {status} is a starting or dead process, not a refusal"
    assert body.count("await send()") == 2, "retried exactly once, not in a loop"


def test_only_a_dead_process_is_retried_and_never_a_refusal():
    """
    A 409 is the server disagreeing with the request — two of a name unclaimed,
    an institution that exists. Sending it again would just disagree twice, and
    on a POST that creates things a blind retry is how duplicates are made.
    """
    body = _function_body("createFromForm")
    assert "if (!asleep) throw err;" in body


def test_the_password_is_never_written_to_browser_storage():
    """
    THE LINE THAT MATTERS IN THE WHOLE FEATURE. Browser storage is readable by
    anything else on this origin and persists until something clears it: fine
    for a name or a room list, wrong for a credential. Everything else the
    person typed is kept, precisely so that the one omission is deliberate and
    visible rather than incidental.

    READ FROM THE CODE, NOT THE SOURCE. The comment inside keepForm() explains
    why `a-pw` is excluded -- and so it names it. Asserting against the raw text
    matched that explanation and failed. Second time today: prose documenting a
    decision almost always names the thing the decision rejects.
    """
    code = _code_of("keepForm")

    assert 'el("a-pw")' not in code, "the password must not be persisted"
    assert "password" not in code
    assert '"f-inst"' in code and "form," in code, "the school itself must be kept"


def test_the_kept_form_is_dropped_only_once_the_server_has_it():
    """
    Clearing before the POST would turn a failed create into the very data loss
    this exists to prevent.
    """
    body = _function_body("createFromForm")
    assert "forgetForm()" in body

    before = body.index("forgetForm()")
    assert body.index("await send()") < before, "the copy outlives an unsuccessful send"


def test_every_use_of_browser_storage_tolerates_it_being_unavailable():
    """
    Private browsing, a full quota, or storage switched off altogether. Losing
    the safety net is not a reason to break the form somebody is typing into.
    """
    for name in ("keepForm", "keptForm", "forgetForm"):
        body = _function_body(name)
        assert "try {" in body and "catch" in body, f"{name} must not throw"


def test_a_restored_form_offers_a_way_to_start_again():
    """
    Picking up where somebody left off is only a kindness if they can decline
    it. A form that silently refills itself with last week's school is worse
    than an empty one.
    """
    body = _function_body("openForm")
    assert "keptForm()" in body
    assert "askStartOver()" in body, "the banner must offer a way out"

    html = PAGE.read_text(encoding="utf-8")
    for name in ("askStartOver", "startOver", "keepWhatIsThere"):
        assert f"function {name}()" in html, name


def test_clearing_the_form_takes_two_presses_and_no_browser_dialog():
    """
    Clearing cannot be undone, so one stray click must not do it. A native
    confirm() would stop the whole page and read as something having gone
    wrong, so the question is asked in place -- with the SAFE choice as the
    solid button and the destructive one as the quiet ghost, not the reverse.
    """
    ask = _function_body("askStartOver")
    code = _code_of("askStartOver")

    assert "confirm(" not in code and "alert(" not in code
    assert "no undo" in ask, "the consequence must be stated, not implied"
    assert 'onclick="startOver()"' in ask
    assert 'onclick="keepWhatIsThere()"' in ask

    clear = ask.index('onclick="startOver()"')
    keep = ask.index('onclick="keepWhatIsThere()"')
    assert clear < keep, "the keep button comes last, nearest the thumb"
    assert 'class="ghost small" type="button" onclick="startOver()"' in ask, (
        "the destructive choice must be the quiet one"
    )


def test_the_restored_banner_says_when_it_was_kept_and_what_is_missing():
    """
    Two facts somebody needs on sight: that this is THEIR typing and not a
    stranger's, and that the password is not part of it -- otherwise they press
    Create, get told the password is too short, and cannot see why.
    """
    body = _function_body("openForm")

    assert "when(kept.saved_at)" in body
    assert "password is not" in body
    assert '"f-restore"' in body, "the banner must not render below the Create button"

    stamp = _function_body("when")
    assert "toLocaleTimeString" in stamp
    assert "Number.isNaN" in stamp, "a corrupted timestamp must not print Invalid Date"

def test_the_restore_banner_is_above_the_form_and_not_below_the_button():
    """
    IT WAS RENDERING INTO #f-msg, which sits after the Create button at the foot
    of a six-step form -- so the notice telling somebody their typing had
    survived was itself below the fold, and they had to scroll past the whole
    form to find it. Neelesh reloaded, saw nothing, and asked where it had gone.

    A notice about the STATE of the form belongs above the form. #f-msg keeps
    what it is for: what happened when you pressed the button, beside the button.
    """
    html = PAGE.read_text(encoding="utf-8")

    start, end = _div_span(html, "admin-form")
    pane = html[start:end]
    assert 'id="f-restore"' in pane and 'id="f-msg"' in pane

    assert pane.index('id="f-restore"') < pane.index('id="f-inst"'), (
        "the restore banner must come before the first field"
    )
    assert pane.index('id="f-btn"') < pane.index('id="f-msg"'), (
        "submit feedback belongs after the button it reports on"
    )

    for name in ("openForm", "askStartOver", "keepWhatIsThere"):
        assert '"f-restore"' in _function_body(name), name

def test_every_field_the_save_reads_can_actually_trigger_a_save():
    """
    FOUND ON THE LIVE SITE. keepForm() reads the institution's name, the start
    time and the period length straight off the page, but it only RAN from
    paintCapacity() -- which fires when a table row changes. Those three inputs
    had no handler at all, so they were saved only incidentally, whenever the
    next row happened to change.

    Typing a name and reloading lost the name. Typing a name and then a teacher
    kept both. Which is the worst kind of bug: it works whenever you test it in
    a hurry, and fails for the person who fills the form in the order the form
    is laid out -- top to bottom.

    This is the general version, derived from what keepForm() reads rather than
    from a list written here, so a fourth field added later cannot repeat it.
    """
    html = PAGE.read_text(encoding="utf-8")
    # EVERY field, not only the f- ones. The first version of this test matched
    # `f-[a-z-]+` only, so when the identity fields were added to keepForm() it
    # would not have noticed that they, too, had no handler -- the same bug a
    # second time, past a test written to prevent it. A test scoped to the
    # examples that prompted it is barely a general test at all.
    body = _function_body("keepForm")
    read = set(re.findall(r'el\("([a-z][a-z0-9-]*)"\)\.(?:value|checked)', body))
    assert len(read) >= 4, f"keepForm reads too few fields to be real: {read}"

    for field in sorted(read):
        pattern = re.compile(r'<(?:input|select|textarea) id="'
                             + re.escape(field) + r'"[^>]*>', re.S)
        tag = pattern.search(html)
        assert tag, f"no form element for {field}"
        assert "keepForm()" in tag.group(0), (
            f'{field} is saved by keepForm() but cannot trigger it: typing in it '
            "and reloading would lose what was typed"
        )


@needs_node
def test_a_name_typed_and_nothing_else_survives_a_reload(tmp_path):
    """
    The exact sequence that failed: type into the top fields, touch no row, come
    back. Driven through the page's own keepForm/keptForm rather than through the
    handler, since the handler is what the test above checks.
    """
    report = _form(
        'FIELDS["f-inst"] = "Greenfield School";'
        'FIELDS["f-start"] = "09:00";'
        'FIELDS["f-mins"] = 45;'
        "keepForm();"                       # what oninput now does
        'const kept = keptForm();'
        "console.log(JSON.stringify({"
        " institution: kept.institution, start: kept.start, mins: kept.mins }));",
        tmp_path,
    )

    # "45" and not 45: an input's value is a string in a browser, and the
    # harness mirrors that. openForm assigns it straight back, so the round trip
    # is faithful either way.
    assert report == {"institution": "Greenfield School", "start": "09:00", "mins": "45"}

def test_the_password_field_alone_carries_no_save_handler():
    """
    The mirror of the test above, and the reason this feature is safe: every
    other field in the set triggers a save, so the ONE that does not is the one
    decision worth asserting out loud. If somebody later copies the handler onto
    a-pw for consistency, this fails.
    """
    html = PAGE.read_text(encoding="utf-8")
    tag = re.search(r'<input id="a-pw"[^>]*>', html, re.S)

    assert tag, "no password field"
    assert "keepForm" not in tag.group(0)
    assert 'type="password"' in tag.group(0)


def test_the_banner_tells_the_truth_about_what_came_back():
    """
    It says "everything you typed is still here -- your password is not". That
    sentence was a promise the code did not keep: the name and title were left
    out too, so somebody read it, trusted it, and found their name gone. Either
    the sentence or the code had to change; the name is not a secret, so the
    code did.
    """
    keep = _function_body("keepForm")
    restore = _function_body("openForm")

    for field in ("a-name", "a-title", "a-teaches"):
        assert field in keep, f"{field} is promised by the banner but not kept"
        assert field in restore, f"{field} is kept but never put back"

# ==========================================================================
# 8. ONE LIST OF PANES, READ BY EVERY PATH THAT SWITCHES THEM
# ==========================================================================
#
# FOUND ON THE LIVE SITE. After signing in, the sign-in form was still sitting
# at the top of the page, above the teacher's own timetable.
#
# The cause was the same rule written twice. go() hid seven panes by name;
# adopt() hid four, and "signin" was not among them -- because adopt() was
# written for the REGISTRATION flow, which arrives from #join, and the direct
# sign-in path was added later without revisiting it.
#
# This project has now paid for that shape three times: period-versus-atom
# adjacency in two files, the capacity warning diverging between browser and
# server, and this. The fix is never "add the missing entry"; it is to leave
# only one place where the entry could be missing.

def test_every_top_level_pane_is_named_in_the_one_list():
    """
    Derived from the MARKUP, not from a list written here. A test that compared
    the code against its own copy of the names would drift exactly as the two
    copies in the page did.
    """
    html = PAGE.read_text(encoding="utf-8")
    panes = set(re.findall(r'^<section id="([a-z-]+)"', html, re.M))
    declared = set(re.findall(
        r'const PANES = \[([^\]]+)\]', html)[0].replace('"', "").split(", "))

    assert panes, "no top-level sections found; this test is inert"
    assert panes == declared, (
        f"panes in the markup but not in PANES: {sorted(panes - declared)}; "
        f"in PANES but not in the markup: {sorted(declared - panes)}"
    )


def test_no_path_hides_panes_by_writing_the_names_out_again():
    """
    THE ACTUAL GUARD. Both go() and adopt() must hide by iterating PANES. A
    literal list inside either one is how "signin" came to be hidden by one path
    and not the other, and it would pass the test above while still being wrong.

    Only the HIDING is constrained. go(which) shows one pane BY NAME -- that is
    what routing is -- and my first version of this test banned the names
    outright and failed on `show("signin")`.
    """
    html = PAGE.read_text(encoding="utf-8")

    for name in ("go", "adopt"):
        assert "for (const id of PANES)" in _code_of(name), (
            f"{name}() does not hide through the shared list"
        )

    # Exactly one array of pane names in the whole page: the declaration.
    arrays = re.findall(r'\[\s*"gate"[^\]]*\]', html)
    assert len(arrays) == 1, (
        f"{len(arrays)} literal pane lists in the page; there must be one. "
        "A second copy is free to drift from the first."
    )


@needs_node
def test_adopting_a_session_leaves_only_the_home_pane_showing(tmp_path):
    """
    The behaviour itself: whatever was on screen before, signing in ends with
    home and nothing else.
    """
    shown = _form(
        "const hidden = new Set(); const shownIds = new Set();"
        "const hide = id => { hidden.add(id); shownIds.delete(id); };"
        "const show = id => { shownIds.add(id); hidden.delete(id); };"
        "const PANES = ['gate','signin','admin-auth','join','home','result','review'];"
        "let token, roles, me, joinCode;"
        "show('signin');"                      # a returning teacher's screen
        + _function_body_js("adopt")
        + "adopt({access_token:'t', roles:['teacher'], name:'Anita',"
          " person_id:'t_anita', code:'ABC123'});"
          "console.log(JSON.stringify([...shownIds]));",
        tmp_path,
    )
    assert shown == ["home"], shown


@needs_node
def test_two_classes_in_one_period_are_both_drawn(tmp_path):
    """
    FOUND BY A HUMAN READING THE GRID. The header said twelve lessons placed;
    ten were on the page.

    The slot map was keyed by day and period ALONE and held a single lesson, so
    the second class to be written into a period overwrote the first and it
    vanished -- while the footer went on reporting it as shown. A whole-school
    view has two classes running at once as a matter of course; the only reason
    it survived this long is that an earlier solve happened to spread twelve
    lessons across twelve separate periods.

    Built by hand rather than solved, because the point is what the RENDERER
    does with two rows in one slot -- and a solver that chose not to overlap
    would quietly make this test prove nothing. That has already happened three
    times in this project, so the overlap is constructed here and asserted.
    """
    data = {
        "institution": {
            "days": [{"name": "Mon", "periods": 2, "starts": ["09:00", "09:45"]}],
            "breaks": [],
        },
        "rows": [
            {"subject": "Mathematics", "day": "Mon", "starts": "09:00",
             "minutes": 45, "room": "Room 1", "teacher": "Anita", "group": "Class 6"},
            {"subject": "English", "day": "Mon", "starts": "09:00",
             "minutes": 45, "room": "Room 2", "teacher": "Vikram", "group": "Class 7"},
        ],
    }
    out = run_js(
        """
        institution = DATA.institution;
        const html = weekGrid(DATA.rows);
        console.log(JSON.stringify({ html }));
        """,
        data,
        tmp_path,
    )
    html = out["html"]

    assert "Class 6" in html, "the first class was overwritten and lost"
    assert "Class 7" in html, "the second class is missing"
    assert "Mathematics" in html and "English" in html
    assert "2 sessions shown" in html, (
        "the footer must count what it DREW, not what it was handed"
    )


@needs_node
def test_the_footer_owns_up_when_a_lesson_will_not_fit_the_grid(tmp_path):
    """
    A row whose day or start time matches nothing in the week is skipped by two
    bare `continue`s. That is defensible -- it cannot be drawn -- but the footer
    claimed it had been shown, which is how ten lessons passed for twelve.
    """
    data = {
        "institution": {
            "days": [{"name": "Mon", "periods": 1, "starts": ["09:00"]}],
            "breaks": [],
        },
        "rows": [
            {"subject": "Mathematics", "day": "Mon", "starts": "09:00",
             "minutes": 45, "room": "Room 1", "teacher": "Anita", "group": "Class 6"},
            {"subject": "English", "day": "Sat", "starts": "09:00",
             "minutes": 45, "room": "Room 2", "teacher": "Vikram", "group": "Class 7"},
        ],
    }
    out = run_js(
        """
        institution = DATA.institution;
        console.log(JSON.stringify({ html: weekGrid(DATA.rows) }));
        """,
        data,
        tmp_path,
    )
    assert "1 session shown" in out["html"]
    assert "could not be placed" in out["html"], (
        "a dropped lesson must be admitted, not silently absorbed"
    )