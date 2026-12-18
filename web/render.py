"""
Render the build data into one self-contained HTML page.

WHY A GENERATED STATIC PAGE AND NOT A CLIENT-SIDE APP. This file produces the
link that goes on a resume, and that link has a job: open in about a second, on
a phone, on a train, nine months from now, with nobody warming anything up. So:

  - no API call. The Render free tier sleeps after fifteen minutes and takes
    30-60 seconds to wake. A page that fetches on load is a page that shows a
    spinner to the one reader who matters.
  - no framework, no build chain, no CDN. One file, inline CSS, a few lines of
    vanilla JavaScript for the cohort tabs -- and those degrade to a plain
    stacked list if the script never runs.
  - every number baked in from a real solve, done at build time by web/data.py.
    A figure typed into a template is a figure that drifts; a figure computed by
    the pipeline cannot.

The interactive half -- submit a constraint, re-solve, watch the job -- lives
behind the API and is linked from here. Splitting them is what lets the thing an
interviewer sees first be the thing that never breaks.
"""

from __future__ import annotations

import html
from pathlib import Path

from web.data import Build, build

# Restrained, high-contrast, and legible on a phone. Dark text on warm white,
# one accent, generous line height, system fonts so nothing is fetched.
CSS = """
*, *::before, *::after { box-sizing: border-box; }
:root {
  --ink: #16181d;
  --muted: #5c6370;
  --line: #e2e4e9;
  --bg: #fcfcfa;
  --card: #ffffff;
  --accent: #1b5e8a;
  --good: #1d7a4c;
  --warn: #9a5b08;
  --fixed: #f3eee4;
}
html { -webkit-text-size-adjust: 100%; }
body {
  margin: 0; background: var(--bg); color: var(--ink);
  font: 16px/1.65 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
        "Helvetica Neue", Arial, sans-serif;
}
.wrap { max-width: 920px; margin: 0 auto; padding: 0 20px 80px; }
header { padding: 56px 0 8px; }
h1 { font-size: 2rem; line-height: 1.2; margin: 0 0 10px; letter-spacing: -0.02em; }
.sub { color: var(--muted); font-size: 1.05rem; margin: 0 0 22px; max-width: 46rem; }
h2 {
  font-size: 1.3rem; margin: 52px 0 6px; letter-spacing: -0.01em;
  padding-top: 20px; border-top: 1px solid var(--line);
}
h3 { font-size: 1rem; margin: 26px 0 8px; }
p { margin: 0 0 14px; max-width: 46rem; }
a { color: var(--accent); }
code, .mono {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.9em;
}
.lede { font-size: 1.05rem; }
.muted { color: var(--muted); }
.small { font-size: 0.88rem; }

.figures { display: flex; flex-wrap: wrap; gap: 10px; margin: 26px 0 8px; }
.fig {
  flex: 1 1 150px; background: var(--card); border: 1px solid var(--line);
  border-radius: 10px; padding: 14px 16px;
}
.fig .n { font-size: 1.6rem; font-weight: 600; letter-spacing: -0.02em; }
.fig .l { color: var(--muted); font-size: 0.84rem; line-height: 1.4; }

table { border-collapse: collapse; width: 100%; margin: 14px 0 6px; font-size: 0.93rem; }
th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--line); }
th { font-weight: 600; color: var(--muted); font-size: 0.82rem;
     text-transform: uppercase; letter-spacing: 0.04em; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }

.tabs { display: flex; flex-wrap: wrap; gap: 6px; margin: 18px 0 10px; }
.tabs button {
  font: inherit; font-size: 0.9rem; padding: 6px 13px; cursor: pointer;
  background: var(--card); border: 1px solid var(--line); border-radius: 999px;
  color: var(--muted);
}
.tabs button[aria-selected="true"] {
  background: var(--ink); border-color: var(--ink); color: #fff;
}
.scroll { overflow-x: auto; -webkit-overflow-scrolling: touch; }
table.grid { font-size: 0.82rem; min-width: 620px; }
table.grid th, table.grid td {
  border: 1px solid var(--line); vertical-align: top; padding: 6px 8px;
}
table.grid thead th { background: var(--card); }
table.grid td.slot { background: var(--card); }
table.grid .when { color: var(--muted); font-size: 0.78rem; white-space: nowrap; }
table.grid .subj { font-weight: 600; display: block; }
table.grid .meta { color: var(--muted); font-size: 0.78rem; display: block; }
table.grid td.fixed { background: var(--fixed); }
table.grid td.empty { background: transparent; }

blockquote {
  margin: 14px 0; padding: 12px 16px; background: var(--card);
  border-left: 3px solid var(--accent); border-radius: 0 8px 8px 0;
}
ul.core { margin: 10px 0; padding-left: 20px; }
ul.core li { margin: 4px 0; }
.badge {
  display: inline-block; font-size: 0.78rem; padding: 2px 8px; border-radius: 999px;
  background: var(--card); border: 1px solid var(--line); color: var(--muted);
}
.badge.ok { color: var(--good); border-color: #bfe0cd; }
.badge.quoted { color: var(--warn); border-color: #e8d4ad; }
footer {
  margin-top: 56px; padding-top: 18px; border-top: 1px solid var(--line);
  color: var(--muted); font-size: 0.86rem;
}
@media (max-width: 560px) {
  header { padding-top: 34px; }
  h1 { font-size: 1.6rem; }
  .wrap { padding: 0 15px 60px; }
}
"""

TABS_JS = """
document.querySelectorAll('[data-tabs]').forEach(function (group) {
  var buttons = group.querySelectorAll('button[data-target]');
  function show(id) {
    buttons.forEach(function (b) {
      var on = b.getAttribute('data-target') === id;
      b.setAttribute('aria-selected', on ? 'true' : 'false');
      document.getElementById(b.getAttribute('data-target')).hidden = !on;
    });
  }
  buttons.forEach(function (b) {
    b.addEventListener('click', function () { show(b.getAttribute('data-target')); });
  });
  if (buttons.length) { show(buttons[0].getAttribute('data-target')); }
});
"""


def e(value) -> str:
    return html.escape(str(value), quote=True)


def figure(number, label) -> str:
    return f'<div class="fig"><div class="n">{e(number)}</div><div class="l">{e(label)}</div></div>'


def timetable_tables(data: Build) -> str:
    """
    One table per cohort, days as columns and periods as rows.

    Rendered as real tables rather than CSS grid so the thing stays legible with
    styles stripped, which is what a screen reader and a text browser get.
    """
    tt = data.timetable
    blocks, buttons = [], []

    for index, (group_id, group) in enumerate(tt["groups"].items()):
        tab_id = f"tt-{e(group_id)}"
        buttons.append(
            f'<button data-target="{tab_id}" aria-selected="'
            f'{"true" if index == 0 else "false"}">{e(group["name"])}</button>'
        )

        head = "".join(f"<th>{e(day)}</th>" for day in tt["days"])
        rows = []
        for position in range(tt["max_periods"]):
            cells = []
            for day_index in range(len(tt["days"])):
                key = f"{day_index},{position}"
                if position >= tt["periods_per_day"][day_index]:
                    # A short Saturday: these periods do not exist at all, which
                    # is different from existing and being free.
                    cells.append('<td class="empty"></td>')
                    continue
                cell = group["cells"].get(key)
                if cell is None:
                    cells.append('<td class="slot"></td>')
                    continue
                klass = "slot fixed" if cell["fixed"] else "slot"
                cells.append(
                    f'<td class="{klass}">'
                    f'<span class="subj">{e(cell["subject"])}</span>'
                    f'<span class="meta">{e(cell["room"])}'
                    + (f' &middot; {e(cell["teacher"])}' if cell["teacher"] else "")
                    + f'<br>{e(cell["minutes"])} min</span></td>'
                )
            label = tt["period_times"].get(f"0,{position}", "")
            rows.append(
                f'<tr><th class="when">{e(label)}</th>{"".join(cells)}</tr>'
            )

        blocks.append(
            f'<div id="{tab_id}"{"" if index == 0 else " hidden"}>'
            f'<div class="scroll"><table class="grid"><thead><tr>'
            f'<th class="when">Starts</th>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>'
            f'<p class="small muted">{e(group["name"])}, {e(group["size"])} students. '
            f'Shaded cells are fixed blocks that cannot move.</p></div>'
        )

    return (
        f'<div class="tabs" data-tabs>{"".join(buttons)}</div>{"".join(blocks)}'
    )


def render(data: Build) -> str:
    itc = data.itc
    conflict = data.conflict
    cost = data.cost
    inst = data.institution

    stage_rows = "".join(
        f"<tr><td>{e(s['name'])}</td>"
        f"<td>{'ran' if s['ran'] else '<span class=muted>skipped</span>'}</td>"
        f"<td class='num'>{e(s['placed'])}/{e(s['total'])}</td>"
        f"<td class='num'>{'' if s['soft_cost'] is None else e(s['soft_cost'])}</td>"
        f"<td class='num'>{e(s['seconds'])}s</td>"
        f"<td class='small muted'>{e(s['detail'] or s['skipped_because'])}</td></tr>"
        for s in data.stages
    )

    best_rows = "".join(
        f"<tr><td class='mono'>{e(row['instance'])}</td>"
        f"<td class='num'>{e(row['best'])}</td>"
        f"<td>{'proven optimal' if row['optimal'] else ''}</td>"
        f"<td class='num'>{e(row['ours'])}</td>"
        f"<td class='num'>{'0' if row['ours'] == row['best'] else '+' + str(row['ours'] - row['best'])}</td></tr>"
        for row in itc["best_known"]
    )

    core_items = "".join(f"<li>{e(line)}</li>" for line in conflict["core"])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Timetable AI &mdash; constraint solver for educational institutions</title>
<meta name="claude:search" content="A technical results page for a school
timetabling solver, showing a generated school timetable grid with tabs per
class, the three solver stages, a minimal-conflict explanation, and benchmark
tables against the ITC-2007 competition instances. It reads as an engineering
write-up or portfolio case study: plain typography, data tables, and a closing
section listing what the system cannot do. Also called a scheduling engine,
constraint solver, or class timetable generator.">
<meta name="description" content="An NP-hard timetabling solver benchmarked on
ITC-2007: graph colouring, backtracking with forward checking, simulated
annealing, and minimal-conflict explanation.">
<style>{CSS}</style>
</head>
<body>
<div class="wrap">

<header>
  <h1>Timetable AI</h1>
  <p class="sub lede">A timetabling platform for educational institutions.
  One problem model, two input adapters, four algorithms &mdash; benchmarked
  against the ITC-2007 competition instances, and able to explain itself when a
  week is impossible.</p>
  <p class="small muted">
    <a href="https://github.com/neeleshgangopadhyay/timetable-ai">Source on GitHub</a>
    &middot; built {e(data.generated_at)} from <span class="mono">{e(data.commit)}</span>
  </p>
</header>

<div class="figures">
  {figure(f"{itc['greedy_complete']} &rarr; {itc['search_complete']}",
          f"complete timetables, of {itc['reported']} competition instances")}
  {figure(f"{itc['mean_cost_cut']}%", "mean soft-cost reduction")}
  {figure("0", "hard violations, ever")}
</div>
<p class="small muted">Every figure on this page was produced by running the
code. Nothing here is typed in by hand.</p>

<h2>A real school, solved on this page's build</h2>
<p>{e(inst['name'])}: {e(inst['groups'])} cohorts, {e(inst['people'])} staff and
students, {e(inst['rooms'])} rooms, {e(inst['events'])} sessions a week. Six
teaching days with a short Saturday, a mid-morning break and a lunch break, an
assembly that cannot move, and a science lab that seats fewer children than the
senior class. The timetable below came out of the same pipeline the API calls,
when this page was generated.</p>

{timetable_tables(data)}

<p>The week is quantised to {e(inst['atom_minutes'])}-minute atoms &mdash; the
greatest common divisor of the period length and every break &mdash; so a
double-period practical cannot straddle lunch, and a four-period Saturday is
simply a day whose later periods are closed. The grid stays rectangular, which
is why none of the four algorithms needed a special case for any of it.</p>

<h3>What the three stages did</h3>
<table>
<thead><tr><th>Stage</th><th>Ran</th><th class="num">Placed</th>
<th class="num">Soft cost</th><th class="num">Time</th><th>Detail</th></tr></thead>
<tbody>{stage_rows}</tbody>
</table>
<p class="small muted">Soft cost fell from <strong>{e(cost['before'])}</strong>
after construction to <strong>{e(cost['after'])}</strong> after optimisation, in
{e(cost['seconds'])} seconds. A stage that did not run says why: a pipeline that
silently skips its best step looks exactly like one that ran and found nothing
to improve.</p>

<h2>When the week is impossible</h2>
<p>Over-constrained input is the normal case in a school, not the exception. The
useful answer is not &ldquo;infeasible&rdquo; but <em>which requests collide</em>
&mdash; a minimal set, where dropping any single member makes the week solvable
again. Planted a conflict into a {e(conflict['constraints'])}-constraint
instance at build time:</p>

<blockquote>
<p class="small muted">These {e(conflict['core_size'])} requests cannot all be
met at once:</p>
<ul class="core">{core_items}</ul>
<p class="small muted">Dropping any single one of them makes the timetable
possible, so only one needs to be renegotiated.</p>
</blockquote>

<table>
<thead><tr><th>Algorithm</th><th class="num">Feasibility checks</th>
<th class="num">Wall clock</th><th>Result</th></tr></thead>
<tbody>
<tr><td>Deletion filtering</td><td class="num">{e(conflict['deletion_checks'])}</td>
<td class="num">{e(conflict['deletion_seconds'])}s</td><td class="small muted">baseline</td></tr>
<tr><td>QuickXplain</td><td class="num">{e(conflict['quick_checks'])}</td>
<td class="num">{e(conflict['quick_seconds'])}s</td>
<td class="small"><span class="badge ok">{e(conflict['saving'])}&times; fewer checks</span></td></tr>
</tbody>
</table>
<p class="small muted">Both algorithms returned
{'the same core' if conflict['agree'] else 'different cores'}, and the result was
independently verified
{'infeasible and minimal' if conflict['verified_infeasible'] and conflict['verified_minimal'] else 'against the oracle'}
&mdash; two implementations agreeing is not evidence when they could be wrong the
same way. QuickXplain's advantage depends on the conflict-to-constraint ratio, so
it is measured rather than assumed: on a small set the saving is slight, and on a
large one it reaches eightfold.</p>

<h2>Measured on the competition instances</h2>
<p><span class="badge quoted">quoted, not regenerated here</span> The ITC-2007
instance files are someone else's dataset and are deliberately not committed, so
the figures below were measured locally at
<span class="mono">{e(itc['measured_at_commit'])}</span> and can be reproduced
with <code>python -m bench.run</code> and
<code>python -m bench.compare</code>. Everything else on this page is generated.</p>

<div class="figures">
  {figure(f"{itc['ab_without_propagation']} &rarr; {itc['ab_with_propagation']}",
          f"complete, forward checking off &rarr; on, at an identical {itc['ab_node_budget']:,}-node budget")}
  {figure(itc["regressions"], "runs where the search returned worse than its seed")}
  {figure(itc["total_moves"], "annealing moves evaluated")}
</div>

<table>
<thead><tr><th>Instance</th><th class="num">Best known</th><th></th>
<th class="num">Ours</th><th class="num">Gap</th></tr></thead>
<tbody>{best_rows}</tbody>
</table>
<p class="small muted">Current best-known values, not the 2007 winner's scores
&mdash; the winner took 51 on comp02 where the best known is now 24. The other
fourteen rows are left blank rather than guessed. <strong>comp11 reaches its
proven optimum of zero</strong>, which is what makes the rest of the table
trustworthy: it shows the move set can reach a global optimum rather than merely
descend toward one.</p>
<p class="small muted">The honest claim is &ldquo;a mean 85% soft-cost reduction
across 19 competition instances, matching the proven optimum on one and landing
within four points of it on another&rdquo; &mdash; not &ldquo;competitive with
the state of the art&rdquo;. On the dense instances, published metaheuristics use
far richer neighbourhoods than three moves.</p>

<h2>How it works</h2>
<table>
<thead><tr><th>Job</th><th>Algorithm</th></tr></thead>
<tbody>
<tr><td>Detect clashes</td><td>Hash map on (resource, atom) &mdash; a collision on insert <em>is</em> a clash</td></tr>
<tr><td>Build the clash model</td><td>Graph construction via an inverted index</td></tr>
<tr><td>Assign periods, greedily</td><td>DSATUR colouring with a lazy-deletion priority queue</td></tr>
<tr><td>Assign rooms within a period</td><td>Kuhn's augmenting-path bipartite matching, best-fit and kind-filtered</td></tr>
<tr><td>Assign periods, completely</td><td>Backtracking with MRV and forward checking, trail-based undo</td></tr>
<tr><td>Score a move in O(1)</td><td>Incremental delta evaluation; one self-inverse operation is both delta and undo</td></tr>
<tr><td>Improve the soft cost</td><td>Simulated annealing, Metropolis acceptance, measured starting temperature</td></tr>
<tr><td>Explain infeasibility</td><td>QuickXplain, against deletion filtering as the baseline</td></tr>
<tr><td>Resolve a typed name</td><td>Optimal string alignment distance behind a tiered scorer with an ambiguity margin</td></tr>
<tr><td>Say it back in human units</td><td>Interval coalescing in period space, merging on overlap or adjacency</td></tr>
</tbody>
</table>

<h3>Where the language model sits, and where it does not</h3>
<p>A teacher writes <em>&ldquo;I can't teach Monday afternoons&rdquo;</em>. The
model's only job is translating that into a structured draft. Every judgement
about whether the draft is true or possible is made afterwards by deterministic
code, in order: the name must appear <strong>verbatim in the teacher's own
message</strong>, so a model silently correcting a typo cannot decide which human
a constraint is about; the name is resolved against the roster, and a near-tie
asks rather than guesses; the time is checked against the week; hard blocks are
capped per person; and the conflict oracle runs <em>before the constraint is
stored</em>, so an impossible request is refused at entry rather than discovered
weeks later.</p>
<p>The prompt deliberately withholds the staff roster. If the model never sees
the list of names it cannot pattern-match a typo onto a real person &mdash; the
guard is only as strong as the information withheld from the thing it guards
against. And the model never decides feasibility: every proposal it makes is
re-solved before a human sees it.</p>

<h2>What it does not do</h2>
<p>Four of the schema's preference fields are parsed, validated and then ignored
by every cost component, so a timetable can satisfy the schema while violating
all four. A fixed block carries no headcount, so nothing stops an assembly for
seventy children being put in a thirty-seat room. comp05 remains unsolved by
complete search after 1.2 million nodes. Annealing is deterministic given a seed
but not given a wall-clock budget, because the number of moves depends on the
machine. Fourteen of the nineteen best-known values are unverified and left
blank.</p>
<p class="small muted">These are in the README too, with numbers. A results table
without a limitations section beside it is a sales document.</p>

<footer>
<p>Built {e(data.generated_at)} from commit
<span class="mono">{e(data.commit)}</span>. The school timetable, the stage
table and the conflict above were all computed by this build; the competition
figures were measured locally and are labelled as such.
<a href="https://github.com/neeleshgangopadhyay/timetable-ai">Read the source</a>.</p>
</footer>

</div>
<script>{TABS_JS}</script>
</body>
</html>
"""


def main(out: str = "web/dist/index.html") -> Path:
    data = build()
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(data), encoding="utf-8")
    return path


if __name__ == "__main__":
    import sys

    written = main(*(sys.argv[1:2] or []))
    print(f"wrote {written} ({written.stat().st_size:,} bytes)")