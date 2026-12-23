"""
The six benchmark command-line tools.

WHY THIS MATTERS MORE THAN ITS SIZE SUGGESTS. These CLIs produce every figure
published in the README and on the results page: 18 of 19 complete, the 85.4%
mean soft-cost reduction, comp11 at zero, the node counts. Those numbers are the
project's evidence, and until now nothing checked the programs that generate
them. A benchmark harness that silently miscounts does not fail -- it publishes.

Open since Phase 5, which is five sessions.

NO REAL ITC DATA. The instances are gitignored on purpose and SourceForge is
unreachable from CI, so every test here GENERATES its own .ctt files through
bench/generate.py. That is not a compromise: it means these tests run in a bare
clone, which is the only place the figures can be reproduced from scratch.

EVERY CLI TEST CHDIRS. `bench.run --generate` writes to `data/synthetic` and
`--csv` defaults to `results/benchmark.csv`, both RELATIVE to the working
directory. Without a chdir these tests would write into the repository -- which
is exactly what tests/test_build.py did to web/dist in Session 11 before a
`finally` was added.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

from bench.generate import generate_ctt, generate_infeasible, write_scaling_suite
from core.itc import parse_itc_text

# Small on purpose. These tests check that the harness COUNTS correctly, not
# that the solver is good, and a 6-course instance exercises every line of the
# reporting path that a 300-course one does -- in a fiftieth of the time.
TINY = dict(num_courses=6, num_rooms=2, days=3, periods_per_day=3,
            num_curricula=3, load_factor=0.5)


@pytest.fixture(scope="module")
def instances(tmp_path_factory) -> Path:
    """
    A directory of three generated instances, built once for the whole module.

    Two solvable and one impossible, because a harness that reports only
    successes has never had its failure column exercised.
    """
    directory = tmp_path_factory.mktemp("ctt")
    (directory / "synth01.ctt").write_text(
        generate_ctt(name="synth01", seed=1, **TINY), encoding="utf-8")
    (directory / "synth02.ctt").write_text(
        generate_ctt(name="synth02", seed=2, **TINY), encoding="utf-8")
    (directory / "impossible.ctt").write_text(
        generate_infeasible(), encoding="utf-8")
    return directory


@pytest.fixture
def here(monkeypatch, tmp_path):
    """Run inside a throwaway directory, so output files land nowhere real."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def run_cli(module: str, monkeypatch, *args) -> int:
    """Invoke a CLI's main() the way the command line does."""
    monkeypatch.setattr(sys, "argv", [module, *args])
    import importlib
    return importlib.import_module(module).main()


# ==========================================================================
# 1. the generator, which every other test depends on
# ==========================================================================

def test_a_generated_instance_parses_back_into_what_was_asked_for():
    """
    THE FOUNDATION. Every test in this file, and three other test files, build
    their fixtures with generate_ctt. If the generator and the parser disagreed,
    all of them would be testing something other than what they describe -- and
    they would still pass.
    """
    instance = parse_itc_text(generate_ctt(name="check", seed=3, **TINY))

    assert instance.name == "check"
    assert len(instance.courses) == TINY["num_courses"]
    assert len(instance.curricula) == TINY["num_curricula"]
    assert len(instance.problem.rooms()) == TINY["num_rooms"]
    assert instance.problem.grid.days == TINY["days"]
    assert instance.problem.grid.atoms_per_day == TINY["periods_per_day"]


def test_the_header_counts_agree_with_the_sections_beneath_them():
    """
    A .ctt header declares how many courses and rooms follow. The parser trusts
    those numbers, so a generator whose header disagreed with its own body would
    produce instances that parse into something subtly different from what the
    test intended -- quietly, with no error anywhere.
    """
    text = generate_ctt(name="hdr", seed=4, **TINY)
    header = dict(
        line.split(":", 1) for line in text.splitlines()
        if ":" in line and not line.startswith(" ") and line.split(":")[0].istitle()
    )
    blocks: dict[str, list[str]] = {}
    current = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.endswith(":") and stripped.isupper():
            current = stripped
            blocks[current] = []
        elif current and stripped and stripped != "END.":
            blocks[current].append(stripped)

    assert len(blocks["COURSES:"]) == int(header["Courses"])
    assert len(blocks["ROOMS:"]) == int(header["Rooms"])
    assert len(blocks["CURRICULA:"]) == int(header["Curricula"])
    assert len(blocks["UNAVAILABILITY_CONSTRAINTS:"]) == int(header["Constraints"])


def test_the_same_seed_gives_the_same_instance_and_a_different_one_does_not():
    """
    Reproducibility is the whole claim of a benchmark. If the generator drifted,
    a figure published last week could not be reproduced this week and nobody
    would know which run was wrong.
    """
    assert generate_ctt(name="s", seed=7, **TINY) == generate_ctt(name="s", seed=7, **TINY)
    assert generate_ctt(name="s", seed=7, **TINY) != generate_ctt(name="s", seed=8, **TINY)


def test_the_load_factor_controls_how_full_the_week_is():
    """
    `load_factor` is how a hard instance is generated on purpose. If it were
    ignored, every generated instance would be equally easy and the scaling
    suite would measure nothing.
    """
    slots = TINY["days"] * TINY["periods_per_day"] * TINY["num_rooms"]
    loose = parse_itc_text(generate_ctt(name="a", seed=5, **{**TINY, "load_factor": 0.3}))
    tight = parse_itc_text(generate_ctt(name="b", seed=5, **{**TINY, "load_factor": 0.9}))

    assert len(loose.problem.events) < len(tight.problem.events)
    assert len(tight.problem.events) <= slots, "more lectures than slots is unplaceable"


def test_the_impossible_instance_really_is_impossible():
    """
    Used by the explanation tests and by `--break-course`. If it ever became
    satisfiable, every test that expects a conflict would pass for the wrong
    reason.
    """
    instance = parse_itc_text(generate_infeasible())
    lectures = len(instance.problem.events)
    slots = instance.problem.grid.total_atoms * len(instance.problem.rooms())

    assert lectures > slots, f"{lectures} lectures into {slots} slots is not impossible"


def test_the_scaling_suite_writes_instances_that_all_parse(here):
    written = write_scaling_suite(here / "suite")

    assert len(written) >= 3, "a scaling suite of one measures no scaling"
    sizes = []
    for path in written:
        assert path.exists()
        sizes.append(len(parse_itc_text(path.read_text(encoding="utf-8")).courses))
    assert sizes == sorted(sizes), "a scaling suite should grow"
    assert len(set(sizes)) > 1, "every instance the same size is not a scale"


# ==========================================================================
# 2. the reporting functions, which is where a figure goes wrong silently
# ==========================================================================

def test_the_benchmark_table_has_a_row_for_every_instance(instances):
    from bench.run import format_markdown, run_directory

    rows = run_directory(instances)
    assert len(rows) == 3, [r.instance for r in rows]

    table = format_markdown(rows)
    body = [line for line in table.splitlines() if line.startswith("|")]
    assert len(body) == 3 + 2, "a header, a rule, and one line per instance"
    for row in rows:
        assert row.instance in table


def test_the_impossible_instance_is_reported_as_not_hard_feasible(instances):
    """
    THE COLUMN THAT MUST NOT LIE. `hard_feasible` is what the README's "18 of 19
    complete" rests on. A harness that called an incomplete timetable feasible
    would inflate the headline figure of the whole project.
    """
    from bench.run import run_directory

    rows = {row.instance: row for row in run_directory(instances)}
    assert rows["Impossible"].hard_feasible is False
    assert rows["Impossible"].unplaced > 0
    assert rows["Impossible"].placed + rows["Impossible"].unplaced == rows["Impossible"].lectures


def test_placed_and_unplaced_always_account_for_every_lecture(instances):
    """
    An arithmetic invariant rather than an expected value, so it holds for any
    instance and any solver: nothing may be lost or double-counted.
    """
    from bench.run import run_directory

    for row in run_directory(instances):
        assert row.placed + row.unplaced == row.lectures, row.instance
        assert 0 <= row.graph_density <= 1, row.instance
        assert row.soft_total == (row.soft_capacity + row.soft_min_days
                                  + row.soft_compactness + row.soft_stability), row.instance


def test_the_csv_carries_every_row_and_every_column(instances, here):
    from bench.run import run_directory, write_csv

    rows = run_directory(instances)
    out = here / "benchmark.csv"
    write_csv(rows, out)

    with out.open(encoding="utf-8", newline="") as handle:
        written = list(csv.DictReader(handle))

    assert len(written) == len(rows)
    assert {r["instance"] for r in written} == {r.instance for r in rows}
    assert "hard_feasible" in written[0] and "soft_total" in written[0]


# ==========================================================================
# 3. each CLI, end to end
# ==========================================================================

def test_the_benchmark_cli_writes_its_csv_and_reports_feasibility(instances, here, monkeypatch, capsys):
    code = run_cli("bench.run", monkeypatch, "--dir", str(instances),
                   "--csv", str(here / "out.csv"))
    out = capsys.readouterr().out

    assert code == 0
    assert (here / "out.csv").exists()
    assert "NOT hard-feasible" in out, "the impossible instance must be named"
    assert "Impossible" in out


def test_the_benchmark_cli_says_so_rather_than_pretending_when_there_is_no_data(here, monkeypatch, capsys):
    """
    The commonest state of a fresh clone: the ITC files are gitignored, so this
    is what a new reader hits first. Returning 0 with an empty table would read
    as "benchmarked, nothing wrong".
    """
    (here / "empty").mkdir()
    code = run_cli("bench.run", monkeypatch, "--dir", str(here / "empty"))
    captured = capsys.readouterr()

    assert code == 1
    assert "nothing to benchmark" in captured.err
    assert "no .ctt files" in captured.err


def test_the_unplaced_cli_lists_each_instance_and_its_shortfall(instances, here, capsys):
    from bench.unplaced import main

    assert main([str(instances)]) == 0
    out = capsys.readouterr().out

    assert "synth01" in out and "impossible" in out
    assert "lects" in out and "unpl" in out


def test_the_unplaced_cli_refuses_an_empty_directory(here, capsys):
    from bench.unplaced import main

    (here / "nothing").mkdir()
    assert main([str(here / "nothing")]) == 1
    assert "no .ctt files" in capsys.readouterr().out


def test_the_comparison_cli_reports_greedy_against_search(instances, here, monkeypatch, capsys):
    """
    THE SOURCE OF "8 -> 18". This CLI is what produced the headline, so its
    table must carry both columns and a summary line.
    """
    code = run_cli("bench.compare", monkeypatch, "--dir", str(instances),
                   "--timeout", "2")
    out = capsys.readouterr().out

    assert code == 0
    assert "synth01" in out and "synth02" in out
    # The two columns the headline rests on, and the guarantee underneath it.
    assert "Greedy placed" in out and "Search placed" in out
    assert "regressions vs greedy   0" in out, "search may never place fewer than greedy"
    assert "complete, with search   2 / 3" in out, out


def test_the_pipeline_cli_runs_every_stage_and_never_gets_worse(instances, here, monkeypatch, capsys):
    """
    Annealing starts from the search's answer, so its result can never be worse
    -- that was a real bug in Session 5, where the search returned something
    worse than its own seed. The CLI's own summary is where it would show.
    """
    code = run_cli("bench.pipeline", monkeypatch, "--dir", str(instances),
                   "--search", "1", "--anneal", "1", "--seed", "0")
    out = capsys.readouterr().out

    assert code == 0
    assert "synth01" in out
    assert "cost regressions         0" in out, "annealing starts from the search's answer"
    assert "complete timetables      2 / 3" in out, out


def test_the_explanation_cli_names_a_conflict_on_an_impossible_instance(here, monkeypatch, capsys):
    """
    `--break-course` makes an instance impossible on purpose and then asks the
    explainer which requests caused it. If it named nothing, Phase 6 would be
    decorative.
    """
    directory = here / "one"
    directory.mkdir()
    (directory / "synth01.ctt").write_text(
        generate_ctt(name="synth01", seed=1, unavailability_rate=0.25, **TINY),
        encoding="utf-8")

    code = run_cli("bench.explain", monkeypatch, "--dir", str(directory),
                   "--break-course", "--budget", "1")
    out = capsys.readouterr().out

    assert code == 0
    assert "synth01" in out
    assert "relaxable constraints" in out, "the explainer must say what it examined"
    assert "barred all week" in out, "the deliberately broken course must be named"


def test_the_diagnose_cli_works_with_no_api_key_at_all(here, monkeypatch, capsys):
    """
    `--fake` exists so the explanation path can be exercised without a model,
    which is how it runs in CI. A diagnose CLI that needed a key would be
    untestable anywhere the key is absent -- which is everywhere public.
    """
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    directory = here / "one"
    directory.mkdir()
    (directory / "synth01.ctt").write_text(
        generate_ctt(name="synth01", seed=1, unavailability_rate=0.25, **TINY),
        encoding="utf-8")

    code = run_cli("bench.diagnose", monkeypatch, "--dir", str(directory),
                   "--fake", "--break-course", "--budget", "1")
    out = capsys.readouterr().out

    assert code == 0
    assert out.strip(), "the fake path must still produce a report"


# ==========================================================================
# 4. the reporting protocol, which was stating something untrue
# ==========================================================================
#
# comp11 and comp15 are held back from the summary line, as they are from every
# published CB-CTT table: comp11 is trivial (optimum 0) and comp15 is
# byte-identical to comp03 but for its name header. They are still solved and
# still shown, because hiding an instance is worse than explaining it.
#
# THE BUG THESE TESTS GUARD. The line printed the whole NOT_REPORTED set
# regardless of what was present, so running the harness on any other directory
# announced "excluded: comp11, comp15" having excluded nothing. On the real ITC
# directory both ARE present, so no published figure was ever affected -- but a
# summary line stating a fact that is not true of its own run is precisely the
# slip this project has written down six times.

def excluded_dir(tmp_path: Path, *stems: str) -> Path:
    directory = tmp_path / ("excl_" + "_".join(stems or ("none",)))
    directory.mkdir()
    (directory / "synth01.ctt").write_text(
        generate_ctt(name="synth01", seed=1, **TINY), encoding="utf-8")
    for n, stem in enumerate(stems):
        (directory / f"{stem}.ctt").write_text(
            generate_ctt(name=stem, seed=20 + n, **TINY), encoding="utf-8")
    return directory


@pytest.mark.parametrize("module", ["bench.compare", "bench.pipeline"])
def test_the_summary_names_no_exclusions_when_none_were_excluded(
    module, tmp_path, here, monkeypatch, capsys
):
    """
    AND STILL PRINTS THE LINE. My first fix made the parenthetical conditional
    without parenthesising it, so the two implicitly concatenated f-strings fell
    under one conditional and the whole "reported instances" line vanished when
    nothing was held back. Asserting the count survives is the half that caught it.
    """
    args = ["--dir", str(excluded_dir(tmp_path))]
    args += ["--timeout", "1"] if module == "bench.compare" else ["--search", "1", "--anneal", "1"]
    assert run_cli(module, monkeypatch, *args) == 0

    out = capsys.readouterr().out
    assert "reported instances      1" in out, out
    assert "excluded" not in out


@pytest.mark.parametrize("module", ["bench.compare", "bench.pipeline"])
def test_the_summary_names_only_the_excluded_instance_that_is_present(
    module, tmp_path, here, monkeypatch, capsys
):
    """comp11 is there, comp15 is not. Only comp11 may be named."""
    args = ["--dir", str(excluded_dir(tmp_path, "comp11"))]
    args += ["--timeout", "1"] if module == "bench.compare" else ["--search", "1", "--anneal", "1"]
    assert run_cli(module, monkeypatch, *args) == 0

    out = capsys.readouterr().out
    assert "(excluded: comp11)" in out, out
    assert "comp15" not in out
    assert "reported instances      1" in out, "the held-back one must leave the count"


def test_an_excluded_instance_is_still_solved_and_still_shown(tmp_path, here, monkeypatch, capsys):
    """
    The protocol is to exclude from the SUMMARY, not from the table. Dropping the
    row entirely would be hiding it, which the module docstring explicitly
    refuses to do.
    """
    assert run_cli("bench.compare", monkeypatch,
                   "--dir", str(excluded_dir(tmp_path, "comp11")), "--timeout", "1") == 0

    out = capsys.readouterr().out
    # The asterisk is the documented marker: "still solved and still shown,
    # marked with an asterisk, because hiding an instance is worse than
    # explaining why it does not count."
    rows = [line for line in out.splitlines() if line.startswith("| comp11* |")]
    assert len(rows) == 1, out
    assert "| 9 | 9 | 9 |" in rows[0], "it was solved, not skipped"