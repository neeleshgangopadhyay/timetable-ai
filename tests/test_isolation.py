"""
The engine imports nothing but the standard library.

WHY THIS IS A TEST AND NOT A README SENTENCE. The claim is load-bearing: it is
what lets the solver run on Python 3.10 while FastAPI requires 3.11, what keeps
the requirements split across three files, and what would let the engine be
embedded anywhere. An unchecked claim like that rots the first time somebody
adds a convenient import.

TWO FAILED ATTEMPTS AT THIS CHECK, both of which reported success while testing
nothing:

  1. `find_module` / `load_module` -- removed in Python 3.12, so the blocker
     never blocked and every module imported normally. Reported as proof twice.

  2. Raising bare `ImportError` from the finder. A genuinely absent package
     raises `ModuleNotFoundError`, a SUBCLASS of ImportError, and modern
     pytest's `importorskip` deliberately does not skip on a plain ImportError.
     So the simulation did not resemble absence closely enough to be absence.

The working version uses `find_spec` and raises `ModuleNotFoundError`, which is
what the import system itself raises. The lesson is the project's recurring one:
a check that cannot fail is worse than no check, because it is reported as
evidence.
"""

import importlib
import sys

import pytest

# Every package the engine must run without. api/ needs pyjwt and the web layer;
# nothing in core, solver, llm or bench may.
FORBIDDEN = ("fastapi", "starlette", "uvicorn", "httpx", "pydantic", "jwt")

ENGINE_MODULES = [
    "core.model", "core.validator", "core.itc", "core.itc_cost",
    "core.constraints", "core.schema", "core.resolve", "core.intervals",
    "solver.conflict_graph", "solver.matching", "solver.dsatur",
    "solver.propagation", "solver.backtracking", "solver.soft_state",
    "solver.annealing", "solver.mus",
    "llm.client", "llm.explain", "llm.parse", "llm.setup",
    "bench.generate", "bench.run", "bench.unplaced", "bench.compare",
    "bench.pipeline", "bench.explain", "bench.diagnose",
    "api.jobs",
]


class _Blocker:
    """
    A meta-path finder that makes the forbidden packages genuinely absent.

    `find_spec` is the hook the import system actually calls in 3.12+, and
    `ModuleNotFoundError` is what it raises for a package that is not installed.
    Both details matter: the earlier versions of this got one each wrong and
    silently passed.
    """

    def __init__(self, names):
        self.names = tuple(names)

    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split(".")[0]
        if root in self.names:
            raise ModuleNotFoundError(f"No module named {root!r}", name=root)
        return None


@pytest.fixture
def without_third_party():
    """Remove the forbidden packages and block their re-import."""
    blocker = _Blocker(FORBIDDEN)
    saved = {
        name: module for name, module in sys.modules.items()
        if name.split(".")[0] in FORBIDDEN
    }
    engine = {
        name: module for name, module in sys.modules.items()
        if name.split(".")[0] in ("core", "solver", "llm", "bench", "api", "web")
    }
    for name in list(saved) + list(engine):
        sys.modules.pop(name, None)

    sys.meta_path.insert(0, blocker)
    try:
        yield
    finally:
        sys.meta_path.remove(blocker)
        sys.modules.update(saved)
        sys.modules.update(engine)


def test_the_blocker_actually_blocks(without_third_party):
    """
    The check on the check. Two earlier versions of this file passed while
    blocking nothing, so the first assertion is that absence is real.
    """
    for name in FORBIDDEN:
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(name)


@pytest.mark.parametrize("module", ENGINE_MODULES)
def test_an_engine_module_imports_with_no_third_party_packages(
    module, without_third_party
):
    importlib.import_module(module)


def test_api_auth_is_the_one_module_that_needs_a_dependency(without_third_party):
    """
    Not a gap -- the boundary. api/auth.py needs pyjwt, which is why tokens live
    in api/ and not in the engine, and why requirements-api.txt exists separately
    from requirements-web.txt.
    """
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("api.auth")

# --------------------------------------------------------------------------
# a second project-wide invariant, for the same reason as the first
# --------------------------------------------------------------------------
#
# NO FILE MAY HAND SOMEBODY A COMMAND THAT PRINTS A SECRET.
#
# This rule was written into the project's own notes after Session 10, where I
# told Neelesh not to paste the generated JWT_SECRET into the chat and then gave
# him `python -c "import secrets; print(...)"` to generate it. Terminal
# scrollback is exactly what gets pasted into a chat, so the advice and the
# command cancelled out and two live values ended up in the transcript.
#
# It stayed a note, and a note is a request. Three sessions later `api/auth.py`
# was still handing out that command in an error message -- the project's own
# standing rule, sitting unfixed in the code that handles the secret, because
# nothing checked it. This is the same lesson as the "Friday" bug: an
# instruction is a request, and only a check is a guarantee.

from pathlib import Path     # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# Where advice to a human can live: code, docs, deployment config, the page.
ADVICE = sorted(
    path
    for pattern in ("*.py", "*.md", "*.yml", "*.yaml", "*.html", "*.txt")
    for path in ROOT.rglob(pattern)
    if ".git" not in path.parts
    and "venv" not in path.parts
    and "node_modules" not in path.parts
    and path.name != Path(__file__).name          # this file names the pattern
)


def test_there_are_files_to_check_at_all():
    """
    Guards the guard. A glob that quietly matched nothing would make the test
    below pass for ever while checking no file -- which is precisely the inert
    check this module was written about.
    """
    assert len(ADVICE) > 30, f"only {len(ADVICE)} files matched; the glob is broken"
    assert any(p.name == "auth.py" for p in ADVICE)
    assert any(p.name == "README.md" for p in ADVICE)


def test_no_file_tells_anyone_to_print_a_secret_to_a_terminal():
    """
    The specific shape that caused the leak: generating a secret and sending it
    to stdout. Writing one into a git-ignored file is fine; displaying it is
    not, because the next thing that happens to a terminal is a copy and paste.
    """
    offenders = []
    for path in ADVICE:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for number, line in enumerate(text.splitlines(), 1):
            lowered = line.lower()
            if "print(" not in lowered and "echo " not in lowered:
                continue
            if any(token in lowered for token in ("token_urlsafe", "token_hex",
                                                 "jwt_secret", "llm_api_key",
                                                 "secrets.token")):
                # Writing to a file is the sanctioned route, even though the
                # line mentions both a secret and a write.
                if ".open(" in line or "write(" in line or ">>" in line:
                    continue
                offenders.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()}")

    assert not offenders, (
        "these lines hand somebody a command that prints a secret:\n  "
        + "\n  ".join(offenders)
    )