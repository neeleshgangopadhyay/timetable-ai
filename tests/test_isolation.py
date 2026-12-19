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