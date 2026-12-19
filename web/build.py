"""
Build the static site.

    index.html    the application -- a client of the API
    results.html  the benchmark write-up, generated from a real solve

The application is a plain static page now rather than a Pyodide bundle. Once
accounts moved to the server there was nothing left for an in-browser Python
runtime to do, and it cost every visitor a 10 MB download before the first
screen. The engine still has no third-party imports; that is now a property of
the deployment rather than a requirement of the page.
"""

from __future__ import annotations

import shutil
from pathlib import Path

DIST = Path("web/dist")


def main() -> int:
    DIST.mkdir(parents=True, exist_ok=True)

    shutil.copyfile("web/client.html", DIST / "index.html")
    print(f"wrote {DIST / 'index.html'} "
          f"({(DIST / 'index.html').stat().st_size:,} bytes)")

    # render.main() writes a file and DEFAULTS TO index.html, which is now the
    # application. Passing the destination explicitly is not tidiness here: the
    # default would silently overwrite the app with the benchmark write-up, and
    # the only symptom would be a deployed site that looks like last week's.
    from web.render import main as render_results

    written = render_results(out=str(DIST / "results.html"))
    print(f"wrote {written} ({written.stat().st_size:,} bytes)")

    stale = DIST / "engine.json"
    if stale.exists():
        # Left over from the Pyodide build. Deleting it matters: a 240 KB file
        # the page no longer fetches would still be deployed and still be served.
        stale.unlink()
        print("removed web/dist/engine.json (the Pyodide bundle is no longer used)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())