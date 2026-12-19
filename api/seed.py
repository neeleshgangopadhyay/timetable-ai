"""
Register a demo institution against a running server, in one command.

WHY THIS EXISTS. The server holds everything in memory and `--reload` restarts
it on every file change, so a development session means re-registering the same
school many times a day. Doing that by hand through the docs page is twenty
clicks and a large JSON paste each time; this is one command.

It is a CLIENT, not a backdoor. It calls the same public routes a browser calls,
with no privileged access and no import of AppState -- so if registration is
broken, this breaks in exactly the same way rather than papering over it by
reaching into the process. That distinction matters: a seeder that bypassed the
routes could leave registration untested and still appear to work.

    python -m api.seed
    python -m api.seed --url https://timetable-ai.onrender.com
    python -m api.seed --file examples/rosewood-school.json
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_URL = "http://127.0.0.1:8000"
DEFAULT_FILE = "examples/rosewood-school.json"


def post(url: str, path: str, body: dict) -> tuple[int, dict]:
    request = urllib.request.Request(
        f"{url.rstrip('/')}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            return exc.code, json.loads(raw or b"{}")
        except json.JSONDecodeError:
            return exc.code, {"detail": raw.decode("utf-8", "replace")[:300]}
    except urllib.error.URLError as exc:
        print(f"could not reach {url}: {exc.reason}", file=sys.stderr)
        print("Is the server running?  python -m uvicorn api.server:app --reload",
              file=sys.stderr)
        raise SystemExit(2) from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--file", default=DEFAULT_FILE)
    parser.add_argument("--password", default="rosewood-2026",
                        help="used for every seeded account, so you need remember one")
    args = parser.parse_args()

    path = Path(args.file)
    if not path.exists():
        print(f"no such file: {path}", file=sys.stderr)
        return 2
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["password"] = args.password

    status, admin = post(args.url, "/register/admin", payload)
    if status != 201:
        print(f"the admin could not be registered ({status}): {admin.get('detail')}",
              file=sys.stderr)
        return 1

    code = admin["code"]
    print(f"\n  {payload['institution']['institution']['name']}")
    print(f"  join code   {code}")
    print(f"  password    {args.password}   (all accounts)\n")
    print(f"  {'ROLE':<10} {'SIGN IN AS':<22} NAME")
    print(f"  {'-' * 10} {'-' * 22} {'-' * 22}")
    print(f"  {'admin':<10} {admin['person_id']:<22} {payload['name']}")

    # Everyone already named in the institution gets an account, so each role
    # can be looked through immediately. These go through /register/teacher like
    # anybody else; registration is not special-cased for seeded people.
    for person in payload["institution"].get("people", []):
        if "teacher" not in person.get("roles", []):
            continue
        status, body = post(args.url, "/register/teacher", {
            "code": code, "name": person["name"], "password": args.password,
        })
        if status == 201:
            print(f"  {'teacher':<10} {body['person_id']:<22} {person['name']}")
        else:
            print(f"  teacher {person['name']} failed ({status}): {body.get('detail')}")

    for group in payload["institution"].get("groups", []):
        name = f"{group['name']} Pupil"
        status, body = post(args.url, "/register/student", {
            "code": code, "name": name, "password": args.password,
            "group": group["name"],
        })
        if status == 201:
            print(f"  {'student':<10} {body['person_id']:<22} {name} ({group['name']})")
        else:
            print(f"  student for {group['name']} failed ({status}): {body.get('detail')}")

    print(f"\n  {args.url}/docs\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())