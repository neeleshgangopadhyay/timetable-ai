"""
The HTTP surface (Phase 8).

WHAT THIS LAYER IS FOR, and what it deliberately is not. Every hard question in
this project was answered before a route existed: the solve is a background job
with a concurrency cap (api/jobs.py), authorisation is a role SET in a signed
token (api/auth.py), and an English request becomes a verified constraint behind
five deterministic checks (llm/parse.py). So this module is thin on purpose. It
should read as plumbing, because everything load-bearing is underneath it.

THREE DECISIONS WORTH DEFENDING.

**1. The availability window is a state machine with teeth.** Teachers may submit
only while it is open; the admin may generate only once it is closed. Both halves
matter and the second is the one people leave out: generating from a half-collected
set produces a timetable that looks finished, gets published, and is then wrong for
whoever had not answered yet. The window exists to make "we have everyone's
requests" a checkable fact rather than an assumption.

**2. A timetable is filtered by the caller's own principal, never by a parameter.**
There is no `GET /timetable?person=...`. A student asking for a colleague's schedule
is not a request this API can express, because the filter is the `sub` claim of
their own token. Authorisation that depends on a route handler remembering to
compare two ids is authorisation that will eventually forget.

**3. Solving returns 202 and a poll URL.** Never a blocking request. Construction is
milliseconds but the search is allowed ten seconds, annealing spends its whole
budget by design, and a free-tier host kills a long request anyway.

WHAT IS NOT HERE, so nobody mistakes absence for oversight: there is no database
(state is in memory and a restart loses it, which the deployment notes accept), no
password reset or refresh-token rotation (a seeded demo needs neither, and
pretending otherwise would be security theatre), and no change-request approval
queue yet -- that is real work, not a stub, and it belongs in its own phase.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from api.auth import (
    AuthError,
    Principal,
    UserStore,
    issue_token,
    load_secret,
    read_token,
)
from api.jobs import DONE, JobStore
from core.constraints import RelaxableConstraint, problem_with
from core.intervals import describe_atoms
from core.schema import InstitutionInstance
from llm.client import ChatClient
from llm.parse import merge_accepted, parse_constraints


# --------------------------------------------------------------------------
# state
# --------------------------------------------------------------------------


@dataclass
class AppState:
    """
    Everything the API needs, in one injectable object.

    Not module-level globals: a test that cannot build a fresh application is a
    test that leaks state into the next one, and the window being a state machine
    makes that leak especially easy to miss -- one test closing the window would
    silently change what a later test is allowed to do.
    """

    institution: InstitutionInstance
    users: UserStore
    secret: str
    client: ChatClient | None = None
    jobs: JobStore = field(default_factory=JobStore)
    window_open: bool = True
    submitted_by: set[str] = field(default_factory=set)
    published: dict | None = None

    def teachers(self) -> list[str]:
        """
        Whoever is expected to submit availability.

        Read from the role SET, so a dean who also teaches is counted once and is
        counted -- the case that a single `role` field would have lost.
        """
        return sorted(
            person_id
            for person_id, person in self.institution.people.items()
            if "teacher" in person.roles
        )

    def outstanding(self) -> list[str]:
        return [t for t in self.teachers() if t not in self.submitted_by]


# --------------------------------------------------------------------------
# request and response bodies
# --------------------------------------------------------------------------


class LoginRequest(BaseModel):
    person_id: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    person_id: str
    name: str
    roles: list[str]


class ConstraintRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class WindowRequest(BaseModel):
    open: bool


# --------------------------------------------------------------------------
# authentication
# --------------------------------------------------------------------------

bearer = HTTPBearer(auto_error=False)


def create_app(state: AppState) -> FastAPI:
    app = FastAPI(
        title="timetable-ai",
        description=(
            "Timetabling for educational institutions. Solving runs as a "
            "background job; authorisation is a role set in a signed token."
        ),
    )
    app.state.store = state

    def current(
        request: Request,
        credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    ) -> Principal:
        """
        The caller, as proven by their token.

        A missing header and a bad token both produce the same 401: whether an
        endpoint needs a token is not a secret worth leaking, but which part of a
        token failed is.
        """
        if credentials is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="sign in again",
                headers={"WWW-Authenticate": "Bearer"},
            )
        try:
            return read_token(credentials.credentials, request.app.state.store.secret)
        except AuthError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail=exc.detail,
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc

    def requires(*roles: str):
        """
        A dependency that admits any caller holding at least one of these roles.

        Stated per route rather than checked inside handlers. A role test buried
        in a function body is one that the next endpoint forgets to copy, and the
        failure is silent: the route works, for everybody.
        """

        def guard(principal: Principal = Depends(current)) -> Principal:
            if not principal.has_role(*roles):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=(
                        f"this needs one of: {', '.join(sorted(roles))}; "
                        f"you have: {', '.join(sorted(principal.roles))}"
                    ),
                )
            return principal

        return guard

    # ---------------------------------------------------------------- auth

    @app.post("/auth/login", response_model=TokenResponse)
    def login(body: LoginRequest, request: Request) -> TokenResponse:
        store: AppState = request.app.state.store
        try:
            account = store.users.authenticate(body.person_id, body.password)
        except AuthError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

        return TokenResponse(
            access_token=issue_token(
                account.person_id, account.name, account.roles, store.secret
            ),
            person_id=account.person_id,
            name=account.name,
            roles=sorted(account.roles),
        )

    @app.get("/me")
    def me(principal: Principal = Depends(current)) -> dict:
        return {
            "person_id": principal.person_id,
            "name": principal.name,
            "roles": sorted(principal.roles),
        }

    # -------------------------------------------------------- the institution

    @app.get("/institution")
    def institution(request: Request, principal: Principal = Depends(current)) -> dict:
        """The shape of the week. Everyone needs it; nobody needs the roster."""
        inst: InstitutionInstance = request.app.state.store.institution
        return {
            "name": inst.name,
            "kind": inst.kind,
            "days": [{"name": d.name, "periods": d.periods} for d in inst.days],
            "breaks": [
                {"after_period": b.after_period, "minutes": b.minutes, "name": b.name}
                for b in inst.breaks
            ],
            "atom_minutes": inst.problem.grid.atom_minutes,
            "rooms": [
                {"id": r.id, "name": r.name, "kind": r.kind, "capacity": r.capacity}
                for r in inst.rooms.values()
            ],
            "groups": [
                {"id": g.id, "name": g.name, "size": g.size}
                for g in inst.groups.values()
            ],
        }

    # ------------------------------------------------------------ the window

    @app.get("/window")
    def window(request: Request, principal: Principal = Depends(current)) -> dict:
        """
        Who has answered and who has not.

        The outstanding list is only shown to an admin: it is a roster of
        colleagues who have not done a task yet, which is management information
        rather than something every teacher should read about every other.
        """
        store: AppState = request.app.state.store
        body = {
            "open": store.window_open,
            "submitted": principal.person_id in store.submitted_by,
            "expected": len(store.teachers()),
            "received": len(store.submitted_by),
        }
        if principal.has_role("admin"):
            body["outstanding"] = store.outstanding()
        return body

    @app.post("/window")
    def set_window(
        body: WindowRequest,
        request: Request,
        principal: Principal = Depends(requires("admin")),
    ) -> dict:
        store: AppState = request.app.state.store
        store.window_open = body.open
        return {
            "open": store.window_open,
            "received": len(store.submitted_by),
            "outstanding": store.outstanding(),
        }

    # ------------------------------------------------------- the constraints

    @app.post("/constraints")
    def submit_constraint(
        body: ConstraintRequest,
        request: Request,
        principal: Principal = Depends(requires("teacher")),
    ) -> dict:
        """
        English in, a verified constraint out -- or a reason why not.

        The five checks live in llm/parse.py and are not repeated here. What this
        route adds is the window test and the ATTRIBUTION test below.
        """
        store: AppState = request.app.state.store
        if not store.window_open:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="the availability window is closed; ask the admin to reopen it",
            )
        if store.client is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "no language model is configured, so requests cannot be read "
                    "from free text; submit a structured constraint instead"
                ),
            )

        outcome = parse_constraints(
            body.text,
            store.institution,
            store.client,
            id_prefix=f"req-{principal.person_id}",
        )

        # ATTRIBUTION. A teacher may only submit their OWN availability. The
        # parser resolves whichever name the message contains, so without this a
        # teacher could type a colleague's name and block that colleague's week --
        # an authorisation hole reached through a text box rather than a route.
        # An admin is exempt, because entering a request on someone's behalf is
        # part of the job.
        if not principal.has_role("admin"):
            for interpretation in outcome.interpretations:
                if (
                    interpretation.person_id is not None
                    and interpretation.person_id != principal.person_id
                ):
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail=(
                            "that request is about somebody else. Submit your own "
                            "availability, or ask an admin to enter theirs."
                        ),
                    )

        if outcome.accepted:
            store.institution.constraints = list(
                merge_accepted(store.institution, outcome)
            )
            store.submitted_by.add(principal.person_id)

        return {
            "fell_back": outcome.fell_back,
            "fallback_reason": outcome.fallback_reason,
            "results": [
                {
                    "stated": i.stated,
                    "status": i.status,
                    "message": i.render(),
                    "person_id": i.person_id,
                    "conflict": i.conflict,
                    "questions": list(i.questions),
                    "problems": list(i.problems),
                }
                for i in outcome.interpretations
            ],
        }

    @app.get("/constraints")
    def list_constraints(
        request: Request, principal: Principal = Depends(requires("admin"))
    ) -> dict:
        inst: InstitutionInstance = request.app.state.store.institution
        return {
            "constraints": [
                {
                    "id": c.id,
                    "person_id": c.course_id,
                    "description": c.description,
                    "when": describe_atoms(
                        c.forbidden_atoms,
                        inst.problem.grid,
                        inst.period_starts,
                        day_names=[d.name for d in inst.days],
                    ),
                }
                for c in inst.constraints
            ]
        }

    # ------------------------------------------------------------ the solve

    @app.post("/solve", status_code=status.HTTP_202_ACCEPTED)
    def solve(
        request: Request, principal: Principal = Depends(requires("admin"))
    ) -> dict:
        """
        Start a solve and return where to watch it.

        202, not 200: the work has been accepted, not completed. The window must
        be closed first -- see the module docstring.
        """
        store: AppState = request.app.state.store
        if store.window_open:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"the availability window is still open and "
                    f"{len(store.outstanding())} of {len(store.teachers())} "
                    "teachers have not submitted. Close it first, or generate "
                    "knowing the timetable will not reflect their requests."
                ),
            )
        # APPLY THE CONSTRAINTS. This is not optional plumbing: parse_institution
        # narrows allowed_atoms for hard requests it reads from the file, but a
        # constraint that arrives later through /constraints only lands in the
        # constraints LIST. Without this the API accepts a request, tells the
        # teacher it is recorded, and then schedules straight over it -- which is
        # exactly what the first end-to-end walkthrough did: "Rajesh Sharma
        # cannot teach Monday" was accepted, and his Monday lessons were then
        # placed on Monday.
        #
        # problem_with() is Phase 6's own operation and already does this
        # correctly, rebuilding each domain from baseline_atoms rather than from
        # every atom in the week, so period boundaries and closed breaks survive.
        effective = replace(
            store.institution,
            problem=problem_with(
                store.institution,
                store.institution.constraints,
                frozenset(c.id for c in store.institution.constraints),
            ),
        )
        try:
            job = store.jobs.submit(effective)
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)
            ) from exc

        return {"job_id": job.id, "poll": f"/solve/{job.id}"}

    @app.get("/solve/{job_id}")
    def poll(
        job_id: str, request: Request, principal: Principal = Depends(current)
    ) -> dict:
        store: AppState = request.app.state.store
        job = store.jobs.get(job_id)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="no such job; it may have finished long enough ago to be forgotten",
            )
        body = job.public()

        # Publishing on completion rather than requiring a second call: the admin
        # polled until done, and a separate "publish" step that can be forgotten
        # is a step that will be.
        if job.status == DONE and not job.hard_violations and store.published is None:
            store.published = dict(job.assignment)
        return body

    # -------------------------------------------------------- the timetable

    @app.get("/timetable")
    def timetable(request: Request, principal: Principal = Depends(current)) -> dict:
        """
        The caller's own timetable, and nobody else's.

        Filtered by the `sub` claim of their token -- there is no person
        parameter to pass. An admin sees everything, which is the one case where
        a wider view is the job rather than a leak.
        """
        store: AppState = request.app.state.store
        if store.published is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="no timetable has been generated yet",
            )

        inst = store.institution
        grid = inst.problem.grid
        day_names = [d.name for d in inst.days]

        if principal.has_role("admin"):
            visible = sorted(store.published)
        else:
            visible = [
                e for e in inst.events_for(principal.person_id) if e in store.published
            ]

        rows = []
        for event_id in visible:
            placement = store.published[event_id]
            event = inst.problem.events[event_id]
            day, _ = grid.day_period(placement.start_atom)
            activity_id = inst.activity_of_event.get(event_id)
            activity = inst.activities.get(activity_id) if activity_id else None
            rows.append(
                {
                    "event_id": event_id,
                    "name": event.name,
                    "subject": activity.subject if activity else event.name,
                    "day": day_names[day] if day < len(day_names) else str(day),
                    "when": describe_atoms(
                        frozenset({placement.start_atom}),
                        grid,
                        inst.period_starts,
                        day_names=day_names,
                    ),
                    "starts": grid.clock_time(placement.start_atom),
                    # Duration alongside the subject, which is what an
                    # administrator asked for: "40 min" says more than "1 period"
                    # to somebody reading a printed sheet.
                    "minutes": event.duration_atoms * grid.atom_minutes,
                    "room": (
                        inst.rooms[placement.room_id].name
                        if placement.room_id in inst.rooms
                        else placement.room_id
                    ),
                    "teacher": (
                        inst.people[activity.teacher_id].name
                        if activity and activity.teacher_id in inst.people
                        else None
                    ),
                }
            )

        rows.sort(key=lambda r: (r["day"], r["starts"]))
        body = {"rows": rows, "count": len(rows)}

        # A student with no class set is a half-finished roster, and saying so is
        # more useful than an empty list that looks like a free week.
        person = inst.people.get(principal.person_id)
        if (
            not rows
            and person is not None
            and person.group_id is None
            and principal.has_role("student")
        ):
            body["note"] = (
                "you are not assigned to a class yet, so there is nothing to show"
            )
        return body

    # ----------------------------------------------------------- the metrics

    @app.get("/metrics")
    def metrics(
        request: Request, principal: Principal = Depends(requires("admin"))
    ) -> dict:
        """
        What the solver actually did. Three families, per the project's own
        evaluation plan -- and a stage that did not run says so.
        """
        store: AppState = request.app.state.store
        finished = [j for j in store.jobs.jobs.values() if j.status == DONE]
        latest = max(finished, key=lambda j: j.finished_at or 0, default=None)

        return {
            "institution": {
                "events": len(store.institution.problem.events),
                "resources": len(store.institution.problem.resources),
                "teaching_atoms": store.institution.teaching_atoms(),
                "constraints_on_file": len(store.institution.constraints),
            },
            "window": {
                "open": store.window_open,
                "expected": len(store.teachers()),
                "received": len(store.submitted_by),
            },
            "last_solve": latest.public() if latest else None,
            "jobs_run": len(store.jobs.jobs),
        }

    return app