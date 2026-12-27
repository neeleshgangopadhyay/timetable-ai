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
from api.jobs import DONE
from api.tenants import Registry, Tenant, person_id_for
from core.constraints import RelaxableConstraint, problem_with
from core.intervals import describe_atoms
from solver.mus import FeasibilityOracle, quickxplain
from core.schema import InstitutionInstance, SchemaError, add_person, parse_institution
from llm.client import ChatClient
from llm.explain import explain_conflict
from llm.setup import draft_institution
from llm.parse import merge_accepted, parse_constraints


# Starlette renamed 422 from UNPROCESSABLE_ENTITY to UNPROCESSABLE_CONTENT and
# deprecated the old name, so referring to either one directly warns on one
# version and breaks on the other. Resolved once here, by asking rather than by
# pinning a version: the number is the contract, the spelling is not.
# Written as an if, not nested getattr: a default argument is evaluated EAGERLY,
# so `getattr(s, "NEW", getattr(s, "OLD", 422))` reads the deprecated name on
# every single import and warns even when the new one exists. The first attempt
# here did exactly that and the warning survived the "fix".
if hasattr(status, "HTTP_422_UNPROCESSABLE_CONTENT"):
    UNPROCESSABLE = status.HTTP_422_UNPROCESSABLE_CONTENT
else:                                               # pragma: no cover - old Starlette
    UNPROCESSABLE = 422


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

    Since Phase 11 the institutions live in `registry` rather than here, because
    an admin now creates one by registering rather than the process booting with
    one. What is left on AppState is genuinely process-wide: the signing secret,
    the model client, and how expensive a password hash should be.
    """

    secret: str
    client: ChatClient | None = None
    registry: Registry = field(default_factory=Registry)

    # Only tests lower this. The production default lives in api.auth and is
    # guarded by its own test; passing None here means "use that default", so
    # there is exactly one place the real figure is written down.
    password_iterations: int | None = None

    # /setup/draft is unauthenticated by necessity -- it runs before anyone has
    # an account -- so the abuse budget is counted rather than guarded by a
    # login that could not exist yet. Only model calls are at stake; the form
    # reaches the same schema with no limit.
    drafts_remaining: int = 40

    def new_user_store(self) -> UserStore:
        if self.password_iterations is None:
            return UserStore()
        return UserStore(iterations=self.password_iterations)


# --------------------------------------------------------------------------
# request and response bodies
# --------------------------------------------------------------------------


class LoginRequest(BaseModel):
    # The join code is part of signing in, not an extra. Person ids are unique
    # within an institution, not across the server: two schools can each have a
    # t_rajesh_sharma, so the id alone no longer identifies anybody.
    code: str = Field(min_length=1, max_length=16)
    person_id: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    # THE JOIN CODE, which only RegisterResponse used to carry. Signing in
    # returned everything about the person and nothing about the institution,
    # so the page rendered "at join code" followed by an empty element -- which
    # reads as broken rather than missing. Found on the live site by signing in
    # instead of registering.
    #
    # Returning it gives nothing away: the caller has just typed this code and
    # proved a password against it, and it is already a signed claim in the
    # token being handed back.
    code: str
    person_id: str
    name: str
    roles: list[str]


class ConstraintRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class WindowRequest(BaseModel):
    open: bool


MIN_PASSWORD = 8


class RegisterAdminRequest(BaseModel):
    """An admin signing up creates the institution in the same act."""

    name: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=MIN_PASSWORD, max_length=256)
    title: str = Field(default="principal")
    # A principal who also teaches is ONE account holding both capabilities, not
    # two logins. Two accounts would not clash with each other, so she could be
    # booked into a lecture and a meeting in the same period.
    teaches: bool = False
    institution: dict


class DraftRequest(BaseModel):
    text: str = Field(min_length=10, max_length=4000)


class JoinRequest(BaseModel):
    """A teacher or student joining an institution that already exists."""

    code: str = Field(min_length=1, max_length=16)
    name: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=MIN_PASSWORD, max_length=256)
    subjects: list[str] = Field(default_factory=list)
    group: str | None = None


class RegisterResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    code: str
    person_id: str
    name: str
    roles: list[str]


# The titles an institution uses, and the permission each carries. The title is
# what people are called; "admin" is what they are allowed to do. Keeping them
# separate is why a principal who also teaches is one account with both
# capabilities rather than two accounts that cannot clash with each other.
ADMIN_TITLES = frozenset({"principal", "dean", "student_welfare", "registrar"})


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

    def tenant_of(
        request: Request, principal: Principal = Depends(current)
    ) -> Tenant:
        """
        The institution the caller belongs to, read from their SIGNED token.

        Never from a path, query or body field. That is the entire isolation
        boundary of a multi-institution server: if the code arrived as a
        parameter, a teacher holding a perfectly valid token for one school
        could name another and read a week they have no business seeing. The
        same argument as the timetable filter, one level up -- authorisation
        that relies on a handler remembering to compare two values is
        authorisation that will eventually forget.
        """
        try:
            return request.app.state.store.registry.for_principal(principal)
        except AuthError as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail=exc.detail,
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc

    # --------------------------------------------------------- AI setup

    @app.post("/setup/draft")
    def setup_draft(body: DraftRequest, request: Request) -> dict:
        """
        An institution described in English, drafted into a reviewable schema.

        CREATES NOTHING. It returns a structure for a human to correct, which
        they then post to /register/admin themselves. A model inventing a school
        and having it silently created would be the worst failure this project
        could have -- every timetable afterwards would rest on fiction nobody
        checked -- so drafting and creating are deliberately two acts with a
        person in between.

        UNAUTHENTICATED, because it runs BEFORE an admin has an account: there
        is no token to hold yet. The only cost of abuse is model calls, so there
        is a per-process cap rather than a login requirement that would make the
        feature impossible to reach.
        """
        store: AppState = request.app.state.store

        if store.client is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=("no language model is configured, so a description cannot "
                        "be read. Build the institution with the form instead -- "
                        "it reaches exactly the same schema."),
            )

        if store.drafts_remaining <= 0:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=("this server has drafted as many institutions as it will "
                        "until it restarts. Use the form, which has no limit."),
            )
        store.drafts_remaining -= 1

        draft = draft_institution(body.text, store.client)
        return {
            "usable": draft.usable,
            "institution": draft.institution,
            "summary": draft.summary,
            # Everything the model filled in that the description did not say.
            # This is where a review should start, so it is not buried.
            "assumptions": draft.assumptions,
            "placeholders": draft.placeholders,
            "warnings": draft.warnings,
            "errors": draft.errors,
            # What the model actually said, when it could not be used. The first
            # version reported "could not be read as JSON" and showed nothing,
            # so there was no way to tell a truncated reply from a refusal from
            # prose -- three different problems with three different fixes.
            "raw_reply": (
                (draft.reply.text or "")[:1200] if draft.reply and draft.errors else ""
            ),
            "tokens": (
                {"prompt": draft.reply.prompt_tokens,
                 "completion": draft.reply.completion_tokens}
                if draft.reply else None
            ),
            "next": (
                "Check every row, fix what is wrong, then POST it as the "
                "'institution' field of /register/admin."
                if draft.usable else
                "This draft cannot be created as it stands. Fix the errors, or "
                "use the form."
            ),
            "drafts_remaining": store.drafts_remaining,
        }

    # -------------------------------------------------------- registration

    @app.post("/register/admin", response_model=RegisterResponse,
              status_code=status.HTTP_201_CREATED)
    def register_admin(body: RegisterAdminRequest, request: Request) -> RegisterResponse:
        """
        Create an institution and the account that runs it, in one step.

        Registering and setting up are the same act for an admin: an institution
        with nobody able to administer it is useless, and an admin account
        attached to no institution has nothing to administer.
        """
        store: AppState = request.app.state.store

        title = body.title.strip().lower().replace(" ", "_")
        if title not in ADMIN_TITLES:
            raise HTTPException(
                status_code=UNPROCESSABLE,
                detail=(f"an administrator's title must be one of: "
                        f"{', '.join(sorted(ADMIN_TITLES))}"),
            )

        payload = dict(body.institution)
        # The registering admin is a real person in the institution, not a
        # separate login bolted on beside it. Their id has to exist in the
        # schema or nothing can be scheduled against them, and a principal who
        # also teaches must be ONE resource -- two accounts would not clash with
        # each other, so she could be booked into a lecture and a meeting at once.
        people = list(payload.get("people") or [])
        person_id = person_id_for(body.name, "p_", {p.get("id") for p in people})
        roles = sorted({title, "admin"} | ({"teacher"} if body.teaches else set()))
        people.append({"id": person_id, "name": body.name, "roles": roles})
        payload["people"] = people

        try:
            institution = parse_institution(payload)
        except SchemaError as exc:
            raise HTTPException(
                status_code=UNPROCESSABLE,
                detail=f"that institution could not be read: {exc}",
            ) from exc

        users = store.new_user_store()
        users.add(person_id, body.name, set(roles), body.password)
        tenant = store.registry.create(institution, users)

        return RegisterResponse(
            access_token=issue_token(
                person_id, body.name, set(roles), store.secret, tenant=tenant.code
            ),
            code=tenant.code,
            person_id=person_id,
            name=body.name,
            roles=roles,
        )

    def _join(body: JoinRequest, request: Request, roles: set[str]) -> RegisterResponse:
        """Shared by the teacher and student paths; they differ only in roles."""
        store: AppState = request.app.state.store
        try:
            tenant = store.registry.get(body.code)
        except AuthError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

        # CLAIMING AN EXISTING PERSON, not blindly creating a new one.
        #
        # The admin sets the institution up by listing their staff, so by the
        # time Rajesh Sharma registers he is usually ALREADY in it, with subjects
        # assigned to him. Creating a second Rajesh Sharma was the first version
        # of this and it was wrong in three ways at once: his new account had no
        # lessons, the real Rajesh still had no login, and -- worst -- his name
        # became ambiguous, so the English parser could no longer tell which of
        # them a request was about and refused every sentence naming him. An
        # end-to-end run found that; no unit test would have, because each half
        # worked.
        #
        # So: a name matching exactly one unclaimed person in the institution
        # claims that person, keeping their id, their roles and their timetable.
        existing = [
            person_id
            for person_id, person in tenant.institution.people.items()
            if person.name.strip().lower() == body.name.strip().lower()
            and person_id not in tenant.users.accounts
        ]

        if len(existing) == 1:
            claimed = existing[0]
            person = tenant.institution.people[claimed]
            # Their roles come from the institution, not from which route they
            # used: an admin who listed somebody as a dean does not have that
            # overwritten because they signed up through the teacher form.
            tenant.users.add(claimed, person.name, set(person.roles), body.password)
            if body.subjects:
                tenant.declared_subjects[claimed] = [
                    str(x).strip() for x in body.subjects if str(x).strip()
                ][:20]
            return RegisterResponse(
                access_token=issue_token(
                    claimed, person.name, set(person.roles), store.secret,
                    tenant=tenant.code,
                ),
                code=tenant.code,
                person_id=claimed,
                name=person.name,
                roles=sorted(person.roles),
            )

        if len(existing) > 1:
            # Two unclaimed people of the same name is a problem only a human can
            # settle, and guessing would hand somebody another person's timetable.
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(f"{tenant.institution.name} lists more than one unclaimed "
                        f"{body.name!r}. Ask an administrator which account is "
                        "yours rather than risk being given somebody else's."),
            )

        # Nobody of that name is listed, so this is a genuinely new person.
        prefix = "t_" if "teacher" in roles else "s_"
        person_id = person_id_for(
            body.name, prefix, set(tenant.institution.people) | set(tenant.users.accounts)
        )

        # A class may be named either way round: students know "Class 9A", the
        # schema knows "g9". Matching both spares the registrant from having to
        # learn an internal id.
        group_id = None
        if body.group:
            groups = tenant.institution.groups
            group_id = next(
                (g for g, info in groups.items() if body.group in (g, info.name)), None
            )
            if group_id is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=(f"{tenant.institution.name} has no class called "
                            f"{body.group!r}. It has: "
                            f"{', '.join(sorted(g.name for g in groups.values()))}"),
                )
        elif "student" in roles:
            raise HTTPException(
                status_code=UNPROCESSABLE,
                detail=("a student must say which class they are in, or there is "
                        "no week to show them"),
            )

        try:
            add_person(
                tenant.institution, person_id, body.name, roles, group_id=group_id
            )
        except SchemaError as exc:
            raise HTTPException(
                status_code=UNPROCESSABLE, detail=str(exc)
            ) from exc

        tenant.users.add(person_id, body.name, roles, body.password)

        # What a teacher says they teach is a NOTE FOR THE ADMIN, not an
        # assignment. How many sessions a subject gets, for which class and how
        # long each runs, is the admin's decision; it cannot be inferred from a
        # teacher naming a subject, and inventing activities from it would put
        # lessons on a timetable that nobody approved.
        if body.subjects:
            tenant.declared_subjects[person_id] = [
                str(x).strip() for x in body.subjects if str(x).strip()
            ][:20]
        return RegisterResponse(
            access_token=issue_token(
                person_id, body.name, roles, store.secret, tenant=tenant.code
            ),
            code=tenant.code,
            person_id=person_id,
            name=body.name,
            roles=sorted(roles),
        )

    @app.post("/register/teacher", response_model=RegisterResponse,
              status_code=status.HTTP_201_CREATED)
    def register_teacher(body: JoinRequest, request: Request) -> RegisterResponse:
        return _join(body, request, {"teacher"})

    @app.post("/register/student", response_model=RegisterResponse,
              status_code=status.HTTP_201_CREATED)
    def register_student(body: JoinRequest, request: Request) -> RegisterResponse:
        return _join(body, request, {"student"})

    # ---------------------------------------------------------------- auth

    @app.post("/auth/login", response_model=TokenResponse)
    def login(body: LoginRequest, request: Request) -> TokenResponse:
        store: AppState = request.app.state.store

        # An unknown join code and a wrong password are reported identically,
        # for the same reason a wrong password and an unknown person are: which
        # institutions exist on this server is not a fact worth handing out, and
        # distinguishing the two would let someone enumerate codes.
        try:
            tenant = store.registry.get(body.code)
            account = tenant.users.authenticate(body.person_id, body.password)
        except AuthError:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="those sign-in details do not match",
                headers={"WWW-Authenticate": "Bearer"},
            ) from None

        return TokenResponse(
            access_token=issue_token(
                account.person_id, account.name, account.roles, store.secret,
                tenant=tenant.code,
            ),
            code=tenant.code,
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
    def institution(
        tenant: Tenant = Depends(tenant_of),
        principal: Principal = Depends(current),
    ) -> dict:
        """The shape of the week. Everyone needs it; nobody needs the roster."""
        inst: InstitutionInstance = tenant.institution
        return {
            "name": inst.name,
            "kind": inst.kind,
            "days": [
                {
                    "name": d.name,
                    "periods": d.periods,
                    # The clock time each period starts at, so a timetable can be
                    # drawn as a GRID. Without these a page can only label the
                    # rows it has lessons for, and an empty period -- which is
                    # most of a week -- has no time to show. Derived from the
                    # same period_starts the constraint descriptions use, so a
                    # free slot and a booked one are labelled identically.
                    "starts": [
                        inst.problem.grid.clock_time(atom)
                        for atom in inst.period_starts[index]
                    ],
                }
                for index, d in enumerate(inst.days)
            ],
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
    def window(
        tenant: Tenant = Depends(tenant_of),
        principal: Principal = Depends(current),
    ) -> dict:
        """
        Who has answered and who has not.

        The outstanding list is only shown to an admin: it is a roster of
        colleagues who have not done a task yet, which is management information
        rather than something every teacher should read about every other.
        """
        body = {
            "open": tenant.window_open,
            "submitted": principal.person_id in tenant.submitted_by,
            "expected": len(tenant.teachers()),
            "received": len(tenant.submitted_by),
        }
        if principal.has_role("admin"):
            body["outstanding"] = tenant.outstanding()
        return body

    @app.post("/window")
    def set_window(
        body: WindowRequest,
        request: Request,
        principal: Principal = Depends(requires("admin")),
        tenant: Tenant = Depends(tenant_of),
    ) -> dict:
        tenant.window_open = body.open
        # THE SAME SHAPE AS GET /window, deliberately. This used to omit
        # "expected", and the page renders `${win.expected || 0}` -- so closing
        # the window turned "2 of 2 submitted" into "2 of 0 submitted". A
        # missing field became a confident zero rather than a blank.
        #
        # Two responses describing one thing, one of them short a field: the
        # same shape as TokenResponse omitting the join code.
        return {
            "open": tenant.window_open,
            "expected": len(tenant.teachers()),
            "received": len(tenant.submitted_by),
            "outstanding": tenant.outstanding(),
        }

    # ------------------------------------------------------- the constraints

    @app.post("/constraints")
    def submit_constraint(
        body: ConstraintRequest,
        request: Request,
        principal: Principal = Depends(requires("teacher")),
        tenant: Tenant = Depends(tenant_of),
    ) -> dict:
        """
        English in, a verified constraint out -- or a reason why not.

        The five checks live in llm/parse.py and are not repeated here. What this
        route adds is the window test and the ATTRIBUTION test below.
        """
        store: AppState = request.app.state.store
        if not tenant.window_open:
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

        # THE SENDER'S OWN NAME, taken from the signed token and never from the
        # message. Without it "I cannot teach Wednesday afternoons" -- which is
        # how a teacher actually writes their own availability -- was refused,
        # because the parser requires a name copied from the message and there is
        # no name in that sentence.
        #
        # This hands the model exactly ONE name: the sender's, which they have
        # already proved they own. The roster stays withheld, so the model still
        # cannot disambiguate a colleague's name on its own.
        me = tenant.institution.people.get(principal.person_id)
        outcome = parse_constraints(
            body.text,
            tenant.institution,
            store.client,
            id_prefix=f"req-{principal.person_id}",
            speaker=me.name if me else None,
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
            tenant.institution.constraints = list(
                merge_accepted(tenant.institution, outcome)
            )
            tenant.submitted_by.add(principal.person_id)

        return {
            "fell_back": outcome.fell_back,
            "fallback_reason": outcome.fallback_reason,
            # What the SENDER should do, when there is anything useful to say.
            # "Nothing was understood from that." was the page's answer to "I
            # cannot teach on Friday" in a Monday-to-Wednesday school: the
            # sentence was understood, the Friday does not exist, and only the
            # server knew that.
            "guidance": outcome.guidance,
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
        request: Request,
        principal: Principal = Depends(requires("admin")),
        tenant: Tenant = Depends(tenant_of),
    ) -> dict:
        inst: InstitutionInstance = tenant.institution
        return {
            "constraints": [
                {
                    "id": c.id,
                    "person_id": c.course_id,
                    "description": c.description,
                    # An admin looking at this list could not tell a refusal
                    # from a preference, which matters most when deciding what
                    # to relax: a preference is already free to break.
                    "strength": c.strength,
                    "binding": c.is_hard,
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
        request: Request,
        principal: Principal = Depends(requires("admin")),
        tenant: Tenant = Depends(tenant_of),
    ) -> dict:
        """
        Start a solve and return where to watch it.

        202, not 200: the work has been accepted, not completed. The window must
        be closed first -- see the module docstring.
        """
        if tenant.window_open:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"the availability window is still open and "
                    f"{len(tenant.outstanding())} of {len(tenant.teachers())} "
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
            tenant.institution,
            problem=problem_with(
                tenant.institution,
                tenant.institution.constraints,
                frozenset(c.id for c in tenant.institution.constraints),
            ),
        )
        try:
            job = tenant.jobs.submit(effective)
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)
            ) from exc

        return {"job_id": job.id, "poll": f"/solve/{job.id}"}

    @app.get("/solve/{job_id}")
    def poll(
        job_id: str,
        request: Request,
        principal: Principal = Depends(current),
        tenant: Tenant = Depends(tenant_of),
    ) -> dict:
        job = tenant.jobs.get(job_id)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="no such job; it may have finished long enough ago to be forgotten",
            )
        body = job.public()

        # Publishing on completion rather than requiring a second call: the admin
        # polled until done, and a separate "publish" step that can be forgotten
        # is a step that will be.
        if job.status == DONE and not job.hard_violations and tenant.published is None:
            tenant.published = dict(job.assignment)
        return body

    # -------------------------------------------------------- the timetable

    @app.get("/timetable")
    def timetable(
        tenant: Tenant = Depends(tenant_of),
        principal: Principal = Depends(current),
    ) -> dict:
        """
        The caller's own timetable, and nobody else's.

        Filtered by the `sub` claim of their token -- there is no person
        parameter to pass. An admin sees everything, which is the one case where
        a wider view is the job rather than a leak.
        """
        if tenant.published is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="no timetable has been generated yet",
            )

        inst = tenant.institution
        grid = inst.problem.grid
        day_names = [d.name for d in inst.days]

        if principal.has_role("admin"):
            visible = sorted(tenant.published)
        else:
            visible = [
                e for e in inst.events_for(principal.person_id) if e in tenant.published
            ]

        rows = []
        for event_id in visible:
            placement = tenant.published[event_id]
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
                    # WHO THE LESSON IS FOR. On an administrator's whole-week
                    # view every cell read "Mathematics / Room 2 / Anita Desai"
                    # with no way to tell Class 6's maths from Class 7's. For a
                    # teacher or a student the class is implicit; for the person
                    # looking at the whole school it is the point.
                    "group": (
                        inst.groups[activity.group_id].name
                        if activity and activity.group_id in inst.groups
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

    @app.get("/diagnose")
    def diagnose(
        request: Request,
        principal: Principal = Depends(requires("admin")),
        tenant: Tenant = Depends(tenant_of),
    ) -> dict:
        """
        Why a week cannot be built, named as requests a human can renegotiate.

        THE ORDER HERE IS THE ARCHITECTURE. QuickXplain runs FIRST and alone,
        against a real feasibility oracle, and what it returns is the ground
        truth: a minimal set of requests such that dropping any single one makes
        the week solvable again. Only then is a model asked to put that into
        prose -- and its answer is checked against the core it was given, with
        anything it invented stripped out and reported.

        So the model cannot be the reason an answer is wrong. With no model
        configured, unreachable, or returning nonsense, the deterministic
        explanation is returned instead and `fell_back` says so. The user always
        gets a true answer; the model only ever makes it a more useful one.

        Admin-only, because a minimal conflict is a list of named colleagues'
        requests. Which of Mr Sharma's Fridays collide with Mrs Iyer's is
        management information, not something every teacher should read about
        every other.
        """
        instance = tenant.institution
        constraints = list(instance.constraints)

        if not constraints:
            # Nothing relaxable means nothing to give back. Saying "infeasible"
            # here would be true and useless: the honest answer is that the
            # institution is over-subscribed, which is a different conversation.
            return {
                "status": "structural",
                "diagnosis": (
                    "No relaxable requests have been made, so if the week cannot "
                    "be built it is not because of anybody's availability. There "
                    "are more sessions than the week, the rooms or the staff can "
                    "hold."
                ),
                "core": [],
                "proposals": [],
                # The same keys on every path. A caller that has to ask which
                # shape it got is a caller that will one day forget to.
                "oracle_calls": 0,
                "cache_hits": 0,
                "seconds": 0.0,
                "model_used": False,
                "fell_back": True,
                "fallback_reason": "no relaxable constraints to analyse",
                "invented_and_discarded": [],
                "faithful": True,
            }

        oracle = FeasibilityOracle(instance, constraints, time_budget=4.0)
        result = quickxplain(oracle, constraints)

        body: dict = {
            "status": result.status,
            "diagnosis": result.explain(),
            "core": [
                {"id": c.id, "subject": c.course_id, "description": c.description}
                for c in result.core
            ],
            "proposals": [],
            "oracle_calls": result.oracle_calls,
            "cache_hits": result.cache_hits,
            "seconds": round(result.seconds, 3),
            "model_used": False,
            "fell_back": True,
            "fallback_reason": "",
            "invented_and_discarded": [],
            "faithful": True,
        }

        store: AppState = request.app.state.store
        if result.status != "conflict":
            body["fallback_reason"] = f"nothing to advise on: status is {result.status!r}"
            return body
        if store.client is None:
            body["fallback_reason"] = (
                "no model is configured, so this is the deterministic explanation. "
                "It is complete and correct; a model would only make it read better."
            )
            return body

        explanation = explain_conflict(
            result, store.client,
            instance=instance, constraints=constraints, verify=True, time_budget=3.0,
        )
        body.update({
            "diagnosis": explanation.diagnosis,
            "proposals": [
                {
                    "constraint_id": r.constraint_id,
                    "rationale": r.rationale,
                }
                for r in explanation.proposals
            ],
            "model_used": not explanation.fell_back,
            "fell_back": explanation.fell_back,
            "fallback_reason": explanation.fallback_reason,
            # Reported, not hidden. A model that named a constraint which was not
            # in the core invented it, and the caller should see that happened
            # even though the invented part was discarded.
            "invented_and_discarded": list(explanation.hallucinated_ids),
            "faithful": explanation.faithful,
        })
        return body

    @app.get("/metrics")
    def metrics(
        request: Request,
        principal: Principal = Depends(requires("admin")),
        tenant: Tenant = Depends(tenant_of),
    ) -> dict:
        """
        What the solver actually did. Three families, per the project's own
        evaluation plan -- and a stage that did not run says so.
        """
        finished = [j for j in tenant.jobs.jobs.values() if j.status == DONE]
        latest = max(finished, key=lambda j: j.finished_at or 0, default=None)

        return {
            "institution": {
                "events": len(tenant.institution.problem.events),
                "resources": len(tenant.institution.problem.resources),
                "teaching_atoms": tenant.institution.teaching_atoms(),
                "constraints_on_file": len(tenant.institution.constraints),
            },
            "window": {
                "open": tenant.window_open,
                "expected": len(tenant.teachers()),
                "received": len(tenant.submitted_by),
            },
            "last_solve": latest.public() if latest else None,
            "jobs_run": len(tenant.jobs.jobs),
        }

    return app