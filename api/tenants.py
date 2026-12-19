"""
Many institutions on one server (Phase 11).

Until now the API served exactly one institution, handed to it at construction.
Registration breaks that: an admin signs up, creates their school, and teachers
and students then join THAT school rather than whichever one the process
happened to boot with.

WHY A JOIN CODE AND NOT A NAME. Two schools can both be called "St Mary's", and
a name a user types is a name a user can mistype. The code is generated, short
enough to read down a phone, and unambiguous. It is also the thing the admin
passes to staff, which is exactly the Google Classroom model and needs no
explaining to anyone who has used it.

WHY THE CODE LIVES IN THE TOKEN. `Principal.tenant` is a signed claim. Every
route resolves the institution from the caller's own token and never from a
request field, so there is no parameter to tamper with -- the same reasoning
that makes the timetable filter safe, applied one level up. A teacher holding a
valid token for school A cannot name school B, because naming is not something
the request gets to do.

WHAT IS NOT HERE: durability. Render's free web service has an ephemeral
filesystem and spins down after fifteen idle minutes, taking everything in this
registry with it. That is a deliberate, documented choice rather than an
oversight -- see the README. Moving to a real store means replacing UserStore's
backing dict and this registry, and nothing else.
"""

from __future__ import annotations

import re
import secrets
import string
from dataclasses import dataclass, field

from api.auth import AuthError, Principal, UserStore
from api.jobs import JobStore
from core.schema import InstitutionInstance

# No vowels and no 0/O/1/I/L: a code is read aloud and typed by hand, so the
# pairs people reliably confuse are left out rather than hoped about. It also
# cannot accidentally spell a word.
_ALPHABET = "23456789BCDFGHJKMNPQRSTVWXYZ"
CODE_LENGTH = 6
_CODE_RE = re.compile(rf"^[{_ALPHABET}]{{{CODE_LENGTH}}}$")


def normalise_code(raw: str) -> str:
    """
    Accept what a human would type and reject what cannot be a code.

    Lowercase, stray spaces and hyphens are forgiven because they are typing,
    not intent. A character outside the alphabet is not forgiven: silently
    mapping O to 0 would let two different codes name the same institution.
    """
    cleaned = re.sub(r"[\s\-]", "", str(raw)).upper()
    if not _CODE_RE.match(cleaned):
        raise AuthError("that join code is not valid", status_code=404)
    return cleaned


@dataclass
class Tenant:
    """One institution, with everyone and everything belonging to it."""

    code: str
    institution: InstitutionInstance
    users: UserStore
    window_open: bool = True
    submitted_by: set[str] = field(default_factory=set)
    published: dict | None = None
    jobs: JobStore = field(default_factory=JobStore)

    # What teachers said they teach when they registered, for the admin to act
    # on. Not an assignment: see the note in api/main.py's join handler.
    declared_subjects: dict[str, list[str]] = field(default_factory=dict)

    def teachers(self) -> list[str]:
        """
        Whoever is expected to submit availability.

        Read from the role SET, so a dean who also teaches is counted once and
        is counted -- the case a single `role` field would have lost.
        """
        return sorted(
            person_id
            for person_id, person in self.institution.people.items()
            if "teacher" in person.roles
        )

    def outstanding(self) -> list[str]:
        return [t for t in self.teachers() if t not in self.submitted_by]


class Registry:
    """The institutions this process knows about, keyed by join code."""

    def __init__(self) -> None:
        self._tenants: dict[str, Tenant] = {}

    def __len__(self) -> int:
        return len(self._tenants)

    def __contains__(self, code: str) -> bool:
        return code in self._tenants

    def create(
        self,
        institution: InstitutionInstance,
        users: UserStore,
        *,
        code: str | None = None,
    ) -> Tenant:
        """Register a new institution and return it, code and all."""
        if code is None:
            # Retry rather than trust one draw. At six characters from a
            # 28-symbol alphabet a clash is vanishingly unlikely, but "unlikely"
            # silently overwriting a whole school is not a failure mode worth
            # leaving open for the sake of one line.
            for _ in range(32):
                candidate = "".join(secrets.choice(_ALPHABET) for _ in range(CODE_LENGTH))
                if candidate not in self._tenants:
                    code = candidate
                    break
            else:                                     # pragma: no cover - 32 clashes
                raise RuntimeError("could not allocate an unused join code")
        else:
            code = normalise_code(code)
            if code in self._tenants:
                raise AuthError("that join code is already taken", status_code=409)

        tenant = Tenant(code=code, institution=institution, users=users)
        self._tenants[code] = tenant
        return tenant

    def get(self, code: str) -> Tenant:
        """Look up by a code a human typed. Raises if there is no such place."""
        tenant = self._tenants.get(normalise_code(code))
        if tenant is None:
            raise AuthError("no institution has that join code", status_code=404)
        return tenant

    def for_principal(self, principal: Principal) -> Tenant:
        """
        The institution a token belongs to.

        A token whose institution has since gone -- the free instance slept, or
        the process restarted -- is treated as a token to sign in again with,
        not as an error about hosting. From the holder's side those are the
        same event.
        """
        tenant = self._tenants.get(principal.tenant)
        if tenant is None:
            raise AuthError("sign in again")
        return tenant


def person_id_for(name: str, prefix: str, taken) -> str:
    """
    A stable, readable id from a person's name, unique within one institution.

    Two Sharmas registering is ordinary, not an error, so the second becomes
    `t_rajesh_sharma_2` rather than being refused or -- far worse -- quietly
    handed the first one's account.
    """
    base = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")
    if not base:
        base = "person"
    candidate = f"{prefix}{base}"
    if candidate not in taken:
        return candidate
    for n in range(2, 1000):
        numbered = f"{candidate}_{n}"
        if numbered not in taken:
            return numbered
    raise AuthError("too many people with that name", status_code=409)


__all__ = [
    "CODE_LENGTH",
    "Registry",
    "Tenant",
    "normalise_code",
    "person_id_for",
    "string",
]