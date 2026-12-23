"""
Authentication and role checks (Phase 8).

WHY ROLES ARE A SET IN THE TOKEN, not a string. The core model has said since
Phase 1 that a person may hold several roles at once: a dean who also teaches
submits availability like any teacher *and* opens the window; a student who is
a lab assistant is scheduled like staff but submits nothing. A single `role`
claim cannot express either, and the usual workaround — two accounts for one
human — breaks the resource model, because the two accounts would not clash
with each other and the dean would end up double-booked against himself.

So the token carries `roles` as a list, and every route states which roles may
reach it. `require_roles("admin")` is satisfied by `{admin, teacher}`.

WHY PBKDF2 AND NOT BCRYPT. Decided in Session 3 and still right: bcrypt is a C
extension and `passlib` imports `crypt`, removed in Python 3.13. `hashlib.
pbkdf2_hmac` is in the standard library, needs no toolchain on a locked-down
Windows machine, and at 600,000 iterations is what OWASP currently recommends
for PBKDF2-HMAC-SHA256. The salt is per-user and stored with the hash.

WHAT THIS IS NOT. A demo deployment with a pre-seeded institution does not need
password reset, email verification, refresh-token rotation or session
revocation, and pretending otherwise would be security theatre in a portfolio
project. What it does need is to be *correct about the thing it claims*: that a
teacher's token cannot reach an admin route. That claim is tested.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time
from dataclasses import dataclass, field

import jwt

ALGORITHM = "HS256"
TOKEN_TTL_SECONDS = 8 * 60 * 60        # a working day
PBKDF2_ITERATIONS = 600_000            # OWASP guidance for PBKDF2-HMAC-SHA256
# A deliberate cost: 600,000 iterations is ~100 ms per hash, which is the whole
# point against an offline attacker -- and also means a test that seeds six
# accounts pays 0.7 s before touching a route. Measured: the API tests spent
# essentially all of their runtime here and none of it in annealing. So the
# count is a PARAMETER whose default is the safe value, lowered only by tests.
# The stored hash is self-describing, so a password hashed at 600,000 still
# verifies when the store default differs -- the property that makes varying it
# safe, and the reason the parameters were stored alongside the digest.
MIN_SECRET_BYTES = 32                  # PyJWT warns below this for SHA256


class AuthError(Exception):
    """A credential or token problem. Carries an HTTP status so routes stay thin."""

    def __init__(self, detail: str, status_code: int = 401) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


def load_secret() -> str:
    """
    The signing key, from the environment, refusing anything too short.

    PyJWT emits InsecureKeyLengthWarning below 32 bytes rather than failing, and
    a warning in a log nobody reads is not a control. A short key on a public
    deployment means anyone can mint an admin token, so this raises instead.

    In development, with no key set, a random one is generated per process: the
    app starts, and every token becomes invalid on restart — which is annoying
    in exactly the way that prompts someone to set the variable, and is far
    safer than shipping a default secret that ends up in production.
    """
    secret = os.environ.get("JWT_SECRET", "")
    if not secret:
        return secrets.token_urlsafe(MIN_SECRET_BYTES)
    if len(secret.encode("utf-8")) < MIN_SECRET_BYTES:
        raise AuthError(
            f"JWT_SECRET is {len(secret.encode('utf-8'))} bytes; at least "
            f"{MIN_SECRET_BYTES} are needed for HS256. On the host, use its own "
            "\"generate\" button for the variable. Locally, write one straight "
            "into the git-ignored .env without displaying it:\n"
            "  python -c \"import secrets,pathlib; "
            "pathlib.Path('.env').open('a').write("
            "f'JWT_SECRET={secrets.token_urlsafe(32)}\\n')\"",
            status_code=500,
        )
    return secret


# --------------------------------------------------------------------------
# passwords
# --------------------------------------------------------------------------


def hash_password(
    password: str,
    *,
    salt: bytes | None = None,
    iterations: int = PBKDF2_ITERATIONS,
) -> str:
    """
    Hash a password into a self-describing string: algorithm, cost, salt, hash.

    Storing the parameters alongside the hash is what makes the cost raisable
    later without invalidating every existing password — a hash written at
    600,000 iterations still verifies after the constant is raised, and can be
    re-hashed on next login. Storing only the digest would freeze the cost
    forever.
    """
    if not password:
        raise AuthError("password must not be empty", status_code=400)
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, iterations
    )
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """
    Check a password against a stored hash, in constant time.

    `hmac.compare_digest` rather than `==` because a short-circuiting comparison
    leaks how many leading bytes matched, and that is enough to reconstruct a
    digest one byte at a time. The cost of getting this wrong is invisible in
    testing and total in production.

    A malformed stored value returns False rather than raising: a corrupt row
    should fail the login, not the request.
    """
    try:
        algorithm, iterations, salt_hex, digest_hex = stored.split("$")
        if algorithm != "pbkdf2_sha256":
            return False
        expected = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            int(iterations),
        )
        return hmac.compare_digest(expected, bytes.fromhex(digest_hex))
    except (ValueError, AttributeError):
        return False


# --------------------------------------------------------------------------
# tokens
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Principal:
    """
    Who the caller is, as proven by their token.

    `tenant` is the institution they belong to, and it is carried IN THE SIGNED
    TOKEN rather than taken from a request field. That is the whole security
    boundary of a multi-institution server: if the code arrived as a parameter,
    a teacher at one school could pass another school's code and read a week
    they have no business seeing. Signed, it cannot be changed by the caller.
    """

    person_id: str
    name: str
    roles: frozenset[str]
    tenant: str

    def has_role(self, *roles: str) -> bool:
        return bool(self.roles & set(roles))


def issue_token(
    person_id: str,
    name: str,
    roles: frozenset[str] | set[str],
    secret: str,
    *,
    tenant: str,
    ttl_seconds: int = TOKEN_TTL_SECONDS,
    now: float | None = None,
) -> str:
    """
    Mint a token carrying the person's id, display name, FULL role set and
    institution.

    `tenant` is a REQUIRED keyword with no default on purpose. A default would
    mean every forgotten call site silently minted a token for some fallback
    institution, and this project has already shipped five bugs where a missing
    adapter returned a plausible wrong answer instead of failing. Here the wrong
    answer would be cross-institution data access, so it fails loudly instead.

    `now` is injectable so expiry can be tested without sleeping — a test that
    waits eight hours is a test nobody runs.
    """
    if not tenant:
        raise ValueError("a token must name the institution it is for")
    issued = int(now if now is not None else time.time())
    payload = {
        "sub": person_id,
        "name": name,
        "roles": sorted(roles),
        "tenant": tenant,
        "iat": issued,
        "exp": issued + ttl_seconds,
    }
    return jwt.encode(payload, secret, algorithm=ALGORITHM)


def read_token(token: str, secret: str, *, now: float | None = None) -> Principal:
    """
    Verify a token and return the principal, or raise.

    Every failure mode is collapsed to the same 401 with a deliberately vague
    message. Distinguishing "expired" from "bad signature" from "not a token"
    tells an attacker which of those to work on; the user only ever needs to
    know they must sign in again.
    """
    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=[ALGORITHM],
            options={"require": ["sub", "exp", "tenant"]},
            **({} if now is None else {"leeway": 0}),
        )
    except jwt.InvalidTokenError as exc:
        raise AuthError("sign in again") from exc

    # Expiry is re-checked against an injectable clock, because PyJWT uses the
    # real one and tests must not sleep.
    if now is not None and payload.get("exp", 0) <= int(now):
        raise AuthError("sign in again")

    roles = payload.get("roles") or []
    if not isinstance(roles, list):
        raise AuthError("sign in again")

    tenant = payload.get("tenant")
    if not isinstance(tenant, str) or not tenant:
        raise AuthError("sign in again")

    return Principal(
        person_id=str(payload["sub"]),
        name=str(payload.get("name", payload["sub"])),
        roles=frozenset(str(r) for r in roles),
        tenant=tenant,
    )


# --------------------------------------------------------------------------
# the user store
# --------------------------------------------------------------------------


@dataclass
class Account:
    person_id: str
    name: str
    roles: frozenset[str]
    password_hash: str


@dataclass
class UserStore:
    """
    In-memory accounts, seeded from an institution.

    Deliberately not a database. The deployed demo is a pre-seeded institution
    that resets on restart, and a Postgres instance would add an expiring free
    tier, a migration story and a connection string to leak, in exchange for
    persistence nobody wants here. The interface is narrow enough that swapping
    it for a real store later touches this file and nothing else.
    """

    accounts: dict[str, Account] = field(default_factory=dict)
    # Lowered ONLY by tests. api/main.py never passes it, so a deployment always
    # gets the OWASP figure.
    iterations: int = PBKDF2_ITERATIONS

    def add(self, person_id: str, name: str, roles, password: str) -> Account:
        account = Account(
            person_id=person_id,
            name=name,
            roles=frozenset(roles),
            password_hash=hash_password(password, iterations=self.iterations),
        )
        self.accounts[person_id] = account
        return account

    def authenticate(self, person_id: str, password: str) -> Account:
        """
        Check a login, taking the same time whether or not the user exists.

        An unknown id must not return faster than a wrong password, or the
        response time enumerates who has an account. So a dummy verification
        runs on the miss path, against a hash computed once at import.
        """
        account = self.accounts.get(person_id)
        if account is None:
            # The dummy burns the SAME cost this store uses, not a fixed one. A
            # store at 1,000 iterations checked against a 600,000-iteration dummy
            # would make a miss slower than a hit and invert the very leak this
            # is here to close.
            verify_password(password, self._dummy())
            raise AuthError("that id and password do not match")
        if not verify_password(password, account.password_hash):
            raise AuthError("that id and password do not match")
        return account

    def _dummy(self) -> str:
        return _dummy_hash(self.iterations)


# One real hash per cost setting, so a missing user burns the same time as a wrong
# password. Cached rather than recomputed, because paying it per failed login
# would turn the defence into a denial-of-service lever.
_DUMMY_HASHES: dict[int, str] = {}


def _dummy_hash(iterations: int) -> str:
    if iterations not in _DUMMY_HASHES:
        _DUMMY_HASHES[iterations] = hash_password(
            "not-a-real-password", iterations=iterations
        )
    return _DUMMY_HASHES[iterations]