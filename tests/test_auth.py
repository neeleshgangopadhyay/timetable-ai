"""
Authentication and role checks (Phase 8).

The headline claim this file has to defend is the one from the phase plan:
**a teacher's token cannot reach an admin route.** Everything else here is
supporting work.

Two others worth reading: the token carries the full role SET, so a dean who
teaches is one principal with two roles rather than two accounts (two accounts
would not clash with each other, and the dean would be double-booked against
himself); and a wrong password and an unknown user must be indistinguishable,
or response time enumerates who has an account.
"""

import time

import pytest

jwt = pytest.importorskip("jwt", reason="PyJWT is only needed for the API layer")

from api.auth import (  # noqa: E402
    MIN_SECRET_BYTES,
    PBKDF2_ITERATIONS,
    AuthError,
    Principal,
    UserStore,
    hash_password,
    issue_token,
    load_secret,
    read_token,
    verify_password,
)

TENANT = "TESTSCHOOL-0001"
SECRET = "x" * MIN_SECRET_BYTES


# --- passwords ----------------------------------------------------------------


def test_a_password_verifies_against_its_own_hash():
    stored = hash_password("correct horse battery staple")
    assert verify_password("correct horse battery staple", stored)


def test_a_wrong_password_does_not():
    stored = hash_password("correct horse battery staple")
    assert not verify_password("Correct Horse Battery Staple", stored)
    assert not verify_password("", stored)


def test_the_hash_describes_its_own_parameters():
    """
    Storing the algorithm, cost and salt alongside the digest is what lets the
    iteration count be raised later without invalidating every existing
    password. Storing only the digest would freeze the cost forever.
    """
    algorithm, iterations, salt, digest = hash_password("pw").split("$")
    assert algorithm == "pbkdf2_sha256"
    assert int(iterations) >= 600_000
    assert len(bytes.fromhex(salt)) == 16
    assert len(bytes.fromhex(digest)) == 32


def test_the_same_password_hashes_differently_every_time():
    """Per-user salt: identical passwords must not produce identical rows."""
    assert hash_password("pw") != hash_password("pw")


def test_a_malformed_stored_hash_fails_the_login_rather_than_the_request():
    for broken in ("", "nonsense", "pbkdf2_sha256$600000$zz$zz", "a$b$c$d$e"):
        assert verify_password("pw", broken) is False


def test_an_empty_password_is_refused_at_hash_time():
    with pytest.raises(AuthError):
        hash_password("")


# --- tokens -------------------------------------------------------------------


def test_a_token_round_trips_with_its_full_role_set():
    """
    THE ROLE-SET CLAIM. A dean who teaches is one person with two roles. A
    single `role` string cannot express that, and splitting them into two
    accounts breaks the resource model — the two accounts would not clash with
    each other, so the dean could be booked into a lecture and a meeting at
    once.
    """
    token = issue_token("p2", "A. Nair", {"admin", "teacher"}, SECRET, tenant=TENANT)
    principal = read_token(token, SECRET)

    assert principal.person_id == "p2"
    assert principal.name == "A. Nair"
    assert principal.roles == frozenset({"admin", "teacher"})


def test_a_teacher_token_does_not_satisfy_an_admin_requirement():
    """
    **THE CLAIM THE PHASE EXISTS TO MAKE.** The done-criterion in the plan is
    exactly this sentence: a teacher token cannot reach an admin route.
    """
    teacher = read_token(issue_token("p1", "R. Sharma", {"teacher"}, SECRET, tenant=TENANT), SECRET)
    assert teacher.has_role("teacher")
    assert not teacher.has_role("admin")


def test_a_dual_role_token_satisfies_both_requirements():
    dean = read_token(issue_token("p2", "A. Nair", {"admin", "teacher"}, SECRET, tenant=TENANT), SECRET)
    assert dean.has_role("admin")
    assert dean.has_role("teacher")
    assert dean.has_role("admin", "teacher")


def test_a_student_satisfies_neither():
    student = read_token(issue_token("p3", "K. Das", {"student"}, SECRET, tenant=TENANT), SECRET)
    assert not student.has_role("admin")
    assert not student.has_role("teacher")


def test_a_lab_assistant_keeps_both_of_their_roles():
    """A student who is a lab assistant submits nothing but must be scheduled."""
    principal = read_token(
        issue_token("p3", "K. Das", {"student", "lab_assistant"}, SECRET, tenant=TENANT), SECRET
    )
    assert principal.roles == frozenset({"student", "lab_assistant"})


def test_an_expired_token_is_refused():
    """
    The clock is injected so this does not sleep. A test that waits eight hours
    is a test nobody runs, and an expiry nobody tests is an expiry nobody has.
    """
    issued = time.time()
    token = issue_token("p1", "R. Sharma", {"teacher"}, SECRET, tenant=TENANT, ttl_seconds=60, now=issued)

    assert read_token(token, SECRET, now=issued + 30).person_id == "p1"
    with pytest.raises(AuthError):
        read_token(token, SECRET, now=issued + 61)


def test_a_token_signed_with_another_secret_is_refused():
    token = issue_token("p1", "R. Sharma", {"admin"}, "y" * MIN_SECRET_BYTES, tenant=TENANT)
    with pytest.raises(AuthError):
        read_token(token, SECRET)


def test_a_tampered_token_is_refused():
    """
    Flipping a character in the payload invalidates the signature. Without that
    check anyone could award themselves the admin role by editing base64.
    """
    token = issue_token("p1", "R. Sharma", {"teacher"}, SECRET, tenant=TENANT)
    header, payload, signature = token.split(".")
    tampered = f"{header}.{payload[:-2] + 'AA'}.{signature}"
    with pytest.raises(AuthError):
        read_token(tampered, SECRET)


def test_garbage_is_refused_without_crashing():
    for rubbish in ("", "not.a.token", "a.b", "...."):
        with pytest.raises(AuthError):
            read_token(rubbish, SECRET)


def test_every_token_failure_gives_the_same_message():
    """
    Distinguishing "expired" from "bad signature" from "not a token" tells an
    attacker which to work on. The user only ever needs to know to sign in
    again.
    """
    issued = time.time()
    messages = set()
    for bad in (
        lambda: read_token("rubbish", SECRET),
        lambda: read_token(issue_token("p", "n", {"x"}, "z" * 32, tenant=TENANT), SECRET),
        lambda: read_token(
            issue_token("p", "n", {"x"}, SECRET, tenant=TENANT, ttl_seconds=1, now=issued),
            SECRET,
            now=issued + 10,
        ),
    ):
        with pytest.raises(AuthError) as caught:
            bad()
        messages.add(caught.value.detail)
    assert messages == {"sign in again"}


# --- the signing key ------------------------------------------------------------


def test_a_short_secret_is_refused_rather_than_warned_about():
    """
    PyJWT only warns below 32 bytes, and a warning in a log nobody reads is not
    a control. A short key on a public deployment means anyone can mint an admin
    token, so this has to fail loudly.
    """
    import os

    os.environ["JWT_SECRET"] = "short"
    try:
        with pytest.raises(AuthError) as caught:
            load_secret()
        assert "at least 32" in caught.value.detail
        assert caught.value.status_code == 500
    finally:
        del os.environ["JWT_SECRET"]


def test_a_long_enough_secret_is_used_as_given():
    import os

    os.environ["JWT_SECRET"] = SECRET
    try:
        assert load_secret() == SECRET
    finally:
        del os.environ["JWT_SECRET"]


def test_no_secret_generates_a_random_one_rather_than_a_default():
    """
    A shipped default secret is the single most common way a project like this
    gets compromised. A random per-process key means tokens die on restart,
    which is annoying in exactly the way that prompts someone to set the
    variable.
    """
    import os

    os.environ.pop("JWT_SECRET", None)
    first, second = load_secret(), load_secret()
    assert first != second
    assert len(first) >= MIN_SECRET_BYTES


# --- the user store --------------------------------------------------------------


def test_a_seeded_account_authenticates():
    store = UserStore()
    store.add("p1", "R. Sharma", {"teacher"}, "pw-for-the-demo")
    account = store.authenticate("p1", "pw-for-the-demo")
    assert account.roles == frozenset({"teacher"})


def test_a_wrong_password_and_an_unknown_user_are_indistinguishable():
    """
    Same message, and the miss path runs a real hash so it takes comparable
    time. Otherwise response time enumerates who has an account — and on a
    pre-seeded demo that is the staff list.
    """
    store = UserStore()
    store.add("p1", "R. Sharma", {"teacher"}, "pw-for-the-demo")

    with pytest.raises(AuthError) as wrong:
        store.authenticate("p1", "not-the-password")
    with pytest.raises(AuthError) as missing:
        store.authenticate("p99", "anything")

    assert wrong.value.detail == missing.value.detail


def test_an_authenticated_account_can_be_turned_into_a_token():
    store = UserStore()
    store.add("p2", "A. Nair", {"admin", "teacher"}, "pw-for-the-demo")
    account = store.authenticate("p2", "pw-for-the-demo")

    principal = read_token(
        issue_token(account.person_id, account.name, account.roles, SECRET, tenant=TENANT), SECRET
    )
    assert principal.roles == account.roles


def test_principal_is_immutable():
    """
    A frozen dataclass, so a route handler cannot award itself a role by
    mutating the object it was handed.
    """
    principal = Principal("p1", "R. Sharma", frozenset({"teacher"}), TENANT)
    with pytest.raises(Exception):
        principal.roles = frozenset({"admin"})       # type: ignore[misc]


def test_the_production_default_is_still_the_owasp_figure():
    """
    **THE GUARD ON A TEST-ONLY SHORTCUT.** The iteration count became a parameter
    so the suite could stop paying 100 ms a hash. The danger of every such
    shortcut is that the cheap value quietly becomes the default, and nothing
    fails when it does -- logins keep working, just far easier to crack offline.

    So: the module default, and a store built with no argument, must both be the
    real figure. api/main.py never passes the parameter at all.
    """
    assert PBKDF2_ITERATIONS == 600_000
    assert UserStore().iterations == 600_000

    stored = hash_password("pw")
    assert stored.split("$")[1] == "600000"


def test_a_password_hashed_at_one_cost_verifies_under_another():
    """
    What makes varying the cost safe, and why the parameters live in the stored
    string: raising the count later must not invalidate every existing password.
    """
    cheap = hash_password("pw", iterations=1_000)
    assert verify_password("pw", cheap)
    assert not verify_password("wrong", cheap)
    assert cheap.split("$")[1] == "1000"


def test_a_missing_user_burns_the_same_cost_as_a_wrong_password():
    """
    The dummy hash must track the store's own setting. A cheap store checked
    against an expensive dummy makes a miss SLOWER than a hit, which inverts the
    leak rather than closing it.
    """
    import time

    store = UserStore(iterations=50_000)
    store.add("p1", "R. Sharma", {"teacher"}, "pw-for-the-demo")

    def elapsed(person_id: str) -> float:
        start = time.perf_counter()
        try:
            store.authenticate(person_id, "not-the-password")
        except AuthError:
            pass
        return time.perf_counter() - start

    hit, miss = elapsed("p1"), elapsed("p99")
    assert 0.25 < miss / hit < 4.0, f"hit {hit:.3f}s vs miss {miss:.3f}s"