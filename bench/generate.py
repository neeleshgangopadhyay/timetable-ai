"""
Synthetic CB-CTT instance generator.

Two reasons this exists beyond convenience:

1. The real comp* instances cluster around one size (roughly 30 courses, 150-400
   lectures). They cannot show how the solver scales. A generator sweeps size
   freely, so "legality checks grow roughly linearly in lectures" becomes a
   measured claim rather than an assumption.

2. It writes the actual .ctt text format and we parse it back, which round-trips
   the parser against input it did not author. A parser only ever tested on a
   string literal in its own test file is only tested against itself.

Instances are generated deliberately UNDER-subscribed (see `load_factor`) so a
feasible solution reliably exists. An infeasible instance is a fine thing to
test against, but it should be constructed on purpose, not stumbled into — see
generate_infeasible().
"""

import random
from pathlib import Path


def generate_ctt(
    name: str = "synth",
    num_courses: int = 30,
    num_rooms: int = 6,
    days: int = 5,
    periods_per_day: int = 6,
    num_curricula: int = 14,
    load_factor: float = 0.65,
    unavailability_rate: float = 0.05,
    seed: int = 0,
) -> str:
    """
    Produce one instance as .ctt text.

    load_factor is the fraction of the (rooms x periods) grid that lectures are
    allowed to fill. ITC's own comp01 sits around 0.89, which is tight; 0.65 is
    comfortable. Push it toward 1.0 to generate hard instances on purpose.
    """
    rng = random.Random(seed)

    total_periods = days * periods_per_day
    capacity_slots = total_periods * num_rooms
    lecture_budget = int(capacity_slots * load_factor)

    # --- courses ---
    # Teachers are deliberately fewer than courses, so some teachers carry
    # several courses and the conflict graph has real structure. A graph where
    # every course has its own teacher is trivially colourable and tells us
    # nothing.
    num_teachers = max(1, num_courses * 2 // 3)
    teachers = [f"T{i:03d}" for i in range(num_teachers)]

    courses = []
    lectures_allocated = 0
    for i in range(num_courses):
        remaining_courses = num_courses - i
        remaining_budget = lecture_budget - lectures_allocated
        max_here = max(1, min(6, remaining_budget - remaining_courses + 1))
        n_lectures = rng.randint(1, max_here)
        lectures_allocated += n_lectures

        # A teacher cannot teach more lectures than there are periods, so cap
        # min_working_days at both the lecture count and the number of days.
        min_days = rng.randint(1, max(1, min(n_lectures, days)))
        students = rng.choice([15, 20, 25, 30, 40, 50, 60, 80])

        courses.append(
            {
                "id": f"c{i:03d}",
                "teacher": rng.choice(teachers),
                "lectures": n_lectures,
                "min_days": min_days,
                "students": students,
            }
        )

    # --- rooms ---
    # Capacities span the student range so best-fit room choice has something
    # to actually choose between.
    biggest_class = max(c["students"] for c in courses)
    rooms = []
    for i in range(num_rooms):
        if i == 0:
            capacity = biggest_class          # at least one room always fits
        else:
            capacity = rng.choice([20, 30, 40, 50, 70, 100])
        rooms.append({"id": f"R{i:02d}", "capacity": capacity})

    # --- curricula ---
    curricula = []
    for i in range(num_curricula):
        size = rng.randint(2, min(6, num_courses))
        members = rng.sample([c["id"] for c in courses], size)
        curricula.append({"id": f"Cur{i:02d}", "members": members})

    # --- unavailability ---
    unavailable: list[tuple[str, int, int]] = []
    for course in courses:
        for day in range(days):
            for period in range(periods_per_day):
                if rng.random() < unavailability_rate:
                    # Never block so much that a course cannot fit its lectures.
                    blocked_for_course = sum(
                        1 for u in unavailable if u[0] == course["id"]
                    )
                    if total_periods - blocked_for_course - 1 >= course["lectures"]:
                        unavailable.append((course["id"], day, period))

    # --- render ---
    lines = [
        f"Name: {name}",
        f"Courses: {len(courses)}",
        f"Rooms: {len(rooms)}",
        f"Days: {days}",
        f"Periods_per_day: {periods_per_day}",
        f"Curricula: {len(curricula)}",
        f"Constraints: {len(unavailable)}",
        "",
        "COURSES:",
    ]
    for c in courses:
        lines.append(
            f"{c['id']} {c['teacher']} {c['lectures']} {c['min_days']} {c['students']}"
        )

    lines += ["", "ROOMS:"]
    for r in rooms:
        lines.append(f"{r['id']} {r['capacity']}")

    lines += ["", "CURRICULA:"]
    for cur in curricula:
        lines.append(
            f"{cur['id']} {len(cur['members'])} " + " ".join(cur["members"])
        )

    lines += ["", "UNAVAILABILITY_CONSTRAINTS:"]
    for course_id, day, period in unavailable:
        lines.append(f"{course_id} {day} {period}")

    lines += ["", "END."]
    return "\n".join(lines) + "\n"


def generate_infeasible() -> str:
    """
    A deliberately impossible instance: one teacher, two courses, three
    lectures, but only two periods in the week. Used to check the solver
    reports failure rather than quietly producing something invalid — and
    later, in Phase 6, to check QuickXplain names the right conflict.
    """
    return (
        "Name: Impossible\n"
        "Courses: 2\n"
        "Rooms: 1\n"
        "Days: 1\n"
        "Periods_per_day: 2\n"
        "Curricula: 1\n"
        "Constraints: 0\n"
        "\n"
        "COURSES:\n"
        "a T0 2 1 10\n"
        "b T0 1 1 10\n"
        "\n"
        "ROOMS:\n"
        "R0 50\n"
        "\n"
        "CURRICULA:\n"
        "Cur0 2 a b\n"
        "\n"
        "UNAVAILABILITY_CONSTRAINTS:\n"
        "\n"
        "END.\n"
    )


def write_scaling_suite(out_dir: str | Path, seed: int = 0) -> list[Path]:
    """
    Write a ladder of instances of increasing size, for the scaling benchmark.

    Sizes are chosen to straddle the real comp* range (roughly 160-430 lectures)
    so the measured curve covers both sides of it.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    configs = [
        ("synth_xs", 10, 3, 5, 5, 5),
        ("synth_s", 20, 5, 5, 6, 10),
        ("synth_m", 40, 8, 5, 6, 20),
        ("synth_l", 80, 12, 5, 7, 35),
        ("synth_xl", 150, 20, 5, 8, 60),
    ]

    written = []
    for name, courses, rooms, days, ppd, curricula in configs:
        text = generate_ctt(
            name=name,
            num_courses=courses,
            num_rooms=rooms,
            days=days,
            periods_per_day=ppd,
            num_curricula=curricula,
            seed=seed,
        )
        path = out / f"{name}.ctt"
        path.write_text(text, encoding="utf-8")
        written.append(path)

    return written