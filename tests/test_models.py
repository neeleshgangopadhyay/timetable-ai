import pytest

from core.model import Event, Placement, Problem, Resource, TimeGrid


def test_atom_index_roundtrip():
    grid = TimeGrid(days=5, atoms_per_day=24)
    for atom in range(grid.total_atoms):
        day, period = grid.day_period(atom)
        assert grid.atom_index(day, period) == atom


def test_atom_index_rejects_out_of_range():
    grid = TimeGrid(days=5, atoms_per_day=24)
    with pytest.raises(ValueError):
        grid.atom_index(5, 0)
    with pytest.raises(ValueError):
        grid.atom_index(0, 24)
    with pytest.raises(ValueError):
        grid.day_period(grid.total_atoms)


def test_same_day():
    grid = TimeGrid(days=5, atoms_per_day=24)
    assert grid.same_day(0, 23)
    assert not grid.same_day(23, 24)


def test_clock_time():
    grid = TimeGrid(atoms_per_day=24, atom_minutes=15, day_start_minute=8 * 60)
    assert grid.clock_time(0) == "08:00"
    assert grid.clock_time(7) == "09:45"
    assert grid.clock_time(24) == "08:00"      # next day, same period


def test_occupied_atoms_is_contiguous():
    grid = TimeGrid(atoms_per_day=24)
    event = Event(id="e1", name="Lab", duration_atoms=3)
    assert event.occupied_atoms(10, grid) == [10, 11, 12]


def test_occupied_atoms_rejects_day_spill():
    grid = TimeGrid(atoms_per_day=24)
    event = Event(id="e1", name="Lab", duration_atoms=3)
    with pytest.raises(ValueError):
        event.occupied_atoms(22, grid)          # 22, 23, then off the end


def test_feasible_starts_excludes_day_tail():
    grid = TimeGrid(days=2, atoms_per_day=10)
    event = Event(id="e1", name="Lab", duration_atoms=3)
    starts = event.feasible_starts(grid)
    assert 7 in starts         # 7, 8, 9 fits
    assert 8 not in starts     # would spill
    assert len(starts) == 16   # 8 valid starts per day, 2 days


def test_feasible_starts_respects_pin():
    grid = TimeGrid(days=5, atoms_per_day=24)
    event = Event(id="nap", name="Nap", duration_atoms=4, pinned_atom=20)
    assert event.feasible_starts(grid) == {20}


def test_occupied_resources_includes_room():
    problem = Problem(
        grid=TimeGrid(),
        resources={
            "t1": Resource(id="t1", name="Dr Sharma"),
            "r1": Resource(id="r1", name="Lab-1", kind="room", capacity=30),
        },
        events={"e1": Event(id="e1", name="DBMS Lab", resource_ids=["t1"])},
    )
    ids = problem.occupied_resources(problem.events["e1"], Placement(0, "r1"))
    assert set(ids) == {"t1", "r1"}