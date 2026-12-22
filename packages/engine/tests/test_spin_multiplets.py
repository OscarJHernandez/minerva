"""Total-J multiplets of several spins, with wrong twins of the counting."""

import pytest
from minerva_engine import spin_multiplets as sm
from minerva_engine.models import Status


def run(**kwargs: object):
    return sm.spin_multiplets(sm.SpinMultipletsInput(**kwargs))


def table(report) -> str:
    return next(row.latex for row in report.rows if row.label == "Multiplets")


def test_sites_with_several_species_of_spin() -> None:
    # Each of four sites holds one spin 1/2 or one of two spin 0 states: 4^4 = 256 states.
    report = run(
        sites=[{"spins": [{"spin": "1/2"}, {"spin": "0", "multiplicity": 2}], "copies": 4}]
    )
    assert report.status is Status.OK
    assert table(report) == ("n_{2} = 1, n_{3/2} = 8, n_{1} = 27, n_{1/2} = 48, n_{0} = 42")
    assert all(check.passed for check in report.checks)
    assert any("= 256" in row.latex for row in report.rows)


def test_two_species_of_site_and_weight_input_agree() -> None:
    sites = [{"spins": [{"spin": "1/2"}], "copies": 4}, {"spins": [{"spin": "1"}], "copies": 2}]
    from_sites = run(sites=sites)
    # (2 x S=0 + 3 x S=1 + 1 x S=2) x (S=0 + S=1 + S=2), coupled by hand.
    assert table(from_sites) == ("n_{4} = 1, n_{3} = 5, n_{2} = 11, n_{1} = 13, n_{0} = 6")
    counts = sm.weight_counts([({1: 1}, 4), ({2: 1}, 2)])
    weights = [{"m": f"{tm}/2", "count": n} for tm, n in counts.items()]
    assert table(run(weights=weights)) == table(from_sites)


@pytest.mark.parametrize(
    "weights",
    [
        [{"m": "1", "count": 1}],
        [{"m": "1", "count": 2}, {"m": "0", "count": 1}, {"m": "-1", "count": 2}],
    ],
)
def test_weights_that_are_no_spin_content_are_refused(weights) -> None:
    assert run(weights=weights).status is not Status.OK


def test_identical_particles_are_out_of_scope() -> None:
    report = run(sites=[{"spins": [{"spin": "1/2"}], "copies": 2}], identical_particles=True)
    assert report.status is Status.UNSUPPORTED and not report.rows


@pytest.mark.parametrize("spin", ["1/3", "-1", "x"])
def test_a_spin_must_be_a_half_integer(spin: str) -> None:
    assert run(sites=[{"spins": [{"spin": spin}], "copies": 2}]).status is not Status.OK


@pytest.mark.parametrize("name", ["weight_counts", "differences"])
def test_a_wrong_count_is_not_shown(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    true = getattr(sm, name)

    def wrong(*args):
        out = dict(true(*args))
        key = next(iter(out))
        out[key] += 1
        return out

    monkeypatch.setattr(sm, name, wrong)
    report = run(sites=[{"spins": [{"spin": "1/2"}], "copies": 3}])
    assert report.status is not Status.OK and not report.rows
