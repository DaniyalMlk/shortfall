"""Choosing a copula family by likelihood, because the premium cannot choose.

``examples/one_tailed_copula.py`` measured the reason this exists: Clayton
reports a large expected-shortfall premium on data with no crash tail, so the
premium says nothing about which family fits. These tests check that the
comparison says what the measurement says it should, in both directions, and
that it degrades to a smaller comparison rather than failing when one family
has nothing to fit.
"""

from __future__ import annotations

import math
import random

import pytest

from shortfall import (
    CopulaComparison,
    Family,
    NotIdentified,
    Panel,
    compare_copulas,
    fit_copula,
    normal_cdf,
    normal_ppf,
)
from shortfall.copula import _draw_archimedean

ARCHIMEDEAN_ONLY = (Family.GAUSSIAN, Family.CLAYTON, Family.GUMBEL)


def panel_from(draws: list[list[float]]) -> Panel:
    columns = {f"a{i}": [0.01 * normal_ppf(row[i]) for row in draws] for i in range(len(draws[0]))}
    return Panel.from_columns(columns)


def archimedean_panel(family: Family, seed: int, assets: int = 3, size: int = 500) -> Panel:
    rng = random.Random(seed)
    return panel_from([_draw_archimedean(rng, family, 2.0, assets) for _ in range(size)])


def gaussian_panel(seed: int, assets: int = 3, size: int = 500, rho: float = 0.5) -> Panel:
    rng = random.Random(seed)
    draws = []
    for _ in range(size):
        common = rng.gauss(0.0, 1.0)
        draws.append(
            [
                normal_cdf(math.sqrt(rho) * common + math.sqrt(1.0 - rho) * rng.gauss(0.0, 1.0))
                for _ in range(assets)
            ]
        )
    return panel_from(draws)


def opposed_panel(seed: int) -> Panel:
    rng = random.Random(seed)
    a, b = [], []
    for _ in range(300):
        common = rng.gauss(0.0, 1.0)
        a.append(0.01 * (common + 0.5 * rng.gauss(0.0, 1.0)))
        b.append(0.01 * (-common + 0.5 * rng.gauss(0.0, 1.0)))
    return Panel.from_columns({"a": a, "b": b})


@pytest.mark.parametrize("truth", [Family.CLAYTON, Family.GUMBEL])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_family_that_drew_the_data_comes_first(truth: Family, seed: int) -> None:
    comparison = compare_copulas(archimedean_panel(truth, seed), ARCHIMEDEAN_ONLY)
    assert comparison.best.family is truth
    assert comparison.margin > 0.0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_gaussian_book_is_not_given_a_one_tail_family(seed: int) -> None:
    comparison = compare_copulas(gaussian_panel(seed), ARCHIMEDEAN_ONLY)
    assert comparison.best.family is Family.GAUSSIAN


def test_the_fits_are_ordered_and_comparable() -> None:
    panel = archimedean_panel(Family.CLAYTON, 4)
    comparison = compare_copulas(panel)
    scores = [fitted.log_likelihood for fitted in comparison.fits]
    assert scores == sorted(scores, reverse=True)
    assert {fitted.family for fitted in comparison.fits} == set(Family)
    assert comparison.refused == ()
    assert comparison.margin == pytest.approx(scores[0] - scores[1], rel=0.0, abs=0.0)
    # Each entry is the fit `fit_copula` gives, so the numbers mean the same
    # thing in both places.
    for family in (Family.GAUSSIAN, Family.CLAYTON, Family.GUMBEL):
        assert comparison.of(family) == fit_copula(panel, family=family)


def test_a_family_with_nothing_to_fit_is_left_out_and_named() -> None:
    comparison = compare_copulas(opposed_panel(0))
    assert {fitted.family for fitted in comparison.fits} == {Family.GAUSSIAN, Family.STUDENT_T}
    assert [family for family, _ in comparison.refused] == [Family.CLAYTON, Family.GUMBEL]
    assert all("positive dependence only" in reason for _, reason in comparison.refused)
    with pytest.raises(NotIdentified, match="clayton was not fitted"):
        comparison.of(Family.CLAYTON)


def test_nothing_fitted_raises_the_refusal() -> None:
    with pytest.raises(NotIdentified, match="positive dependence only"):
        compare_copulas(opposed_panel(1), (Family.CLAYTON, Family.GUMBEL))


def test_one_family_compares_with_nothing() -> None:
    comparison = compare_copulas(gaussian_panel(3), (Family.GAUSSIAN,))
    assert comparison.best.family is Family.GAUSSIAN
    assert comparison.margin == math.inf
    with pytest.raises(KeyError, match="not among the families compared"):
        comparison.of(Family.CLAYTON)


@pytest.mark.parametrize(
    "families, message",
    [
        ((), "no families"),
        ((Family.CLAYTON, Family.CLAYTON), "compared once"),
    ],
)
def test_an_empty_or_repeated_list_is_refused(
    families: tuple[Family, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        compare_copulas(gaussian_panel(0), families)


@pytest.mark.parametrize(
    "family, degrees, expected",
    [
        (Family.GAUSSIAN, None, 6),
        (Family.STUDENT_T, 7.0, 7),
        (Family.CLAYTON, None, 1),
        (Family.GUMBEL, None, 1),
    ],
)
def test_the_parameter_count(family: Family, degrees: float | None, expected: int) -> None:
    fitted = fit_copula(archimedean_panel(Family.CLAYTON, 5, assets=4), family=family,
                        degrees_of_freedom=degrees)
    assert fitted.parameters == expected


def test_the_comparison_is_a_plain_value() -> None:
    comparison = compare_copulas(gaussian_panel(6), (Family.GAUSSIAN, Family.GUMBEL))
    assert isinstance(comparison, CopulaComparison)
    assert comparison == CopulaComparison(fits=comparison.fits, refused=comparison.refused)
