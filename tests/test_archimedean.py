"""Clayton and Gumbel copulas: the dependence in one tail.

The densities are checked against quantities that do not share their
derivation: a finite-difference mixed partial of the copula function, which
needs nothing but the closed-form distribution; the textbook bivariate Gumbel
density, written out by hand; and the independence copula, whose density is
one. The sampler is checked against the exact probability of a joint
exceedance, ``C(q, q)``, rather than against the tail-dependence limit, which no
finite quantile reaches.
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable

import pytest

from shortfall import (
    ARCHIMEDEAN,
    MAX_ARCHIMEDEAN_TAU,
    Family,
    Marginal,
    NotIdentified,
    Panel,
    archimedean_kendall_tau,
    archimedean_parameter,
    archimedean_tail_dependence,
    clayton_copula_log_likelihood,
    copula_risk,
    fit_copula,
    gumbel_copula_log_likelihood,
    kendall_tau,
    simulate_copula,
)
from shortfall.copula import _draw_archimedean, _gumbel_coefficients
from shortfall.distributions import normal_ppf

# --- closed forms the tests compare against -------------------------------- #


def clayton_cdf(u: list[float], theta: float) -> float:
    total = sum(math.pow(value, -theta) for value in u) - len(u) + 1.0
    return math.pow(total, -1.0 / theta)


def gumbel_cdf(u: list[float], theta: float) -> float:
    t = sum(math.pow(-math.log(value), theta) for value in u)
    return math.exp(-math.pow(t, 1.0 / theta))


Copula = Callable[[list[float], float], float]


def central_difference(cdf: Copula, u: list[float], theta: float, step: float) -> float:
    """Central finite difference of the ``d``-th mixed partial derivative."""
    total = 0.0
    for signs in itertools.product((1, -1), repeat=len(u)):
        shifted = [value + sign * step for value, sign in zip(u, signs, strict=True)]
        total += math.prod(signs) * cdf(shifted, theta)
    return total / (2.0 * step) ** len(u)


def mixed_partial(cdf: Copula, u: list[float], theta: float, step: float) -> float:
    """The central difference, Richardson-extrapolated from ``step`` and half of it.

    A plain central difference is off by ``O(step^2)``, and at a Clayton
    parameter of 5 that was a relative 1.4e-4 in three dimensions, the size of
    the bound the comparison was meant to hold. Extrapolating cancels the
    leading term and left at most 1.3e-6, so what is left to compare is the
    density and not the stencil.
    """
    coarse = central_difference(cdf, u, theta, step)
    fine = central_difference(cdf, u, theta, step / 2.0)
    return (4.0 * fine - coarse) / 3.0


def gumbel_bivariate_density(u: float, v: float, theta: float) -> float:
    """The two-dimensional Gumbel density as it is usually printed."""
    x, y = -math.log(u), -math.log(v)
    s = math.pow(x, theta) + math.pow(y, theta)
    root = math.pow(s, 1.0 / theta)
    return (
        math.exp(-root)
        / (u * v)
        * math.pow(x * y, theta - 1.0)
        / math.pow(s, 2.0 - 1.0 / theta)
        * (root + theta - 1.0)
    )


def draw_panel(family: Family, theta: float, assets: int, size: int, seed: int) -> Panel:
    """Normal marginals on an Archimedean copula, as a return panel."""
    rng = random.Random(seed)
    columns: dict[str, list[float]] = {f"a{i}": [] for i in range(assets)}
    for _ in range(size):
        draw = _draw_archimedean(rng, family, theta, assets)
        for i, value in enumerate(draw):
            columns[f"a{i}"].append(0.01 * normal_ppf(value))
    return Panel.from_columns(columns)


# --- the parameter and what it implies ------------------------------------- #


@pytest.mark.parametrize(
    "family, tau, theta",
    [
        (Family.CLAYTON, 0.2, 0.5),
        (Family.CLAYTON, 0.5, 2.0),
        (Family.CLAYTON, 0.9, 18.0),
        (Family.GUMBEL, 0.2, 1.25),
        (Family.GUMBEL, 0.5, 2.0),
        (Family.GUMBEL, 0.9, 10.0),
    ],
)
def test_the_parameter_inverts_kendall_tau_exactly(
    family: Family, tau: float, theta: float
) -> None:
    assert archimedean_parameter(family, tau) == pytest.approx(theta, rel=1e-12, abs=0.0)
    assert archimedean_kendall_tau(family, theta) == pytest.approx(tau, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("family", sorted(ARCHIMEDEAN, key=lambda f: f.value))
@pytest.mark.parametrize("tau", [0.0, -0.3, 1.0, 1.2])
def test_a_tau_outside_zero_one_has_no_parameter(family: Family, tau: float) -> None:
    with pytest.raises(ValueError, match="positive dependence only"):
        archimedean_parameter(family, tau)


@pytest.mark.parametrize("family", [Family.GAUSSIAN, Family.STUDENT_T])
def test_an_elliptical_family_has_no_archimedean_parameter(family: Family) -> None:
    with pytest.raises(ValueError, match="elliptical family"):
        archimedean_parameter(family, 0.3)
    with pytest.raises(ValueError, match="elliptical family"):
        archimedean_tail_dependence(family, 2.0)


@pytest.mark.parametrize(
    "family, theta, message",
    [
        (Family.CLAYTON, 0.0, "must be positive"),
        (Family.CLAYTON, -1.0, "must be positive"),
        (Family.GUMBEL, 0.99, "at least 1"),
        (Family.CLAYTON, math.inf, "finite"),
        (Family.GUMBEL, math.nan, "finite"),
    ],
)
def test_a_parameter_outside_the_family_is_refused(
    family: Family, theta: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        archimedean_tail_dependence(family, theta)


def test_each_family_has_dependence_in_one_tail_only() -> None:
    lower, upper = archimedean_tail_dependence(Family.CLAYTON, 2.0)
    assert lower == pytest.approx(2.0**-0.5, rel=1e-15, abs=0.0)
    assert upper == 0.0
    lower, upper = archimedean_tail_dependence(Family.GUMBEL, 2.0)
    assert lower == 0.0
    assert upper == pytest.approx(2.0 - 2.0**0.5, rel=1e-15, abs=0.0)
    # Gumbel at one is independence, in both tails.
    assert archimedean_tail_dependence(Family.GUMBEL, 1.0) == (0.0, 0.0)


# --- densities ------------------------------------------------------------- #

POINTS_2D = [[0.3, 0.7], [0.1, 0.2], [0.8, 0.85], [0.05, 0.6]]
POINTS_3D = [[0.3, 0.5, 0.7], [0.1, 0.2, 0.6], [0.4, 0.45, 0.55]]
THETAS = {Family.CLAYTON: (0.5, 2.0, 5.0), Family.GUMBEL: (1.2, 2.0, 4.0)}
DENSITIES = {
    Family.CLAYTON: (clayton_copula_log_likelihood, clayton_cdf),
    Family.GUMBEL: (gumbel_copula_log_likelihood, gumbel_cdf),
}


@pytest.mark.parametrize("family", [Family.CLAYTON, Family.GUMBEL])
def test_the_density_is_the_mixed_partial_of_the_copula_in_two_dimensions(
    family: Family,
) -> None:
    log_density, cdf = DENSITIES[family]
    for theta in THETAS[family]:
        for point in POINTS_2D:
            expected = mixed_partial(cdf, point, theta, 1e-3)
            got = math.exp(log_density([point], theta))
            assert got == pytest.approx(expected, rel=1e-6, abs=0.0), (theta, point)


@pytest.mark.parametrize("family", [Family.CLAYTON, Family.GUMBEL])
def test_the_density_is_the_mixed_partial_of_the_copula_in_three_dimensions(
    family: Family,
) -> None:
    log_density, cdf = DENSITIES[family]
    for theta in THETAS[family]:
        for point in POINTS_3D:
            expected = mixed_partial(cdf, point, theta, 2e-3)
            got = math.exp(log_density([point], theta))
            assert got == pytest.approx(expected, rel=1e-5, abs=0.0), (theta, point)


def test_the_gumbel_density_matches_the_printed_bivariate_form() -> None:
    for theta in (1.0, 1.3, 2.0, 6.0):
        for u, v in POINTS_2D:
            got = math.exp(gumbel_copula_log_likelihood([[u, v]], theta))
            expected = gumbel_bivariate_density(u, v, theta)
            assert got == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("dimension", [2, 5, 20])
def test_gumbel_at_one_is_the_independence_copula(dimension: int) -> None:
    rng = random.Random(dimension)
    rows = [[rng.random() for _ in range(dimension)] for _ in range(25)]
    assert abs(gumbel_copula_log_likelihood(rows, 1.0)) < 1e-11


def test_clayton_tends_to_independence_as_its_parameter_falls() -> None:
    rng = random.Random(3)
    rows = [[rng.random() for _ in range(4)] for _ in range(25)]
    values = [abs(clayton_copula_log_likelihood(rows, theta)) for theta in (1e-2, 1e-4, 1e-6)]
    assert values[0] > values[1] > values[2]
    assert values[2] < 1e-4


@pytest.mark.parametrize("dimension", [2, 3, 10, 40])
def test_the_gumbel_coefficients_are_never_negative(dimension: int) -> None:
    for alpha in (1.0, 0.75, 0.5, 0.1):
        coefficients = _gumbel_coefficients(dimension, alpha)
        assert len(coefficients) == dimension + 1
        assert all(value >= 0.0 for value in coefficients)
        assert coefficients[0] == 0.0


def test_the_gumbel_coefficients_in_three_dimensions() -> None:
    """Differentiated by hand: psi''' has ``a(1-a)(2-a)``, ``3a^2(1-a)``, ``a^3``."""
    a = 0.4
    expected = [0.0, a * (1 - a) * (2 - a), 3 * a * a * (1 - a), a**3]
    got = _gumbel_coefficients(3, a)
    assert got == pytest.approx(expected, rel=1e-14, abs=0.0)


def test_the_densities_survive_the_corner_of_a_long_sample() -> None:
    """The smallest pseudo-observation of 10,000 draws at the largest parameter."""
    corner = [1.0 / 10_001.0] * 40
    assert math.isfinite(clayton_copula_log_likelihood([corner], 18.0))
    assert math.isfinite(gumbel_copula_log_likelihood([corner], 10.0))


# --- sampling -------------------------------------------------------------- #


@pytest.mark.parametrize("family", [Family.CLAYTON, Family.GUMBEL])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_draws_have_uniform_marginals_and_the_implied_tau(family: Family, seed: int) -> None:
    rng = random.Random(seed)
    theta = 2.0
    draws = [_draw_archimedean(rng, family, theta, 3) for _ in range(6_000)]
    for column in range(3):
        values = [row[column] for row in draws]
        assert all(0.0 < value < 1.0 for value in values)
        # The mean of 6,000 uniforms has standard deviation 0.0037.
        assert abs(sum(values) / len(values) - 0.5) < 0.015
    tau = kendall_tau([row[0] for row in draws], [row[2] for row in draws])
    # Kendall's tau of 6,000 draws near 0.5 has a standard error near 0.007.
    assert abs(tau - 0.5) < 0.03


@pytest.mark.parametrize(
    "family, theta, tail",
    [
        (Family.CLAYTON, 2.0, "lower"),
        (Family.CLAYTON, 0.5, "lower"),
        (Family.GUMBEL, 2.0, "upper"),
        (Family.GUMBEL, 3.0, "upper"),
    ],
)
def test_the_joint_exceedance_is_the_copula_at_the_corner(
    family: Family, theta: float, tail: str
) -> None:
    """``P(U_1 <= q, U_2 <= q) = C(q, q)``, exactly, at a quantile that can be sampled."""
    cdf = clayton_cdf if family is Family.CLAYTON else gumbel_cdf
    q = 0.05
    if tail == "lower":
        probability = cdf([q, q], theta)
    else:
        probability = 1.0 - 2.0 * (1.0 - q) + cdf([1.0 - q, 1.0 - q], theta)
    draws = 40_000
    rng = random.Random(11)
    hits = 0
    for _ in range(draws):
        u, v = _draw_archimedean(rng, family, theta, 2)
        if tail == "lower":
            hits += u <= q and v <= q
        else:
            hits += u > 1.0 - q and v > 1.0 - q
    error = math.sqrt(probability * (1.0 - probability) / draws)
    assert abs(hits / draws - probability) < 4.0 * error


def test_the_tail_without_dependence_is_near_independence() -> None:
    """Clayton's upper corner at 1% holds about what independence would put there."""
    rng = random.Random(4)
    draws = [_draw_archimedean(rng, Family.CLAYTON, 2.0, 2) for _ in range(40_000)]
    q = 0.01
    lower = sum(1 for u, v in draws if u <= q and v <= q) / len(draws)
    upper = sum(1 for u, v in draws if u > 1 - q and v > 1 - q) / len(draws)
    assert lower > 20 * upper


def test_gumbel_at_one_draws_independent_uniforms() -> None:
    rng = random.Random(8)
    draws = [_draw_archimedean(rng, Family.GUMBEL, 1.0, 2) for _ in range(6_000)]
    assert abs(kendall_tau([d[0] for d in draws], [d[1] for d in draws])) < 0.03


# --- fitting --------------------------------------------------------------- #


@pytest.mark.parametrize("family", [Family.CLAYTON, Family.GUMBEL])
def test_the_fit_recovers_the_parameter_through_the_ranks(family: Family) -> None:
    truth = 2.0
    estimates = []
    for seed in range(3):
        panel = draw_panel(family, truth, 4, 800, seed)
        fitted = fit_copula(panel, family=family)
        assert fitted.family is family
        assert fitted.degrees_of_freedom is None
        assert fitted.parameter is not None
        estimates.append(fitted.parameter)
    assert all(1.7 < value < 2.3 for value in estimates), estimates


@pytest.mark.parametrize("truth", [Family.CLAYTON, Family.GUMBEL])
@pytest.mark.parametrize("seed", [0, 1])
def test_the_family_that_drew_the_data_has_the_highest_likelihood(
    truth: Family, seed: int
) -> None:
    panel = draw_panel(truth, 2.0, 3, 600, seed)
    fits = {family: fit_copula(panel, family=family) for family in Family}
    best = max(fits, key=lambda family: fits[family].log_likelihood)
    assert best is truth, {f.value: round(fits[f].log_likelihood, 1) for f in fits}


def test_the_fit_keeps_the_correlation_the_gaussian_comparison_runs_on() -> None:
    panel = draw_panel(Family.CLAYTON, 2.0, 3, 400, 5)
    archimedean = fit_copula(panel, family=Family.CLAYTON)
    gaussian = fit_copula(panel, family=Family.GAUSSIAN)
    assert archimedean.correlation == gaussian.correlation
    assert archimedean.gaussian_log_likelihood == gaussian.log_likelihood


def test_one_pair_figure_for_every_pair() -> None:
    fitted = fit_copula(draw_panel(Family.CLAYTON, 2.0, 4, 400, 1), family=Family.CLAYTON)
    assert fitted.parameter is not None
    expected = archimedean_tail_dependence(Family.CLAYTON, fitted.parameter)
    pairs = fitted.tail_dependence()
    assert len(pairs) == 6
    for pair in pairs:
        assert (pair.lower_tail, pair.upper_tail) == expected
        assert pair.coefficient == pair.lower_tail
        assert not pair.is_asymptotically_independent


def test_an_elliptical_pair_reports_one_number_for_both_tails() -> None:
    fitted = fit_copula(draw_panel(Family.CLAYTON, 2.0, 3, 400, 1), degrees_of_freedom=6.0)
    for pair in fitted.tail_dependence():
        assert pair.upper_coefficient is None
        assert pair.upper_tail == pair.lower_tail == pair.coefficient
    assert fit_copula(draw_panel(Family.CLAYTON, 2.0, 3, 400, 1)).parameter is None


@pytest.mark.parametrize("family", [Family.CLAYTON, Family.GUMBEL])
def test_degrees_of_freedom_are_refused(family: Family) -> None:
    panel = draw_panel(family, 2.0, 3, 300, 0)
    with pytest.raises(ValueError, match="has no degrees of freedom"):
        fit_copula(panel, family=family, degrees_of_freedom=5.0)


def opposed_panel(seed: int) -> Panel:
    rng = random.Random(seed)
    a, b = [], []
    for _ in range(300):
        common = rng.gauss(0.0, 1.0)
        a.append(0.01 * (common + 0.5 * rng.gauss(0.0, 1.0)))
        b.append(0.01 * (-common + 0.5 * rng.gauss(0.0, 1.0)))
    return Panel.from_columns({"a": a, "b": b})


@pytest.mark.parametrize("family", [Family.CLAYTON, Family.GUMBEL])
def test_a_panel_without_positive_dependence_is_not_identified(family: Family) -> None:
    with pytest.raises(NotIdentified, match="positive dependence only"):
        fit_copula(opposed_panel(0), family=family)


@pytest.mark.parametrize("family", [Family.CLAYTON, Family.GUMBEL])
def test_a_panel_that_moves_as_one_is_not_identified(family: Family) -> None:
    rng = random.Random(2)
    a = [rng.gauss(0.0, 0.01) for _ in range(300)]
    b = [value + rng.gauss(0.0, 1e-5) for value in a]
    with pytest.raises(NotIdentified, match=f"above {MAX_ARCHIMEDEAN_TAU}"):
        fit_copula(Panel.from_columns({"a": a, "b": b}), family=family)


# --- risk ------------------------------------------------------------------ #


def test_clayton_puts_more_in_the_loss_tail_than_gumbel_on_the_same_taus() -> None:
    """The same ranks, the same marginals, the tail moved from losses to gains."""
    panel = draw_panel(Family.CLAYTON, 2.0, 4, 800, 3)
    weights = [0.25] * 4
    clayton = copula_risk(panel, weights, family=Family.CLAYTON, paths=20_000, seed=1)
    gumbel = copula_risk(panel, weights, family=Family.GUMBEL, paths=20_000, seed=1)
    assert clayton.expected_shortfall > gumbel.expected_shortfall
    assert clayton.tail_dependence_premium > 0.0 > gumbel.tail_dependence_premium
    assert clayton.copula.parameter is not None
    assert math.isfinite(clayton.standard_error) and clayton.standard_error > 0.0


def test_the_risk_carries_an_extreme_value_marginal_too() -> None:
    panel = draw_panel(Family.CLAYTON, 2.0, 3, 800, 4)
    result = copula_risk(
        panel,
        [0.5, 0.3, 0.2],
        family=Family.CLAYTON,
        marginal=Marginal.EXTREME_VALUE,
        paths=4_000,
        seed=2,
    )
    assert result.marginal is Marginal.EXTREME_VALUE
    assert result.expected_shortfall >= result.value_at_risk > 0.0


def test_the_same_seed_gives_the_same_draws() -> None:
    fitted = fit_copula(draw_panel(Family.GUMBEL, 2.0, 3, 400, 6), family=Family.GUMBEL)
    first = simulate_copula(fitted, paths=2_000, seed=9)
    assert first == simulate_copula(fitted, paths=2_000, seed=9)
    assert first != simulate_copula(fitted, paths=2_000, seed=10)
    assert all(len(row) == 3 for row in first)
