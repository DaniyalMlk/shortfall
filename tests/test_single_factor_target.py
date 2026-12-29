"""Ledoit-Wolf shrinkage towards a single-factor target.

The estimator is checked against a transcription of the paper's own matrix
formulas, written here with matrix products where the library loops over
pairs, so the two share no structure beyond the paper. Its performance is
measured against the truth on simulated one-factor panels, both where it
should win and where it should not.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import pytest

from shortfall import (
    Convention,
    Misaligned,
    Panel,
    ReturnSeries,
    ShrinkageTarget,
    Shrunk,
    ledoit_wolf,
    sample_covariance,
    single_factor_target,
)

Matrix = list[list[float]]


def factor_panel(betas: list[float], periods: int, seed: int) -> tuple[Panel, ReturnSeries]:
    """``r_it = beta_i m_t + e_it`` with factor and noise both of volatility 0.01."""
    generator = random.Random(seed)
    market = [generator.gauss(0.0, 0.01) for _ in range(periods)]
    columns = {
        f"a{i}": [beta * market[t] + generator.gauss(0.0, 0.01) for t in range(periods)]
        for i, beta in enumerate(betas)
    }
    return Panel.from_columns(columns), ReturnSeries("market", tuple(market))


UNEQUAL = [0.2, 0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 0.3, 2.4]
EQUAL = [0.6] * 10


# -- the paper, transcribed ---------------------------------------------------


def _transpose(a: Matrix) -> Matrix:
    return [list(column) for column in zip(*a, strict=True)]


def _product(a: Matrix, b: Matrix) -> Matrix:
    columns = _transpose(b)
    return [
        [math.fsum(x * y for x, y in zip(row, col, strict=True)) for col in columns] for row in a
    ]


def _hadamard(a: Matrix, b: Matrix) -> Matrix:
    return [[x * y for x, y in zip(ra, rb, strict=True)] for ra, rb in zip(a, b, strict=True)]


def _scaled(a: Matrix, factor: float) -> Matrix:
    return [[x * factor for x in row] for row in a]


def _minus(a: Matrix, b: Matrix) -> Matrix:
    return [[x - y for x, y in zip(ra, rb, strict=True)] for ra, rb in zip(a, b, strict=True)]


def _total(a: Matrix) -> float:
    return math.fsum(x for row in a for x in row)


def paper(rows: Matrix, market: list[float]) -> tuple[float, Matrix]:
    """The unclamped intensity and the target, in the paper's notation.

    ``rows`` is ``T x n`` and ``market`` has ``T`` entries, both demeaned
    here. Every quantity divides by ``T``.
    """
    count, size = len(rows), len(rows[0])
    means = [math.fsum(row[i] for row in rows) / count for i in range(size)]
    x = [[row[i] - means[i] for i in range(size)] for row in rows]
    mean_market = math.fsum(market) / count
    m = [[value - mean_market] for value in market]

    sample = _scaled(_product(_transpose(x), x), 1.0 / count)
    covmkt = _scaled(_product(_transpose(x), m), 1.0 / count)  # n x 1
    varmkt = _scaled(_product(_transpose(m), m), 1.0 / count)[0][0]
    prior = _scaled(_product(covmkt, _transpose(covmkt)), 1.0 / varmkt)
    for i in range(size):
        prior[i][i] = sample[i][i]

    y = _hadamard(x, x)
    p = _total(_scaled(_product(_transpose(y), y), 1.0 / count)) - _total(
        _hadamard(sample, sample)
    )
    c = _total(_hadamard(_minus(sample, prior), _minus(sample, prior)))
    rdiag = math.fsum(math.fsum(row[i] ** 2 for row in y) / count for i in range(size)) - math.fsum(
        sample[i][i] ** 2 for i in range(size)
    )
    z = [[x[t][i] * m[t][0] for i in range(size)] for t in range(count)]
    rows_of_c = [[covmkt[i][0]] * size for i in range(size)]  # (i, j) -> c_i
    cols_of_c = _transpose(rows_of_c)  # (i, j) -> c_j
    v1 = _minus(_scaled(_product(_transpose(y), z), 1.0 / count), _hadamard(rows_of_c, sample))
    roff1 = (
        _total(_hadamard(v1, cols_of_c)) - math.fsum(v1[i][i] * covmkt[i][0] for i in range(size))
    ) / varmkt
    v3 = _minus(_scaled(_product(_transpose(z), z), 1.0 / count), _scaled(sample, varmkt))
    outer = _product(covmkt, _transpose(covmkt))
    roff3 = (
        _total(_hadamard(v3, outer))
        - math.fsum(v3[i][i] * covmkt[i][0] ** 2 for i in range(size))
    ) / varmkt**2
    r = rdiag + 2.0 * roff1 - roff3
    return (p - r) / c / count, prior


def _rows(panel: Panel) -> Matrix:
    return [[one.values[t] for one in panel.series] for t in range(panel.observations)]


def _equal_weighted(panel: Panel) -> list[float]:
    return [
        math.fsum(one.values[t] for one in panel.series) / panel.assets
        for t in range(panel.observations)
    ]


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("supplied", [False, True], ids=["equal-weighted", "supplied"])
def test_the_intensity_and_target_are_the_papers(seed: int, supplied: bool) -> None:
    panel, market = factor_panel(UNEQUAL[:5], 40, seed)
    factor = list(market.values) if supplied else _equal_weighted(panel)
    expected_intensity, prior = paper(_rows(panel), factor)
    shrunk = ledoit_wolf(panel, target="single_factor", market=market if supplied else None)
    assert shrunk.unclamped_intensity == pytest.approx(expected_intensity, rel=1e-11, abs=0.0)
    assert shrunk.target_kind is ShrinkageTarget.SINGLE_FACTOR
    # The library returns the target on the unbiased convention, which is the
    # maximum-likelihood one times T / (T - 1) entry by entry.
    scale = panel.observations / (panel.observations - 1)
    for i in range(panel.assets):
        for j in range(panel.assets):
            assert shrunk.target[i][j] == pytest.approx(prior[i][j] * scale, rel=1e-11, abs=0.0)


def test_leaving_out_the_market_is_handing_in_the_equal_weighted_one() -> None:
    panel, _ = factor_panel(UNEQUAL, 60, 7)
    explicit = ReturnSeries("average", tuple(_equal_weighted(panel)))
    implied = ledoit_wolf(panel, target="single_factor")
    handed = ledoit_wolf(panel, target="single_factor", market=explicit)
    assert handed.unclamped_intensity == pytest.approx(
        implied.unclamped_intensity, rel=1e-12, abs=0.0
    )


def test_the_target_is_rank_one_off_the_diagonal_with_the_samples_variances() -> None:
    """Every off-diagonal entry is ``b_i b_j var(m)``, so 2x2 minors off the diagonal vanish."""
    panel, market = factor_panel(UNEQUAL, 50, 11)
    shrunk = ledoit_wolf(panel, target="single_factor", market=market)
    target, sample = shrunk.target, sample_covariance(panel)
    for i in range(panel.assets):
        assert target[i][i] == sample[i][i]
        assert shrunk.matrix[i][i] == pytest.approx(sample[i][i], rel=1e-14, abs=0.0)
    for i, j, k, el in ((0, 1, 2, 3), (4, 5, 6, 7), (1, 8, 3, 9)):
        assert target[i][k] * target[j][el] == pytest.approx(
            target[i][el] * target[j][k], rel=1e-12, abs=0.0
        )


def test_the_target_function_refuses_a_factor_that_does_not_move() -> None:
    with pytest.raises(ValueError, match="does not move"):
        single_factor_target([[1.0, 0.0], [0.0, 1.0]], [0.0, 0.0], 0.0)


# -- refusals ----------------------------------------------------------------


@pytest.mark.parametrize("target", ["constant_correlation", "scaled_identity"])
def test_a_market_given_to_a_target_that_does_not_read_it_is_refused(target: str) -> None:
    panel, market = factor_panel(UNEQUAL, 40, 1)
    with pytest.raises(ValueError, match="single_factor target only"):
        ledoit_wolf(panel, target=target, market=market)


def test_a_market_of_another_length_is_refused() -> None:
    panel, market = factor_panel(UNEQUAL, 40, 1)
    with pytest.raises(Misaligned, match="has 39 observations and the panel 40"):
        ledoit_wolf(panel, target="single_factor", market=ReturnSeries("m", market.values[1:]))


def test_a_market_in_another_convention_is_refused() -> None:
    panel, market = factor_panel(UNEQUAL, 40, 1)
    logged = ReturnSeries("m", market.values, Convention.LOG)
    with pytest.raises(Misaligned, match="holds log returns and the panel simple"):
        ledoit_wolf(panel, target="single_factor", market=logged)


def test_a_market_that_does_not_move_is_refused() -> None:
    panel, _ = factor_panel(UNEQUAL, 40, 1)
    flat = ReturnSeries("flat", (0.001,) * 40)
    with pytest.raises(ValueError, match="does not move"):
        ledoit_wolf(panel, target="single_factor", market=flat)


# -- which target, measured ---------------------------------------------------


def _losses(
    betas: list[float], seeds: range, *, supplied: bool = False
) -> tuple[list[float], list[float]]:
    """Squared Frobenius distance to the truth: constant correlation, then single factor."""
    size = len(betas)
    truth = [
        [1e-4 * (betas[i] * betas[j] + (1.0 if i == j else 0.0)) for j in range(size)]
        for i in range(size)
    ]

    def loss(estimate: Shrunk) -> float:
        return sum(
            (estimate.matrix[i][j] - truth[i][j]) ** 2 for i in range(size) for j in range(size)
        )

    correlated, factor = [], []
    for seed in seeds:
        panel, market = factor_panel(betas, 40, 2000 + seed)
        correlated.append(loss(ledoit_wolf(panel)))
        chosen = ledoit_wolf(panel, target="single_factor", market=market if supplied else None)
        factor.append(loss(chosen))
    return correlated, factor


@pytest.mark.parametrize(
    ("betas", "wins", "ratio"),
    [
        # Unequal exposures: no single correlation fits every pair.
        (UNEQUAL, (11, 17), (0.70, 0.95)),
        # Equal exposures: constant correlation is the truth's shape with one
        # parameter, and the factor's ten betas only add noise.
        (EQUAL, (0, 4), (1.5, 2.5)),
    ],
    ids=["unequal-betas", "equal-betas"],
)
def test_which_target_wins_depends_on_whether_the_betas_differ(
    betas: list[float], wins: tuple[int, int], ratio: tuple[float, float]
) -> None:
    """Ten assets, forty observations, twenty seeds, the equal-weighted market.

    Measured: the single factor's total loss is 0.836 times constant
    correlation's with unequal betas, lower on fourteen seeds, and 1.94 times
    with equal ones, lower on one. Quoted as bands because each is a Monte
    Carlo figure.
    """
    correlated, factor = _losses(betas, range(20))
    won = sum(a < b for a, b in zip(factor, correlated, strict=True))
    assert wins[0] <= won <= wins[1]
    assert ratio[0] < sum(factor) / sum(correlated) < ratio[1]


def test_the_true_market_beats_the_equal_weighted_one_where_it_matters() -> None:
    """The equal-weighted average carries the assets' own noise into the betas.

    With equal betas that noise is most of what separates the factor target
    from constant correlation, and handing in the factor itself took the loss
    from 1.94 to 1.67 times constant correlation's.
    """
    correlated, proxied = _losses(EQUAL, range(20))
    _, supplied = _losses(EQUAL, range(20), supplied=True)
    assert sum(supplied) < 0.95 * sum(proxied)
    assert sum(supplied) > sum(correlated)


def test_the_front_page_quotes_these_measurements() -> None:
    readme = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
    sentence = " ".join(readme.split())
    unequal = [sum(side) for side in _losses(UNEQUAL, range(20))]
    equal = [sum(side) for side in _losses(EQUAL, range(20))]
    claim = (
        f"its loss is {unequal[1] / unequal[0]:.2f} times constant correlation's when the "
        f"betas differ and {equal[1] / equal[0]:.2f} times when they are equal"
    )
    assert claim in sentence
