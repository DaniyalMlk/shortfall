"""The leverage term: losses moving the variance more than gains do.

The figures asserted here are measured on series simulated from a known
asymmetric process, so each band is a statement about recovering a parameter
whose true value the test chose. The symmetric half matters as much: with the
term off, nothing about the old model may move.
"""

from __future__ import annotations

import io
import json
import math
import random
from pathlib import Path

import pytest

from shortfall import (
    Innovation,
    Innovations,
    Leverage,
    fit_garch,
    garch_variances,
    horizon_risk,
    leverage_test,
)
from shortfall.cli import main

#: The process every asymmetric series below is drawn from. A gain is weighted
#: 0.02 and a loss 0.14, seven times as much, which is the order of what daily
#: equity index returns show. Persistence is 0.02 + 0.06 + 0.90 = 0.98.
OMEGA, ALPHA, GAMMA, BETA = 2e-6, 0.02, 0.12, 0.90


def simulate(
    seed: int,
    observations: int,
    *,
    alpha: float = ALPHA,
    gamma: float = GAMMA,
    beta: float = BETA,
    degrees: float | None = None,
) -> list[float]:
    """A GJR-GARCH path started at its long-run variance.

    Student-t draws are scaled to unit variance, the same standardisation the
    likelihood assumes, so ``degrees`` changes the shape and not the level.
    """
    rng = random.Random(seed)
    persistence = alpha + 0.5 * gamma + beta
    variance = OMEGA / (1.0 - persistence)
    out: list[float] = []
    for _ in range(observations):
        if degrees is None:
            draw = rng.gauss(0.0, 1.0)
        else:
            chi = rng.gammavariate(0.5 * degrees, 2.0)
            draw = rng.gauss(0.0, 1.0) / math.sqrt(chi / degrees)
            draw *= math.sqrt((degrees - 2.0) / degrees)
        value = math.sqrt(variance) * draw
        out.append(value)
        weight = alpha + gamma if value < 0.0 else alpha
        variance = OMEGA + weight * value * value + beta * variance
    return out


# --- the recursion ---------------------------------------------------------- #


def shocked(sign: float) -> list[float]:
    rng = random.Random(7)
    returns = [rng.gauss(0.0, 0.01) for _ in range(300)]
    returns[150] = sign * 0.05
    return returns


RECURSION = {"omega": 2e-6, "alpha": 0.08, "beta": 0.9, "mean": 0.0, "seed": 1e-4}


def test_no_leverage_is_the_symmetric_recursion_to_the_bit() -> None:
    returns = shocked(-1.0)
    assert garch_variances(returns, gamma=0.0, **RECURSION) == garch_variances(
        returns, **RECURSION
    )


def test_a_loss_raises_the_next_variance_by_gamma_times_its_square() -> None:
    down = garch_variances(shocked(-1.0), gamma=0.1, **RECURSION)
    up = garch_variances(shocked(1.0), gamma=0.1, **RECURSION)
    assert down[:151] == up[:151], "nothing before the shock may differ"
    assert down[151] - up[151] == pytest.approx(0.1 * 0.05**2, rel=1e-12, abs=0.0)
    # And the gap decays at beta from there: the next residual is the same
    # number on both paths, so only the carried-over level differs.
    assert down[152] - up[152] == pytest.approx(0.9 * (down[151] - up[151]), rel=1e-9, abs=0.0)


def test_a_negative_leverage_term_is_admissible_down_to_minus_alpha() -> None:
    returns = shocked(-1.0)
    reversed_ = garch_variances(returns, gamma=-0.08, **RECURSION)
    assert all(value > 0.0 for value in reversed_)
    # At gamma = -alpha a loss reaches the variance not at all.
    assert reversed_[151] == pytest.approx(2e-6 + 0.9 * reversed_[150], rel=1e-12, abs=0.0)
    with pytest.raises(ValueError, match="alpha \\+ gamma is non-negative"):
        garch_variances(returns, gamma=-0.0801, **RECURSION)


# --- the fit ---------------------------------------------------------------- #


def test_the_symmetric_fit_carries_no_leverage_term() -> None:
    fitted = fit_garch(simulate(0, 1500))
    assert fitted.gamma == 0.0
    assert not fitted.leveraged
    assert fitted.persistence == fitted.alpha + fitted.beta
    assert fitted.downside_alpha == fitted.alpha


def test_the_fit_recovers_the_leverage_term() -> None:
    """Twenty series of 2,000 observations from gamma = 0.12.

    Measured over forty seeds: mean 0.121, standard deviation 0.020, range
    0.072 to 0.156. The mean's band is about three standard errors of a
    twenty-seed mean, and every single estimate has to find a positive term.
    """
    fits = [fit_garch(simulate(seed, 2000), leverage=True) for seed in range(20)]
    assert all(fit.converged and fit.leveraged for fit in fits)
    gammas = [fit.gamma for fit in fits]
    assert 0.106 < math.fsum(gammas) / len(gammas) < 0.134
    assert min(gammas) > 0.05
    betas = [fit.beta for fit in fits]
    assert 0.88 < math.fsum(betas) / len(betas) < 0.92


def test_persistence_counts_half_the_leverage_term() -> None:
    """The long-run variance the fit implies is the variance the path shows.

    With ``alpha + beta`` as the persistence the implied level would be about
    a quarter of the truth here, because the missing ``gamma / 2`` is 0.06 out
    of a gap to one of 0.02.
    """
    returns = simulate(3, 20_000)
    fitted = fit_garch(returns, leverage=True)
    sample = math.fsum(value * value for value in returns) / len(returns)
    assert fitted.persistence == fitted.alpha + 0.5 * fitted.gamma + fitted.beta
    assert fitted.long_run_variance == pytest.approx(sample, rel=0.15)
    symmetric_reading = fitted.omega / (1.0 - fitted.alpha - fitted.beta)
    assert symmetric_reading < 0.5 * sample


def test_the_forecast_after_a_loss_is_higher_than_after_a_gain() -> None:
    fitted = fit_garch(simulate(1, 2000), leverage=True)
    move = 0.03
    loss = fitted.next_variance(fitted.mean - move)
    gain = fitted.next_variance(fitted.mean + move)
    assert loss - gain == pytest.approx(fitted.gamma * move * move, rel=1e-9, abs=0.0)
    assert fitted.risk(last_return=fitted.mean - move).value_at_risk > fitted.risk(
        last_return=fitted.mean + move
    ).value_at_risk


def test_leverage_and_a_fat_tail_are_estimated_together() -> None:
    """Five coordinates, the degrees of freedom last.

    The coordinate after the leverage term is the tail. Reading the wrong one
    would hand the tilt to the degrees of freedom and the other way round,
    and both would still land inside their bounds.
    """
    gammas, degrees = [], []
    for seed in range(8):
        fitted = fit_garch(
            simulate(seed, 2500, degrees=6.0), leverage=True, innovation=Innovation.STUDENT_T
        )
        assert fitted.converged and fitted.degrees_identified
        assert fitted.degrees_of_freedom is not None
        gammas.append(fitted.gamma)
        degrees.append(fitted.degrees_of_freedom)
    assert 0.09 < math.fsum(gammas) / len(gammas) < 0.15
    assert 4.5 < math.fsum(degrees) / len(degrees) < 8.5


def test_variance_targeting_with_leverage_puts_the_level_at_the_sample_variance() -> None:
    returns = simulate(2, 2000)
    fitted = fit_garch(returns, leverage=True, variance_targeting=True)
    centre = math.fsum(returns) / len(returns)
    sample = math.fsum((value - centre) ** 2 for value in returns) / len(returns)
    assert fitted.long_run_variance == pytest.approx(sample, rel=1e-12, abs=0.0)
    assert fitted.gamma > 0.05


# --- the horizon ------------------------------------------------------------ #


def test_the_simulated_horizon_carries_the_leverage_term() -> None:
    """The paths sum to the variance the closed form predicts.

    The closed form leans on the indicator being on half the time, which
    Gaussian draws satisfy. Leaving the term out of the simulation's
    recursion puts the simulated figure 19% below the analytic one here,
    against a seed-to-seed spread of under 1%.
    """
    returns = simulate(4, 2000)
    fitted = fit_garch(returns, leverage=True)
    result = horizon_risk(
        fitted, returns, steps=20, paths=40_000, innovations=Innovations.PARAMETRIC, seed=1
    )
    assert result.additive_volatility == pytest.approx(result.analytic_volatility, rel=0.015)


# --- the test --------------------------------------------------------------- #


def test_symmetric_data_is_not_called_asymmetric_more_than_its_share() -> None:
    """Size, over a hundred symmetric series of 1,000 observations.

    Measured: 9 rejections in these hundred and 12 in the first two hundred,
    against a nominal 5%. Ten or fewer in a hundred is what an exact 5% test
    does 97% of the time. Rejections cluster by seed — five of the first
    thirty — which is why the count is not taken over fewer series.
    """
    verdicts = [
        leverage_test(simulate(seed, 1000, alpha=0.08, gamma=0.0)) for seed in range(100)
    ]
    assert sum(verdict.asymmetric for verdict in verdicts) <= 10
    assert all(verdict.statistic > -1e-6 for verdict in verdicts)


def test_asymmetric_data_is_called_asymmetric() -> None:
    """Power. Measured at 39 of 40 on 1,000 observations from gamma = 0.12."""
    verdicts = [leverage_test(simulate(seed, 1000)) for seed in range(30)]
    assert sum(verdict.asymmetric for verdict in verdicts) >= 27
    assert all(verdict.gamma > 0.0 for verdict in verdicts if verdict.asymmetric)


def test_the_test_matches_the_two_fits_it_compares() -> None:
    returns = simulate(5, 1500)
    verdict = leverage_test(returns, variance_targeting=True, innovation=Innovation.NORMAL)
    symmetric = fit_garch(returns, variance_targeting=True)
    asymmetric = fit_garch(returns, variance_targeting=True, leverage=True)
    assert verdict.symmetric_log_likelihood == symmetric.log_likelihood
    assert verdict.asymmetric_log_likelihood == asymmetric.log_likelihood
    assert verdict.gamma == asymmetric.gamma
    assert verdict.downside_ratio == pytest.approx(
        asymmetric.downside_alpha / asymmetric.alpha, rel=1e-12, abs=0.0
    )


def test_a_gain_with_no_weight_is_an_infinite_ratio() -> None:
    verdict = Leverage(
        statistic=30.0,
        p_value=1e-7,
        gamma=0.15,
        alpha=0.0,
        symmetric_log_likelihood=0.0,
        asymmetric_log_likelihood=15.0,
    )
    assert verdict.asymmetric
    assert verdict.downside_ratio == math.inf


def test_leverage_test_reads_a_mean_it_is_given() -> None:
    returns = simulate(6, 1200)
    verdict = leverage_test(returns, mean=0.0)
    assert verdict.asymmetric_log_likelihood == fit_garch(
        returns, mean=0.0, leverage=True
    ).log_likelihood


# --- the command ------------------------------------------------------------ #


def test_the_command_fits_the_term_when_asked(tmp_path: Path) -> None:
    path = tmp_path / "returns.csv"
    rows = ["date,index"] + [f"d{i},{value!r}" for i, value in enumerate(simulate(8, 1500))]
    path.write_text("\n".join(rows) + "\n")

    def run(*extra: str) -> dict[str, object]:
        stream = io.StringIO()
        code = main(["--json", "volatility", str(path), "--innovation", "normal", *extra], stream)
        assert code == 0
        payload = json.loads(stream.getvalue())
        assert isinstance(payload, dict)
        return payload

    plain = run()
    leveraged = run("--leverage")
    assert plain["leverage"] is False and plain["gamma"] == 0.0
    assert leveraged["leverage"] is True
    assert isinstance(leveraged["gamma"], float) and leveraged["gamma"] > 0.05

    text = io.StringIO()
    assert main(["volatility", str(path), "--innovation", "normal", "--leverage"], text) == 0
    assert "gamma (losses)" in text.getvalue()
