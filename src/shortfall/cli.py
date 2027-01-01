"""Command line interface over a file of returns.

Reads a comma-separated file whose header row names the columns and whose rows
are periodic returns. A first column that is not a number is taken as a date
index and used to label dates in the drawdown output.

The design decision worth stating is about errors. A risk tool reached for by
somebody who is not its author gets pointed at the wrong file, at prices instead
of returns, and at columns of differing length, and the useful response to each
is a sentence saying which — not a traceback through the estimator that happened
to notice. So parsing validates and reports by line number, and the estimators
downstream may assume their input is well formed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from . import __version__
from .backtest import validate
from .bounds import dependence_bounds, normal_loss
from .cleaning import (
    clip_spectrum,
    compare_estimators,
    detection_threshold,
    marchenko_pastur_edges,
)
from .contributions import (
    diversification_ratio,
    effective_bets,
    principal_bets,
    risk_contributions,
    risk_parity,
    volatility_contributions,
)
from .copula import CopulaComparison, Family, Marginal, compare_copulas, copula_risk
from .covariance import ShrinkageTarget, blend, ledoit_wolf, sample_covariance
from .drawdown import calmar, maximum_drawdown, sortino, ulcer_index
from .entropy import (
    mean_view,
    pool,
    probability_view,
    stressed_risk,
    temper,
)
from .expectile import (
    matching_level,
    normal_expectile,
    sample_expectile,
    student_t_expectile,
)
from .extreme import TailMethod, extreme_risk, mean_excess_curve
from .factors import attribute_risk, fit_factor_model
from .historical import historical_risk
from .horizon import Innovations, horizon_risk
from .mixture import (
    DEFAULT_FLOOR,
    fit_mixture,
    horizon_mixture,
    mixture_risk,
    stationary,
)
from .parametric import Distribution, normal_risk, portfolio_risk, student_t_risk
from .quadratic import (
    Exposure,
    cumulants,
    delta_normal_quantile,
    form_support,
    linear_form,
    quadratic_risk,
    standard_form,
)
from .realised import BadBar, Bars, Estimator, realised_volatility, tick_bias_factor
from .saddlepoint import (
    LossPortfolio,
    Obligor,
    SaddlepointError,
    exact_distribution,
    exact_tail,
    normal_tail,
    saddlepoint_shortfall,
    shortfall_contributions,
    tail_probability,
)
from .scoring import compare, fz0_loss, quantile_loss
from .series import Convention, Panel
from .spectral import (
    ExponentialSpectrum,
    PowerSpectrum,
    ShortfallSpectrum,
    Spectrum,
    WangSpectrum,
    check_coherence,
    matching_shift,
    normal_spectral,
    spectral_risk,
    tail_share,
)
from .stress import (
    linear_maximum_loss,
    one_at_a_time,
    radius_for,
    worst_case_scenario,
)
from .volatility import Innovation, fat_tail_test, fit_garch


class InputError(ValueError):
    """The file could not be read as a table of returns."""


@dataclass(frozen=True)
class Table:
    """A parsed returns file."""

    panel: Panel
    #: Row labels, if the file carried a non-numeric first column.
    index: tuple[str, ...] | None


def read_table(path: Path) -> Table:
    """Parse a returns CSV, reporting the line of anything malformed."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise InputError(f"could not read {path}: {error}") from error

    rows = list(csv.reader(text.splitlines()))
    rows = [row for row in rows if row and any(cell.strip() for cell in row)]
    if len(rows) < 2:
        raise InputError(
            f"{path} has {len(rows)} non-empty rows; a returns file needs a header "
            "of column names and at least one row of numbers"
        )
    header = [cell.strip() for cell in rows[0]]
    body = rows[1:]

    # A first column that is not a number in the first data row is a date index.
    dated = bool(body[0]) and not _is_number(body[0][0])
    names = header[1:] if dated else header
    if not names:
        raise InputError(f"{path} has no return columns after the date column")
    if len(set(names)) != len(names):
        raise InputError(f"{path} has duplicate column names: {names}")

    labels: list[str] = []
    columns: list[list[float]] = [[] for _ in names]
    for offset, row in enumerate(body):
        line = offset + 2
        cells = [cell.strip() for cell in row]
        if len(cells) != len(header):
            raise InputError(
                f"{path} line {line} has {len(cells)} fields against {len(header)} "
                "in the header; every row needs a value for every column"
            )
        if dated:
            labels.append(cells[0])
            cells = cells[1:]
        for position, cell in enumerate(cells):
            if not _is_number(cell):
                raise InputError(
                    f"{path} line {line}, column {names[position]!r}: {cell!r} is not a number"
                )
            value = float(cell)
            if math.isnan(value) or math.isinf(value):
                raise InputError(
                    f"{path} line {line}, column {names[position]!r}: {cell!r} is not finite"
                )
            if value <= -1.0:
                raise InputError(
                    f"{path} line {line}, column {names[position]!r}: {value!r} is at "
                    "or below -100%. This file may hold prices rather than returns; "
                    "a simple return of -1 is a total loss and nothing below it is a "
                    "return at all."
                )
            columns[position].append(value)
    _refuse_if_not_returns(path, names, columns)
    panel = Panel.from_columns(dict(zip(names, columns, strict=True)))
    return Table(panel=panel, index=tuple(labels) if dated else None)


def _refuse_if_not_returns(
    path: Path, names: Sequence[str], columns: Sequence[Sequence[float]]
) -> None:
    """Catch a file of prices, or of returns written as percentages.

    Both parse as numbers and both produce confident nonsense — a price series
    read as returns gave a one-day value at risk of 164% before this check
    existed, which is not a number anybody would have queried if it had come out
    merely large rather than absurd.

    The test is the *median* absolute value, not the maximum. A single return
    above 100% is rare but real, and refusing a file for one of them would be
    wrong; half the periods moving more than 100% is not a return series under
    any circumstances. The median ignores the first case and catches the second.
    """
    for name, column in zip(names, columns, strict=True):
        ordered = sorted(abs(value) for value in column)
        middle = ordered[len(ordered) // 2]
        if middle > 1.0:
            raise InputError(
                f"{path}: column {name!r} has a median absolute value of "
                f"{middle:.4g}, so half its periods move by more than 100%. That is "
                "not a return series. If the column holds prices, difference it "
                "first — Panel.from_prices does that; if it holds returns written "
                "as percentages, divide by 100."
            )


def _is_number(cell: str) -> bool:
    try:
        float(cell.strip())
    except ValueError:
        return False
    return True


def parse_weights(text: str | None, panel: Panel) -> list[float]:
    """Weights from a comma-separated list, or equal weights when absent.

    Not normalised. A caller who passes weights summing to 0.8 is holding 20% in
    cash and means it, and quietly scaling that up to one would report the risk
    of a portfolio they do not have.
    """
    if text is None:
        return [1.0 / panel.assets] * panel.assets
    pieces = [piece.strip() for piece in text.split(",") if piece.strip()]
    if len(pieces) != panel.assets:
        raise InputError(
            f"{len(pieces)} weights against {panel.assets} columns in the file; "
            f"the columns are {', '.join(panel.names)}"
        )
    out = []
    for piece in pieces:
        if not _is_number(piece):
            raise InputError(f"{piece!r} is not a number in the weight list")
        out.append(float(piece))
    return out


def covariance_of(
    panel: Panel, *, shrink: bool, target: str | None = None
) -> list[list[float]]:
    """The sample covariance, or the Ledoit-Wolf one when asked for either way.

    Naming a target is asking for shrinkage, so ``--shrink-target`` alone is
    enough; ``--shrink`` alone takes the library's default target.
    """
    if shrink or target is not None:
        if target is None:
            return ledoit_wolf(panel).matrix
        return ledoit_wolf(panel, target=target).matrix
    return sample_covariance(panel)


def fixed_shrinkage(panel: Panel, intensity: float, target: str | None) -> list[list[float]]:
    """The sample blended towards a Ledoit-Wolf target at a stated intensity.

    For a command whose ``--shrink`` takes a number. Passing that number to
    :func:`covariance_of` would read it as a flag, so every nonzero value would
    give the same matrix — the estimated optimum — and the figure typed would
    change nothing.
    """
    if not (0.0 <= intensity <= 1.0):
        raise InputError(f"--shrink is an intensity in [0, 1], got {intensity!r}")
    if intensity == 0.0:
        return sample_covariance(panel)
    estimate = ledoit_wolf(panel) if target is None else ledoit_wolf(panel, target=target)
    return blend(estimate.sample, estimate.target, intensity)


# -- output ------------------------------------------------------------------


def table(rows: Sequence[Sequence[str]], stream: TextIO) -> None:
    """Print rows in aligned columns, first row being the header."""
    if not rows:
        return
    widths = [max(len(str(row[column])) for row in rows) for column in range(len(rows[0]))]
    for position, row in enumerate(rows):
        cells = [
            str(cell).ljust(widths[column]) if column == 0 else str(cell).rjust(widths[column])
            for column, cell in enumerate(row)
        ]
        print("  ".join(cells).rstrip(), file=stream)
        if position == 0:
            print("  ".join("-" * width for width in widths), file=stream)


def percent(value: float) -> str:
    return f"{value * 100:.3f}%"


# -- commands ----------------------------------------------------------------


def command_risk(arguments: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    parsed = read_table(arguments.returns)
    panel = parsed.panel
    weights = parse_weights(arguments.weights, panel)
    covariance = covariance_of(panel, shrink=arguments.shrink, target=arguments.shrink_target)
    risk = portfolio_risk(
        weights,
        covariance,
        confidence=arguments.confidence,
        distribution=Distribution(arguments.distribution),
        degrees=arguments.degrees,
    )
    portfolio = panel.portfolio(weights)
    empirical = historical_risk(portfolio, confidence=arguments.confidence)
    payload = {
        "observations": panel.observations,
        "assets": panel.assets,
        "confidence": arguments.confidence,
        "distribution": risk.distribution.value,
        "volatility": risk.volatility,
        "value_at_risk": risk.value_at_risk,
        "expected_shortfall": risk.expected_shortfall,
        "historical_value_at_risk": empirical.value_at_risk,
        "historical_expected_shortfall": empirical.expected_shortfall,
        "effective_tail_sample": empirical.effective_sample,
    }
    if arguments.json:
        return payload
    print(
        f"{panel.assets} assets over {panel.observations} periods, "
        f"{arguments.confidence:.1%} confidence\n",
        file=stream,
    )
    table(
        [
            ["measure", "assumed", "historical"],
            [
                f"value at risk ({risk.distribution.value})",
                percent(risk.value_at_risk),
                percent(empirical.value_at_risk),
            ],
            [
                "expected shortfall",
                percent(risk.expected_shortfall),
                percent(empirical.expected_shortfall),
            ],
            ["period volatility", percent(risk.volatility), ""],
        ],
        stream,
    )
    print(
        f"\nThe historical tail rests on {empirical.effective_sample:.1f} "
        f"observations of {panel.observations}.",
        file=stream,
    )
    if arguments.periods:
        annual = risk.volatility * math.sqrt(arguments.periods)
        print(f"Annualised volatility {percent(annual)}.", file=stream)
    return payload


def command_contributions(arguments: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    parsed = read_table(arguments.returns)
    panel = parsed.panel
    weights = parse_weights(arguments.weights, panel)
    covariance = covariance_of(panel, shrink=arguments.shrink, target=arguments.shrink_target)
    allocation = (
        volatility_contributions(weights, covariance, names=panel.names)
        if arguments.measure == "volatility"
        else risk_contributions(
            weights,
            covariance,
            confidence=arguments.confidence,
            names=panel.names,
            of_expected_shortfall=arguments.measure == "shortfall",
        )
    )
    payload: dict[str, Any] = {
        "measure": allocation.measure,
        "total": allocation.total,
        "identity_error": allocation.identity_error,
        "positions": [
            {
                "name": name,
                "weight": weight,
                "marginal": marginal,
                "component": component,
                "share": share,
            }
            for name, weight, marginal, component, share in zip(
                allocation.names,
                allocation.weights,
                allocation.marginal,
                allocation.component,
                allocation.percentage,
                strict=True,
            )
        ],
        "diversification_ratio": None,
        "effective_bets": None,
        "principal_bets": principal_bets(weights, covariance).effective_bets,
    }
    if all(weight >= 0.0 for weight in weights):
        payload["diversification_ratio"] = diversification_ratio(weights, covariance)
    if not allocation.has_negative_contribution:
        payload["effective_bets"] = effective_bets(allocation)
    if arguments.json:
        return payload

    rows = [["position", "weight", "marginal", "contribution", "share"]]
    for entry in payload["positions"]:
        rows.append(
            [
                entry["name"],
                f"{entry['weight']:.4f}",
                percent(entry["marginal"]),
                percent(entry["component"]),
                f"{entry['share'] * 100:.1f}%",
            ]
        )
    rows.append(["total", f"{math.fsum(weights):.4f}", "", percent(allocation.total), "100.0%"])
    print(f"Euler allocation of {allocation.measure}\n", file=stream)
    table(rows, stream)
    print(
        f"\nComponents reconcile to the total within {allocation.identity_error:.2e}.",
        file=stream,
    )
    if payload["diversification_ratio"] is not None:
        print(
            f"Diversification ratio {payload['diversification_ratio']:.3f}.",
            file=stream,
        )
    if payload["effective_bets"] is not None:
        print(
            f"Effective bets: {payload['effective_bets']:.2f} over positions, "
            f"{payload['principal_bets']:.2f} over principal components.",
            file=stream,
        )
    else:
        print(
            "A position hedges the rest, so the risk shares are not a distribution "
            "and the bet count over positions is not defined. Over principal "
            f"components it is {payload['principal_bets']:.2f}.",
            file=stream,
        )
    return payload


def command_parity(arguments: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    parsed = read_table(arguments.returns)
    panel = parsed.panel
    covariance = covariance_of(panel, shrink=arguments.shrink, target=arguments.shrink_target)
    result = risk_parity(covariance, names=panel.names)
    payload = {
        "weights": dict(zip(result.names, result.weights, strict=True)),
        "sweeps": result.sweeps,
        "budget_error": result.budget_error,
        "converged": result.converged,
        "volatility": result.allocation.total,
    }
    if arguments.json:
        return payload
    rows = [["position", "weight", "risk share"]]
    for name, weight, share in zip(
        result.names, result.weights, result.allocation.percentage, strict=True
    ):
        rows.append([name, f"{weight:.4f}", f"{share * 100:.2f}%"])
    print("Equal risk contribution weights\n", file=stream)
    table(rows, stream)
    print(
        f"\nConverged in {result.sweeps} sweeps; the worst risk share is "
        f"{result.budget_error:.2e} from its budget.",
        file=stream,
    )
    print(f"Portfolio volatility {percent(result.allocation.total)}.", file=stream)
    return payload


def _gamma_matrix(
    arguments: argparse.Namespace, size: int, *, optional: bool = False
) -> list[list[float]]:
    """Read the second-derivative matrix, from a file or from its diagonal.

    With ``optional`` set, giving neither means a book with no curvature. That
    is a real book rather than an omission for the worst-case command, where
    the linear case is the one the quadratic answer is being compared against.
    """
    if arguments.gamma is None and arguments.gamma_diagonal is None and optional:
        return [[0.0] * size for _ in range(size)]
    if (arguments.gamma is None) == (arguments.gamma_diagonal is None):
        raise InputError("give exactly one of --gamma and --gamma-diagonal")
    if arguments.gamma_diagonal is not None:
        values = [float(piece) for piece in arguments.gamma_diagonal.split(",")]
        if len(values) != size:
            raise InputError(
                f"the gamma diagonal has {len(values)} entries and the returns file "
                f"has {size} columns"
            )
        return [
            [values[row] if row == column else 0.0 for column in range(size)]
            for row in range(size)
        ]
    rows: list[list[float]] = []
    with Path(arguments.gamma).open(newline="") as handle:
        for line in csv.reader(handle):
            if not line or not line[0].strip():
                continue
            rows.append([float(cell) for cell in line])
    if len(rows) != size or any(len(row) != size for row in rows):
        raise InputError(
            f"the gamma file is not {size} by {size}, which is what the returns file "
            "describes"
        )
    return rows


def command_curvature(arguments: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    """Second-order risk, beside the delta-only number it replaces.

    The comparison is the command. A delta-only model charges or credits the
    book's theta and drops the gamma the theta paid for, so on a long-gamma book
    it quotes a loss larger than the book's own worst case and on a short-gamma
    book it can quote no loss at all. Both numbers are printed with the floor
    between them, which is the only arrangement in which the error is obvious.
    """
    parsed = read_table(arguments.returns)
    panel = parsed.panel
    covariance = covariance_of(panel, shrink=arguments.shrink, target=arguments.shrink_target)
    size = len(panel.names)
    delta = [float(piece) for piece in arguments.delta.split(",")]
    if len(delta) != size:
        raise InputError(
            f"the delta vector has {len(delta)} entries and the returns file has "
            f"{size} columns"
        )
    gamma = _gamma_matrix(arguments, size)
    bare = standard_form(Exposure(delta=delta, gamma=gamma), covariance)
    constant = (
        -0.5 * sum(bare.curvature) if arguments.theta_funded else arguments.theta
    )
    form = standard_form(Exposure(delta=delta, gamma=gamma, constant=constant), covariance)
    risk = quadratic_risk(form, arguments.confidence)
    linear = -delta_normal_quantile(form, 1.0 - arguments.confidence)
    low, high = form_support(form)
    variance_share = cumulants(linear_form(form), 2)[1] / cumulants(form, 2)[1]

    payload: dict[str, Any] = {
        "constant": constant,
        "curvature": list(form.curvature),
        "cumulants": list(risk.cumulants),
        "skewness": risk.skewness,
        "excess_kurtosis": risk.excess_kurtosis,
        "linear_variance_share": variance_share,
        "worst_case": None if low == -math.inf else -low,
        "best_case": None if high == math.inf else high,
        "confidence": arguments.confidence,
        "value_at_risk": risk.value_at_risk,
        "expected_shortfall": risk.expected_shortfall,
        "delta_normal_value_at_risk": linear,
        "delta_normal_exceeds_worst_case": linear > risk.floor,
    }
    if arguments.json:
        return payload

    print(f"Second-order risk at {arguments.confidence:.4%} confidence\n", file=stream)
    rows = [["quantity", "value"]]
    rows.append(["value at risk", percent(risk.value_at_risk)])
    rows.append(["expected shortfall", percent(risk.expected_shortfall)])
    rows.append(
        ["worst case", "unbounded" if low == -math.inf else percent(-low)]
    )
    rows.append(["delta-normal value at risk", percent(linear)])
    rows.append(["skewness", f"{risk.skewness:+.4f}"])
    rows.append(["excess kurtosis", f"{risk.excess_kurtosis:+.4f}"])
    rows.append(["share of variance from delta", f"{variance_share:.2%}"])
    table(rows, stream)
    if payload["delta_normal_exceeds_worst_case"]:
        print(
            f"\nThe delta-only number is {linear / risk.floor:.2f} times a loss the "
            "book cannot sustain: it charges the theta and drops the gamma the theta "
            "paid for.",
            file=stream,
        )
    elif linear < risk.value_at_risk:
        nothing = (
            " It is negative, so it reports no loss at all at this confidence."
            if linear < 0.0
            else ""
        )
        share = linear / risk.value_at_risk if risk.value_at_risk > 0.0 else float("nan")
        print(
            f"\nThe delta-only number is {share:.2f} of the second-order one: the book "
            "is short gamma, and the model has credited it the theta and dropped what "
            f"the theta was paid for.{nothing}",
            file=stream,
        )
    return payload


def command_drawdown(arguments: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    parsed = read_table(arguments.returns)
    panel = parsed.panel
    weights = parse_weights(arguments.weights, panel)
    portfolio = panel.portfolio(weights)
    # The index labels valuations, of which there is one more than there are
    # returns; the file's labels mark the returns, so the first valuation is
    # named for where the path started rather than for a date that exists.
    labels = ["start", *parsed.index] if parsed.index is not None else None
    worst = maximum_drawdown(portfolio, index=labels)
    payload: dict[str, Any] = {
        "maximum_drawdown": worst.depth,
        "peak": str(worst.peak_label),
        "trough": str(worst.trough_label),
        "recovery": None if not worst.recovered else str(worst.recovery_label),
        "recovery_periods": worst.recovery_periods,
        "underwater_periods": worst.underwater_periods,
        "gain_needed_to_recover": worst.recovery_return,
        "ulcer_index": ulcer_index(portfolio),
        "cumulative_return": portfolio.cumulative(),
    }
    if arguments.periods:
        payload["annualised_return"] = portfolio.annualised_return(arguments.periods)
        payload["annualised_volatility"] = portfolio.annualised_volatility(arguments.periods)
        if worst.depth > 0.0:
            payload["calmar"] = calmar(portfolio, arguments.periods)
        try:
            payload["sortino"] = sortino(portfolio, arguments.periods)
        except ValueError:
            payload["sortino"] = None
    if arguments.json:
        return payload

    print("Path statistics\n", file=stream)
    rows = [
        ["statistic", "value"],
        ["cumulative return", percent(payload["cumulative_return"])],
        ["maximum drawdown", percent(worst.depth)],
        ["peak", str(worst.peak_label)],
        ["trough", str(worst.trough_label)],
        [
            "recovery",
            str(worst.recovery_label) if worst.recovered else "not within the sample",
        ],
        ["periods under water", str(worst.underwater_periods)],
        ["gain needed to recover", percent(worst.recovery_return)],
        ["ulcer index", percent(payload["ulcer_index"])],
    ]
    if arguments.periods:
        rows.append(["annualised return", percent(payload["annualised_return"])])
        rows.append(["annualised volatility", percent(payload["annualised_volatility"])])
        if "calmar" in payload:
            rows.append(["Calmar", f"{payload['calmar']:.3f}"])
        if payload.get("sortino") is not None:
            rows.append(["Sortino", f"{payload['sortino']:.3f}"])
    table(rows, stream)
    if not worst.recovered:
        print(
            "\nThe worst drawdown had not recovered by the end of the sample, so its "
            "recovery time is unknown rather than zero.",
            file=stream,
        )
    return payload


def command_factors(arguments: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    parsed = read_table(arguments.returns)
    factors = read_table(arguments.factors)
    panel = parsed.panel
    if panel.observations != factors.panel.observations:
        raise InputError(
            f"{arguments.returns} has {panel.observations} rows and "
            f"{arguments.factors} has {factors.panel.observations}; a factor model "
            "needs them aligned"
        )
    weights = parse_weights(arguments.weights, panel)
    model = fit_factor_model(panel, factors.panel)
    attribution = attribute_risk(weights, model)
    first, second, worst = model.worst_residual_correlation()
    payload = {
        "total": attribution.total,
        "factor_volatility": attribution.factor_volatility,
        "specific_volatility": attribution.specific_volatility,
        "factor_share": attribution.factor_share,
        "identity_error": attribution.identity_error,
        "exposures": dict(zip(model.factor_names, attribution.exposures, strict=True)),
        "components": dict(zip(model.factor_names, attribution.components, strict=True)),
        "worst_residual_correlation": {
            "assets": [first, second],
            "value": worst,
        },
    }
    if arguments.json:
        return payload

    print("Exposures\n", file=stream)
    rows: list[list[str]] = [["asset", *model.factor_names, "R-squared", "specific"]]
    for name in model.asset_names:
        fit = model.regression(name)
        rows.append(
            [
                name,
                *[f"{value:.3f}" for value in fit.betas],
                f"{fit.r_squared:.3f}",
                percent(fit.specific_volatility),
            ]
        )
    table(rows, stream)

    print("\nRisk attribution\n", file=stream)
    rows = [["source", "exposure", "contribution", "share"]]
    for name, exposure, component in zip(
        model.factor_names, attribution.exposures, attribution.components, strict=True
    ):
        rows.append(
            [
                name,
                f"{exposure:.4f}",
                percent(component),
                f"{component / attribution.total * 100:.1f}%",
            ]
        )
    rows.append(
        [
            "specific",
            "",
            percent(attribution.specific_contribution),
            f"{attribution.specific_contribution / attribution.total * 100:.1f}%",
        ]
    )
    rows.append(["total", "", percent(attribution.total), "100.0%"])
    table(rows, stream)
    print(
        f"\nThe factors explain {attribution.factor_share:.1%} of the variance; the "
        f"parts reconcile within {attribution.identity_error:.2e}.",
        file=stream,
    )
    print(
        f"Largest residual correlation: {first} against {second}, {worst:+.3f}. "
        + (
            "Large enough that the diagonal specific-risk assumption is doing real "
            "work here, and the implied covariance understates how much those two "
            "move together."
            if abs(worst) > 0.3
            else "Small enough for the diagonal specific-risk assumption to be tenable."
        ),
        file=stream,
    )
    return payload


def command_validate(arguments: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    """Score a forecast series against what actually happened.

    The file is a different shape from every other command's: one row per
    period carrying the realised return and the forecast that was made *for*
    that period, rather than a panel of asset returns. A forecast series is
    one-step-ahead, so no offsetting happens here — whoever built the file
    lined it up, and getting that wrong is the single easiest way to make a
    broken model look fine.
    """
    parsed = read_table(arguments.forecasts)
    panel = parsed.panel
    columns = list(panel.names)
    required = [arguments.returns_column, arguments.var_column]
    missing = [name for name in required if name not in columns]
    if missing:
        raise InputError(
            f"{arguments.forecasts} has no column named {missing[0]!r}. It has "
            f"{', '.join(repr(name) for name in columns)}. Name the columns with "
            "--returns-column and --var-column if they are called something else."
        )
    observed = list(panel[arguments.returns_column].values)
    value_at_risk = list(panel[arguments.var_column].values)
    shortfalls: list[float] | None = None
    if arguments.es_column is not None:
        if arguments.es_column not in columns:
            raise InputError(f"{arguments.forecasts} has no column named {arguments.es_column!r}")
        shortfalls = list(panel[arguments.es_column].values)

    result = validate(
        observed,
        value_at_risk,
        confidence=arguments.confidence,
        expected_shortfall=shortfalls,
        distribution=Distribution(arguments.distribution),
        degrees=arguments.degrees,
        replications=arguments.replications,
        seed=arguments.seed,
    )
    breaches = result.exceedances
    payload: dict[str, Any] = {
        "observations": breaches.observations,
        "breaches": breaches.count,
        "expected_breaches": breaches.expected,
        "breach_rate": breaches.rate,
        "confidence": arguments.confidence,
        "tests": {
            test.name: {
                "statistic": test.statistic,
                "degrees_of_freedom": test.degrees_of_freedom,
                "p_value": test.p_value,
                "advisory": test.advisory,
            }
            for test in (result.unconditional, result.independence, result.conditional)
        },
        "traffic_light": {
            "zone": result.traffic_light.zone.value,
            "cumulative_probability": result.traffic_light.cumulative_probability,
            "plus_factor": result.traffic_light.plus_factor,
        },
        "rejected_at_5_percent": list(result.rejected_at(0.05)),
        "warnings": list(result.warnings),
    }
    if result.expected_shortfall is not None:
        payload["expected_shortfall"] = {
            "conditional": result.expected_shortfall.conditional,
            "unconditional": result.expected_shortfall.unconditional,
            "conditional_p_value": result.expected_shortfall.conditional_p_value,
            "unconditional_p_value": result.expected_shortfall.unconditional_p_value,
            "replications": result.expected_shortfall.replications,
            "direction": result.expected_shortfall.direction,
        }
    if arguments.json:
        return payload

    print("Risk model validation\n", file=stream)
    rows = [
        ["quantity", "value"],
        ["observations", str(breaches.observations)],
        ["breaches", str(breaches.count)],
        ["expected breaches", f"{breaches.expected:.2f}"],
        ["breach rate", percent(breaches.rate)],
        ["traffic light", result.traffic_light.zone.value],
    ]
    if result.traffic_light.plus_factor is not None:
        rows.append(["capital add-on", f"{result.traffic_light.plus_factor:.2f}"])
    table(rows, stream)

    print("", file=stream)
    test_rows = [["test", "statistic", "p-value", "verdict"]]
    for test in (result.unconditional, result.independence, result.conditional):
        verdict = "rejected" if test.rejects_at(0.05) else "not rejected"
        if test.advisory:
            verdict += " (advisory)"
        test_rows.append([test.name, f"{test.statistic:.4f}", f"{test.p_value:.4f}", verdict])
    table(test_rows, stream)

    for test in (result.unconditional, result.independence):
        print(f"\n{test.name}: {test.interpretation}", file=stream)

    if result.expected_shortfall is not None:
        found = result.expected_shortfall
        print(
            f"\nExpected shortfall: test 1 {found.conditional:+.4f}, "
            f"test 2 {found.unconditional:+.4f}"
            + (
                f" (p = {found.unconditional_p_value:.4f} from {found.replications} replications)"
                if found.unconditional_p_value is not None
                else " — pass --replications for a p-value"
            ),
            file=stream,
        )
        print(f"  {found.direction}", file=stream)

    for warning in result.warnings:
        print(f"\nNote: {warning}", file=stream)
    return payload


def command_volatility(arguments: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    """Fit a conditional volatility model and report what it implies.

    Takes the same returns file every other command does, and a column to fit.
    The forecast series it prints is the one `validate` scores, which is the
    pairing the model exists for.
    """
    parsed = read_table(arguments.returns)
    panel = parsed.panel
    names = list(panel.names)
    if arguments.column is not None:
        if arguments.column not in names:
            raise InputError(
                f"{arguments.returns} has no column named {arguments.column!r}. It has "
                f"{', '.join(repr(name) for name in names)}."
            )
        values = list(panel[arguments.column].values)
        label = arguments.column
    elif len(names) == 1:
        values = list(panel.column(0).values)
        label = names[0]
    else:
        weights = parse_weights(arguments.weights, panel)
        values = list(panel.portfolio(weights).values)
        label = "portfolio"

    choice = str(arguments.innovation)
    verdict = None
    if choice == "auto":
        # The whole reason to test rather than always fit the fatter tail: a
        # series with thin innovations gets its degrees of freedom estimated
        # anyway, lands somewhere arbitrary and large, and the quantile that
        # comes out is very slightly too wide for no reason anybody asked for.
        verdict = fat_tail_test(values, variance_targeting=arguments.variance_targeting)
        innovation = Innovation.STUDENT_T if verdict.fat else Innovation.NORMAL
    else:
        innovation = Innovation(choice)

    fitted = fit_garch(
        values,
        variance_targeting=arguments.variance_targeting,
        strict=False,
        innovation=innovation,
        leverage=bool(arguments.leverage),
    )
    conditional = fitted.risk(confidence=arguments.confidence, last_return=values[-1])
    kurtosis = fitted.implied_excess_kurtosis
    horizon = int(arguments.horizon)
    payload: dict[str, Any] = {
        "series": label,
        "observations": fitted.observations,
        "omega": fitted.omega,
        "alpha": fitted.alpha,
        "beta": fitted.beta,
        # Zero rather than absent without --leverage, so a reader comparing two
        # runs sees the term both times. "leverage" says whether it was fitted.
        "gamma": fitted.gamma,
        "leverage": fitted.leveraged,
        "persistence": fitted.persistence,
        "halfLife": fitted.half_life,
        "longRunVolatility": fitted.long_run_volatility,
        "currentVolatility": fitted.volatilities[-1],
        "nextVolatility": math.sqrt(fitted.next_variance(values[-1])),
        "logLikelihood": fitted.log_likelihood,
        "iterations": fitted.iterations,
        "converged": fitted.converged,
        "varianceTargeted": fitted.variance_targeted,
        "horizon": horizon,
        "horizonVolatility": math.sqrt(fitted.horizon_variance(horizon, last_return=values[-1])),
        "squareRootOfTimeRatio": fitted.scaling_against_square_root_of_time(
            horizon, last_return=values[-1]
        ),
        "innovation": fitted.innovation.value,
        "degreesOfFreedom": fitted.degrees_of_freedom if fitted.degrees_identified else None,
        # None rather than the number when the fourth moment does not exist.
        # `6 / (v - 4)` is genuinely infinite at four degrees of freedom or
        # below, and a fit landing there is not exotic — it happens on any
        # series fat enough to be worth this model. `json.dumps` writes bare
        # `Infinity` for it, which is not JSON, and a strict parser rejects the
        # whole document rather than that one field.
        "impliedExcessKurtosis": (
            kurtosis if fitted.degrees_identified and math.isfinite(kurtosis) else None
        ),
        "confidence": arguments.confidence,
        "valueAtRisk": conditional.value_at_risk,
        "expectedShortfall": conditional.expected_shortfall,
    }
    if arguments.paths:
        simulated = horizon_risk(
            fitted,
            values,
            steps=horizon,
            confidence=arguments.confidence,
            paths=int(arguments.paths),
            innovations=Innovations(arguments.draw),
            seed=arguments.seed,
            convention=Convention(arguments.convention),
        )
        payload["horizonRisk"] = {
            "paths": simulated.paths,
            "draw": arguments.draw,
            "seed": arguments.seed,
            "valueAtRisk": simulated.value_at_risk,
            "expectedShortfall": simulated.expected_shortfall,
            "standardError": simulated.standard_error,
            "relativeStandardError": simulated.relative_standard_error,
            "simulatedVolatility": simulated.simulated_volatility,
            "analyticVolatility": simulated.analytic_volatility,
            "additiveVolatility": simulated.additive_volatility,
            "volatilityAgainstSquareRootOfTime": (simulated.scaling_against_square_root_of_time),
            "quantileAgainstSquareRootOfTime": (simulated.quantile_against_square_root_of_time),
            "convention": simulated.convention.value,
            "additiveValueAtRisk": simulated.additive_risk.value_at_risk,
            "additiveExpectedShortfall": simulated.additive_risk.expected_shortfall,
            "compoundingFactor": simulated.compounding_factor,
            "lossAgainstSquareRootOfTime": simulated.loss_against_square_root_of_time,
            "ruinedPaths": simulated.ruined_paths,
        }
    if verdict is not None:
        payload["fatTail"] = {
            "statistic": verdict.statistic,
            "pValue": verdict.p_value,
            "degreesOfFreedom": verdict.degrees_of_freedom if verdict.identified else None,
            "identified": verdict.identified,
            "fat": verdict.fat,
        }
    if arguments.json:
        return payload

    print(f"Conditional volatility — {label}\n", file=stream)
    ratio = payload["squareRootOfTimeRatio"]
    rows = [
        ["parameter", "value"],
        ["observations", str(fitted.observations)],
        ["omega", f"{fitted.omega:.6g}"],
        ["alpha", f"{fitted.alpha:.4f}"],
        *([["gamma (losses)", f"{fitted.gamma:.4f}"]] if fitted.leveraged else []),
        ["beta", f"{fitted.beta:.4f}"],
        ["persistence", f"{fitted.persistence:.4f}"],
        ["half-life (periods)", f"{fitted.half_life:.1f}"],
        ["long-run volatility", percent(fitted.long_run_volatility)],
        ["current volatility", percent(fitted.volatilities[-1])],
        ["one step ahead", percent(payload["nextVolatility"])],
        [f"{horizon} periods ahead", percent(payload["horizonVolatility"])],
        ["against square-root-of-time", f"{ratio:.4f}"],
        ["log likelihood", f"{fitted.log_likelihood:.2f}"],
        ["converged", "yes" if fitted.converged else "NO"],
        ["innovation", fitted.innovation.value],
        [
            "degrees of freedom",
            f"{fitted.degrees_of_freedom:.2f}" if fitted.degrees_identified else "not identified",
        ],
        [f"value at risk ({arguments.confidence:.1%})", percent(conditional.value_at_risk)],
        ["expected shortfall", percent(conditional.expected_shortfall)],
    ]
    table(rows, stream)
    direction = "overstates" if ratio < 1.0 else "understates"
    print(
        f"\nScaling today's volatility by the square root of {horizon} "
        f"{direction} the horizon figure by {abs(1.0 - ratio):.1%}, because the "
        "process mean-reverts towards its long-run level and an exponentially "
        "weighted estimate has no long-run level to revert to.",
        file=stream,
    )
    if verdict is not None:
        if verdict.fat:
            print(
                f"\nThe innovations are fat-tailed: the likelihood ratio against "
                f"normal innovations is {verdict.statistic:.1f} on one degree of "
                f"freedom (p = {verdict.p_value:.2g}), at "
                f"{verdict.degrees_of_freedom:.1f} degrees of freedom. The figures "
                "above use that tail. Read against a normal quantile the same "
                "volatility would have given a smaller number.",
                file=stream,
            )
        else:
            print(
                f"\nNo fat tail was found in the innovations (likelihood ratio "
                f"{verdict.statistic:.2f}, p = {verdict.p_value:.2g}), so the "
                "figures above assume normal ones. The p-value is conservative: "
                "the null sits on the boundary of the parameter space, which makes "
                "it about twice the true probability.",
                file=stream,
            )
    if arguments.paths:
        simulated = horizon_risk(
            fitted,
            values,
            steps=horizon,
            confidence=arguments.confidence,
            paths=int(arguments.paths),
            innovations=Innovations(arguments.draw),
            seed=arguments.seed,
            convention=Convention(arguments.convention),
        )
        print(
            f"\nHorizon risk over {horizon} periods, from "
            f"{simulated.paths:,} simulated paths ({arguments.draw} innovations)\n",
            file=stream,
        )
        table(
            [
                ["figure", "value"],
                [
                    f"value at risk ({arguments.confidence:.1%})",
                    f"{percent(simulated.value_at_risk)} +/- {percent(simulated.standard_error)}",
                ],
                ["expected shortfall", percent(simulated.expected_shortfall)],
                ["simulated volatility", percent(simulated.simulated_volatility)],
                ["analytic volatility (of the sum)", percent(simulated.analytic_volatility)],
                [
                    "volatility vs square-root-of-time",
                    f"{simulated.scaling_against_square_root_of_time:.4f}",
                ],
                [
                    "quantile vs square-root-of-time",
                    f"{simulated.quantile_against_square_root_of_time:.4f}",
                ],
                [
                    "value at risk if the periods were added",
                    percent(simulated.additive_risk.value_at_risk),
                ],
                ["compounding factor", f"{simulated.compounding_factor:.4f}"],
                [
                    "loss vs square-root-of-time",
                    f"{simulated.loss_against_square_root_of_time:.4f}",
                ],
            ],
            stream,
        )
        print(
            "\nThe two comparisons above disagree, and the sign of the "
            "disagreement is not a constant — which is the reason to simulate "
            "rather than scale. Two effects pull against each other. The "
            "variance path is stochastic rather than its own expectation, so a "
            "large draw early raises the variance for every remaining step and "
            "the total is leptokurtic even when each innovation is normal; that "
            "pushes the quantile above the scaled figure. And summing the "
            "horizon's innovations pulls the total towards normality, while the "
            "one-step quantile keeps the whole of the innovation's own tail; "
            "that pushes it below. Measured over ten samples at ten steps, the "
            "quantile averaged 1.07 times the scaled figure under normal "
            "innovations and exceeded it on all ten; under a fitted tail near "
            "four and a half degrees of freedom it averaged 0.99 and exceeded it "
            "on four of ten. So the direction is dependable in one case and not "
            "in the other, and no multiplier on a scaled volatility is even "
            "consistently wrong.",
            file=stream,
        )
        print(
            f"\nBoth of those ratios are statements about the sum of the "
            f"periods, because that is what scaling by the square root of "
            f"{horizon} is arithmetic about. The loss row is the one in the "
            f"convention the returns were read under: these were taken as "
            f"{arguments.convention} returns, so the horizon return is "
            + (
                "their product, and the summed figure above it is what adding "
                "them would have given — larger, because compounding is "
                "gentler than addition in the loss direction. Pass "
                "--convention log if the file holds log returns, which makes "
                "the two the same number."
                if simulated.convention is Convention.SIMPLE
                else "their sum, which makes the two figures the same number "
                "and the compounding factor exactly one. Note that a log loss "
                "is not a loss of the position: a horizon log return of -0.20 "
                "is -18.1% of it."
            ),
            file=stream,
        )

    if not fitted.converged:
        print(
            "\nThe optimiser did not converge. The parameters above are the best "
            "point it reached and should not be read as a fit; try "
            "--variance-targeting, which removes the worst-determined parameter "
            "from the search.",
            file=stream,
        )
    return payload


def command_tail(arguments: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    """Fit a generalised Pareto above a threshold and read the far tail off it.

    The command that answers a confidence the other commands cannot. `risk`
    fits a shape to the whole sample and `validate` scores one-step forecasts;
    neither has anything to say at 99.9% on a few years of daily data, because
    the answer there is two observations under one route and an extrapolation of
    the body under the other.
    """
    parsed = read_table(arguments.returns)
    panel = parsed.panel
    names = list(panel.names)
    if arguments.column is not None:
        if arguments.column not in names:
            raise InputError(
                f"{arguments.returns} has no column named {arguments.column!r}. It has "
                f"{', '.join(repr(name) for name in names)}."
            )
        values = list(panel[arguments.column].values)
        label = arguments.column
    elif len(names) == 1:
        values = list(panel.column(0).values)
        label = names[0]
    else:
        weights = parse_weights(arguments.weights, panel)
        values = list(panel.portfolio(weights).values)
        label = "portfolio"

    estimate = extreme_risk(
        values,
        confidence=arguments.confidence,
        tail_fraction=arguments.tail_fraction,
        threshold=arguments.threshold,
        method=TailMethod(arguments.method),
    )
    fit = estimate.fit
    historical = historical_risk(values, confidence=arguments.confidence)
    payload: dict[str, Any] = {
        "series": label,
        "observations": fit.observations,
        "method": fit.method.value,
        "threshold": fit.threshold,
        "exceedances": fit.exceedances,
        "shape": fit.shape,
        "scale": fit.scale,
        "shapeStandardError": fit.shape_standard_error,
        "scaleStandardError": fit.scale_standard_error,
        "logLikelihood": fit.log_likelihood,
        "upperEndpoint": fit.upper_endpoint,
        "lowestConfidence": fit.lowest_confidence,
        "confidence": arguments.confidence,
        "valueAtRisk": estimate.value_at_risk,
        "expectedShortfall": estimate.expected_shortfall,
        "observedBeyond": estimate.observed_beyond,
        "isExtrapolated": estimate.is_extrapolated,
        "historicalValueAtRisk": historical.value_at_risk,
        "historicalTailObservations": historical.tail_observations,
    }
    if arguments.curve:
        payload["meanExcess"] = [
            {
                "threshold": point.threshold,
                "exceedances": point.exceedances,
                "meanExcess": point.mean_excess,
                "standardError": point.standard_error,
            }
            for point in mean_excess_curve([-value for value in values], points=arguments.curve)
        ]
    if arguments.json:
        return payload

    print(f"Fitted tail — {label}\n", file=stream)
    rows = [
        ["parameter", "value"],
        ["observations", str(fit.observations)],
        ["method", fit.method.value.replace("_", " ")],
        ["threshold (loss)", percent(fit.threshold)],
        ["exceedances", f"{fit.exceedances} ({fit.exceedance_probability:.2%})"],
        [
            "shape",
            f"{fit.shape:+.4f}"
            + (
                f" +/- {fit.shape_standard_error:.4f}"
                if fit.shape_standard_error is not None
                else ""
            ),
        ],
        [
            "scale",
            f"{fit.scale:.6g}"
            + (
                f" +/- {fit.scale_standard_error:.6g}"
                if fit.scale_standard_error is not None
                else ""
            ),
        ],
        ["log likelihood", f"{fit.log_likelihood:.2f}"],
        [
            "largest possible loss",
            percent(fit.upper_endpoint) if fit.upper_endpoint is not None else "unbounded",
        ],
        [f"value at risk ({arguments.confidence:.3%})", percent(estimate.value_at_risk)],
        [
            "expected shortfall",
            percent(estimate.expected_shortfall)
            if estimate.expected_shortfall is not None
            else "no finite mean",
        ],
        ["historical value at risk", percent(historical.value_at_risk)],
        ["observations beyond the estimate", str(estimate.observed_beyond)],
    ]
    table(rows, stream)
    if estimate.is_extrapolated:
        print(
            f"\nNothing in the sample is as bad as this figure, which is what the "
            f"estimator is for and also the reason to be careful with it: "
            f"{fit.exceedances} exceedances are deciding what happens beyond all "
            f"{fit.observations} observations. The historical figure beside it "
            f"cannot exceed the worst loss in the file and is reported from "
            f"{historical.tail_observations} observation(s).",
            file=stream,
        )
    if fit.upper_endpoint is not None:
        print(
            "\nThe fitted shape is negative, so the tail ends. A bounded loss "
            "from market data is more often a threshold set inside the body than "
            "a finding; raise --tail-fraction's exceedance count or set "
            "--threshold from the mean excess curve before quoting it.",
            file=stream,
        )
    if arguments.curve:
        print("\nMean excess against threshold\n", file=stream)
        table(
            [["threshold", "exceedances", "mean excess", "standard error"]]
            + [
                [
                    percent(point["threshold"]),
                    str(point["exceedances"]),
                    percent(point["meanExcess"]),
                    percent(point["standardError"]),
                ]
                for point in payload["meanExcess"]
            ],
            stream,
        )
        print(
            "\nA generalised Pareto has a mean excess that is linear in the "
            "threshold, with slope shape/(1 - shape). So the threshold to fit "
            "above is where the curve straightens out, and the standard errors "
            "are there because successive points share nearly all of their data "
            "and the curve is far smoother than its points are independent.",
            file=stream,
        )
    return payload


#: The ``--family`` value that fits every family and keeps the best likelihood.
BEST_FAMILY = "best"


def _print_comparison(comparison: CopulaComparison, stream: TextIO) -> None:
    best = comparison.best.log_likelihood
    table(
        [
            ["family", "parameters", "log-likelihood", "behind the best"],
            *[
                [
                    _COPULA_LABELS[entry.family],
                    f"{entry.parameters}",
                    f"{entry.log_likelihood:.1f}",
                    "" if entry is comparison.best else f"{best - entry.log_likelihood:.1f}",
                ]
                for entry in comparison.fits
            ],
        ],
        stream,
    )
    for refused, reason in comparison.refused:
        print(f"{_COPULA_LABELS[refused]} not fitted: {reason}", file=stream)
    print(
        f"\nChosen by copula likelihood: {_COPULA_LABELS[comparison.best.family]}. "
        f"The likelihoods are not penalised for their parameter counts, which come "
        f"from rank inversions rather than from the likelihood; the counts are shown "
        f"so a penalty can be applied by eye. The premium below cannot make this "
        f"choice: a one-tail family reports one whether or not the data has a crash "
        f"tail.\n",
        file=stream,
    )


_COPULA_LABELS: dict[Family, str] = {
    Family.GAUSSIAN: "Gaussian",
    Family.STUDENT_T: "Student-t",
    Family.CLAYTON: "Clayton",
    Family.GUMBEL: "Gumbel",
}


def command_copula(arguments: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    parsed = read_table(arguments.returns)
    panel = parsed.panel
    weights = parse_weights(arguments.weights, panel)
    comparison: CopulaComparison | None = None
    degrees_of_freedom = arguments.degrees
    if arguments.family == BEST_FAMILY:
        if arguments.degrees is not None:
            raise ValueError(
                "--degrees fixes the t copula's degrees of freedom, and --family best "
                "fits every family to choose between them; pass --family student_t "
                "to fix them"
            )
        comparison = compare_copulas(panel)
        family = comparison.best.family
        # The winner is fitted already; hand its degrees of freedom on rather
        # than running the profile search a second time.
        degrees_of_freedom = comparison.best.degrees_of_freedom
    else:
        family = Family(arguments.family)
    result = copula_risk(
        panel,
        weights,
        confidence=arguments.confidence,
        family=family,
        marginal=Marginal(arguments.marginal),
        degrees_of_freedom=degrees_of_freedom,
        paths=arguments.paths,
        seed=arguments.seed,
    )
    fitted = result.copula
    pairs = fitted.tail_dependence()
    payload: dict[str, Any] = {
        "observations": panel.observations,
        "assets": panel.assets,
        "confidence": arguments.confidence,
        "family": fitted.family.value,
        "marginal": result.marginal.value,
        "paths": result.paths,
        "degrees_of_freedom": fitted.degrees_of_freedom,
        "parameter": fitted.parameter,
        "likelihood_ratio": fitted.likelihood_ratio,
        "projected": fitted.projected,
        "value_at_risk": result.value_at_risk,
        "expected_shortfall": result.expected_shortfall,
        "standard_error": result.standard_error,
        "gaussian_value_at_risk": result.gaussian_value_at_risk,
        "gaussian_expected_shortfall": result.gaussian_expected_shortfall,
        "tail_dependence": [
            {
                "first": pair.first,
                "second": pair.second,
                "correlation": pair.correlation,
                "coefficient": pair.coefficient,
                "lower_tail": pair.lower_tail,
                "upper_tail": pair.upper_tail,
            }
            for pair in pairs
        ],
    }
    if fitted.family is not Family.GAUSSIAN:
        payload["tail_dependence_premium"] = result.tail_dependence_premium
    if comparison is not None:
        payload["comparison"] = [
            {
                "family": entry.family.value,
                "log_likelihood": entry.log_likelihood,
                "parameters": entry.parameters,
                "degrees_of_freedom": entry.degrees_of_freedom,
                "parameter": entry.parameter,
            }
            for entry in comparison.fits
        ]
        payload["comparison_margin"] = comparison.margin
        payload["comparison_refused"] = [
            {"family": refused.value, "reason": reason}
            for refused, reason in comparison.refused
        ]
    if arguments.json:
        return payload
    if comparison is not None:
        _print_comparison(comparison, stream)
    label = _COPULA_LABELS[fitted.family]
    if fitted.degrees_of_freedom is not None:
        degrees = f" at {fitted.degrees_of_freedom:.1f} degrees of freedom"
    elif fitted.parameter is not None:
        degrees = f" with parameter {fitted.parameter:.3f}"
    else:
        degrees = ""
    print(
        f"{panel.assets} assets over {panel.observations} periods, "
        f"{label} copula{degrees}, {result.paths:,} paths, "
        f"{arguments.confidence:.1%} confidence\n",
        file=stream,
    )
    table(
        [
            ["measure", "fitted copula", "gaussian copula"],
            [
                "value at risk",
                percent(result.value_at_risk),
                percent(result.gaussian_value_at_risk),
            ],
            [
                "expected shortfall",
                percent(result.expected_shortfall),
                percent(result.gaussian_expected_shortfall),
            ],
        ],
        stream,
    )
    print(
        f"\nMonte Carlo standard error on the value at risk "
        f"{percent(result.standard_error)}, from 20 batches; read it as a lower "
        f"bound.",
        file=stream,
    )
    if fitted.family is Family.STUDENT_T:
        print(
            f"Expected shortfall is {result.tail_dependence_premium:+.1%} against "
            f"the same marginals and the same correlation matrix under a Gaussian "
            f"copula, which has no tail dependence at any correlation below one. "
            f"The two figures share their normal draws, so the difference is the "
            f"dependence assumption and not simulation noise.",
            file=stream,
        )
    elif fitted.family is not Family.GAUSSIAN:
        print(
            f"Expected shortfall is {result.tail_dependence_premium:+.1%} against "
            f"the same marginals under a Gaussian copula with the same Kendall "
            f"taus. A {label} copula is drawn from a frailty and "
            f"shares no draws with the Gaussian one, so the difference carries the "
            f"noise of two simulations.",
            file=stream,
        )
    if fitted.family is Family.STUDENT_T:
        print(
            f"Likelihood ratio against the Gaussian special case {fitted.likelihood_ratio:.1f}.",
            file=stream,
        )
    elif fitted.family is not Family.GAUSSIAN:
        print(
            f"Copula log-likelihood {fitted.log_likelihood:.1f} against the Gaussian "
            f"copula's {fitted.gaussian_log_likelihood:.1f}. Neither family contains "
            f"the other, so the difference is a comparison and not a test.",
            file=stream,
        )
    if fitted.projected:
        print(
            "The pairwise rank inversion was not a valid correlation matrix and "
            "has been projected onto the nearest one, so the correlations below "
            "are not exactly the ones estimated.",
            file=stream,
        )
    shown = sorted(
        pairs, key=lambda pair: -max(pair.lower_tail, pair.upper_tail)
    )[: arguments.pairs]
    if shown:
        print("", file=stream)
        table(
            [
                ["pair", "correlation", "lower tail", "upper tail"],
                *[
                    [
                        f"{pair.first} / {pair.second}",
                        f"{pair.correlation:+.3f}",
                        f"{pair.lower_tail:.3f}",
                        f"{pair.upper_tail:.3f}",
                    ]
                    for pair in shown
                ],
            ],
            stream,
        )
        print(
            "\nTail dependence is the limiting probability that one of a pair is "
            "beyond its own quantile given that the other is; the lower tail is "
            "where both fall, the upper where both rise. A Gaussian copula puts "
            "both at zero for every correlation below one, a t copula makes them "
            "equal, and an Archimedean family puts its dependence in one of them. "
            "Each is a statement about quantiles nobody has data for, which are "
            "the ones being extrapolated to.",
            file=stream,
        )
    return payload


def read_bars(path: Path) -> Bars:
    """Parse an OHLC CSV, reporting the line of anything malformed.

    Four numeric columns in the order open, high, low, close, with an optional
    leading date column and an optional header. The header is detected the
    same way the returns reader detects one: a first row whose cells are not
    all numbers.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise InputError(f"could not read {path}: {error}") from error

    rows = [row for row in csv.reader(text.splitlines()) if row and any(c.strip() for c in row)]
    if not rows:
        raise InputError(f"{path} is empty")
    if not all(_is_number(cell.strip()) for cell in rows[0][-4:]):
        rows = rows[1:]
    if not rows:
        raise InputError(f"{path} has a header and no data")

    values: list[tuple[float, float, float, float]] = []
    for offset, row in enumerate(rows):
        line = offset + 1
        cells = [cell.strip() for cell in row]
        if len(cells) < 4:
            raise InputError(
                f"{path} line {line} has {len(cells)} fields; a bar needs four, "
                "open, high, low and close, after any date column"
            )
        # A leading date column is dropped rather than parsed: nothing here
        # needs the date, and refusing a file for the format of a column that
        # is not used would be unhelpful.
        quartet = cells[-4:]
        for name, cell in zip(("open", "high", "low", "close"), quartet, strict=True):
            if not _is_number(cell):
                raise InputError(f"{path} line {line}, {name}: {cell!r} is not a number")
        numbers = [float(cell) for cell in quartet]
        values.append((numbers[0], numbers[1], numbers[2], numbers[3]))

    try:
        return Bars.from_rows(str(path), values)
    except BadBar as error:
        raise InputError(str(error)) from error


def command_bars(arguments: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    """Every estimator on one file, so the disagreement between them is visible.

    The disagreement is the output. Two estimators of the same quantity that
    differ by a third are saying something about the data -- a trend, an
    overnight gap, or too few trades in the bar -- and which one is right
    depends on which of those it is.
    """
    bars = read_bars(arguments.bars)
    periods = arguments.periods
    estimates = {
        estimator.value: realised_volatility(bars, periods, estimator)
        for estimator in Estimator
        if len(bars) >= _MINIMUM_BARS[estimator]
    }
    baseline = estimates.get(Estimator.CLOSE_TO_CLOSE.value)
    payload: dict[str, Any] = {
        "bars": len(bars),
        "periods_per_year": periods,
        "annualised_volatility": estimates,
    }
    if arguments.ticks is not None:
        factor = tick_bias_factor(arguments.ticks)
        payload["tick_bias_factor"] = factor
        payload["corrected"] = {
            name: value / math.sqrt(factor)
            for name, value in estimates.items()
            if name != Estimator.CLOSE_TO_CLOSE.value
        }
    if arguments.json:
        return payload

    print(f"Annualised volatility from {len(bars)} bars\n", file=stream)
    rows = [["estimator", "volatility", "vs close-to-close", "assumes"]]
    for estimator in Estimator:
        name = estimator.value
        if name not in estimates:
            continue
        value = estimates[name]
        ratio = "-" if not baseline else f"{value / baseline:.3f}"
        rows.append([name, percent(value), ratio, _ASSUMES[estimator]])
    table(rows, stream)

    if arguments.ticks is not None:
        factor = payload["tick_bias_factor"]
        print(
            f"\nAt {arguments.ticks} price observations a bar, a range-based variance "
            f"is expected to read {factor:.4f} of the truth, because the observed high "
            f"and low sit inside the continuous ones. Dividing by the square root of "
            f"that:\n",
            file=stream,
        )
        corrected = [["estimator", "corrected volatility"]]
        for name, value in payload["corrected"].items():
            corrected.append([name, percent(value)])
        table(corrected, stream)
    return payload


_MINIMUM_BARS = {
    Estimator.CLOSE_TO_CLOSE: 3,
    Estimator.PARKINSON: 1,
    Estimator.GARMAN_KLASS: 1,
    Estimator.ROGERS_SATCHELL: 1,
    Estimator.GARMAN_KLASS_YANG_ZHANG: 2,
    Estimator.YANG_ZHANG: 4,
}

_ASSUMES = {
    Estimator.CLOSE_TO_CLOSE: "nothing; uses one price in four",
    Estimator.PARKINSON: "no drift, no overnight gap",
    Estimator.GARMAN_KLASS: "no drift, no overnight gap",
    Estimator.ROGERS_SATCHELL: "no overnight gap",
    Estimator.GARMAN_KLASS_YANG_ZHANG: "no drift",
    Estimator.YANG_ZHANG: "nothing; uses all four and the previous close",
}


def command_score(arguments: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    """Rank two forecast series by a strictly consistent score.

    ``validate`` asks whether one model is adequate. This asks which of two is
    better, which is a different question and needs a different instrument: a
    score that is minimised, uniquely, at the truth. Expected shortfall has no
    such score of its own, so the pair is scored jointly by the
    Fissler-Ziegel function; dropping the shortfall columns falls back to the
    pinball loss, which is consistent for the quantile alone.

    The comparison prints both standard errors. The autocorrelation-robust one
    is what the test uses, and the naive one is beside it because the gap
    between them is small — measured between 0.99 and 1.10 times — and a
    reader is entitled to see that rather than take the bandwidth on trust.
    """
    parsed = read_table(arguments.forecasts)
    panel = parsed.panel
    columns = list(panel.names)

    def column(name: str) -> list[float]:
        if name not in columns:
            raise InputError(
                f"{arguments.forecasts} has no column named {name!r}. It has "
                f"{', '.join(repr(each) for each in columns)}."
            )
        return list(panel[name].values)

    observed = column(arguments.returns_column)
    joint = arguments.es_columns is not None
    if joint:
        first = fz0_loss(
            observed,
            column(arguments.var_columns[0]),
            column(arguments.es_columns[0]),
            confidence=arguments.confidence,
        )
        second = fz0_loss(
            observed,
            column(arguments.var_columns[1]),
            column(arguments.es_columns[1]),
            confidence=arguments.confidence,
        )
    else:
        first = quantile_loss(
            observed, column(arguments.var_columns[0]), confidence=arguments.confidence
        )
        second = quantile_loss(
            observed, column(arguments.var_columns[1]), confidence=arguments.confidence
        )

    result = compare(first, second, lags=arguments.lags)
    names = (arguments.var_columns[0], arguments.var_columns[1])
    payload: dict[str, Any] = {
        "score": first.name,
        "confidence": arguments.confidence,
        "observations": result.observations,
        "models": [
            {"name": names[0], "mean_score": first.mean},
            {"name": names[1], "mean_score": second.mean},
        ],
        "difference": result.difference,
        "standard_error": result.standard_error,
        "naive_standard_error": result.naive_standard_error,
        "robust_over_naive": (
            result.standard_error / result.naive_standard_error
            if result.naive_standard_error > 0.0
            else float("nan")
        ),
        "statistic": result.statistic,
        "p_value": result.p_value,
        "lags": result.lags,
        "better": None if result.better is None else names[result.better - 1],
    }
    if arguments.json:
        return payload

    print(f"score: {first.name} at {arguments.confidence:.4g}", file=stream)
    print(f"observations: {result.observations}", file=stream)
    print(f"{'model':>24}{'mean score':>16}", file=stream)
    print(f"{names[0]:>24}{first.mean:>16.8f}", file=stream)
    print(f"{names[1]:>24}{second.mean:>16.8f}", file=stream)
    print(
        f"difference: {result.difference:+.8f}, standard error {result.standard_error:.8f} "
        f"at {result.lags} lags ({payload['robust_over_naive']:.4f} times the naive "
        f"{result.naive_standard_error:.8f})",
        file=stream,
    )
    print(f"Diebold-Mariano: {result.statistic:+.4f}, p = {result.p_value:.4g}", file=stream)
    if result.better is None:
        print("The two score identically.", file=stream)
    else:
        print(f"Lower score, so better: {names[result.better - 1]}", file=stream)
    print(
        "Lower is better for both scores, and two scores from different "
        "functions are not comparable: the ranking is only meaningful within "
        "one of them.",
        file=stream,
    )
    return payload


def command_expectile(arguments: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    """The expectile of a portfolio, and the level that states it in familiar units.

    An expectile level means nothing on its own, so the command spends most of
    its output on translation: which expected shortfall this expectile equals,
    and which level would reproduce the expected shortfall the caller asked
    for. The two are not inverses of each other across distributions, and the
    table is laid out so that is visible rather than buried — the level matched
    on the fitted normal is carried over to the fitted Student-t, and the gap
    is the number worth looking at.
    """
    parsed = read_table(arguments.returns)
    panel = parsed.panel
    weights = parse_weights(arguments.weights, panel)
    portfolio = panel.portfolio(weights)
    # Losses are positive, which is the package's convention everywhere else.
    losses = [-value for value in portfolio.values]
    volatility = portfolio.stdev()
    mean = math.fsum(losses) / len(losses)

    empirical = sample_expectile(losses, arguments.level)
    assumed = normal_expectile(mean=mean, volatility=volatility, level=arguments.level)
    heavy = student_t_expectile(
        mean=mean,
        volatility=volatility,
        level=arguments.level,
        degrees=arguments.degrees,
    )
    risk = normal_risk(mean=-mean, volatility=volatility, confidence=arguments.confidence)
    fat = student_t_risk(
        mean=-mean,
        volatility=volatility,
        confidence=arguments.confidence,
        degrees=arguments.degrees,
    )
    matched = matching_level(
        risk.expected_shortfall,
        lambda level: normal_expectile(mean=mean, volatility=volatility, level=level).value,
    )
    transplanted = student_t_expectile(
        mean=mean, volatility=volatility, level=matched.level, degrees=arguments.degrees
    )
    payload = {
        "observations": panel.observations,
        "level": arguments.level,
        "confidence": arguments.confidence,
        "degrees": arguments.degrees,
        "sample_expectile": empirical.value,
        "normal_expectile": assumed.value,
        "student_t_expectile": heavy.value,
        "exceedance_ratio": empirical.exceedance_ratio,
        "identity_residual": empirical.identity,
        "normal_expected_shortfall": risk.expected_shortfall,
        "student_t_expected_shortfall": fat.expected_shortfall,
        "matched_level": matched.level,
        "transplanted_expectile": transplanted.value,
        "transplant_overstatement": transplanted.value / fat.expected_shortfall - 1.0,
    }
    if arguments.json:
        return payload
    print(
        f"{panel.observations} periods, expectile level {arguments.level:.5f}, "
        f"confidence {arguments.confidence:.1%}\n",
        file=stream,
    )
    table(
        [
            ["expectile", "value"],
            ["sample", percent(empirical.value)],
            ["normal", percent(assumed.value)],
            [f"Student-t ({arguments.degrees:g} df)", percent(heavy.value)],
        ],
        stream,
    )
    print(
        f"\nThe sample expectile is the point where expected overshoot is "
        f"{empirical.exceedance_ratio:.4f} times expected undershoot, which is "
        f"{(1.0 - arguments.level) / arguments.level:.4f} by construction. "
        f"It is not a quantile and no share of the sample sits beyond it.",
        file=stream,
    )
    print(
        f"\nLevel {matched.level:.6f} reproduces the {arguments.confidence:.1%} "
        f"expected shortfall of {percent(risk.expected_shortfall)} under the fitted "
        f"normal.",
        file=stream,
    )
    print(
        f"Carried over to the fitted Student-t, that level gives "
        f"{percent(transplanted.value)} against a true expected shortfall of "
        f"{percent(fat.expected_shortfall)}: "
        f"{payload['transplant_overstatement']:+.1%}. An expectile level is not "
        f"transferable between distributions the way a confidence level is.",
        file=stream,
    )
    return payload


def command_spectrum(arguments: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    """Several spectra matched to one headline charge, and where each puts it.

    The matching is the whole report. Every spectrum below is tuned so that its
    charge equals the expected shortfall at the requested confidence, so a
    reader given only that number could not tell them apart. The column that
    distinguishes them is the share of the charge coming from the worst
    ``--deep`` of outcomes, and on a fat-tailed sample it runs by a factor of
    two across spectra that agree on everything a committee sees.

    The coherence column is there because coherence is a property of the weight
    function rather than of the construction. The power spectrum below an
    exponent of one is included when asked for, reports itself non-coherent,
    and its subadditivity gap on the data is printed beside it.
    """
    parsed = read_table(arguments.returns)
    panel = parsed.panel
    weights = parse_weights(arguments.weights, panel)
    portfolio = panel.portfolio(weights)
    returns = list(portfolio.values)
    probability = 1.0 - arguments.confidence
    volatility = portfolio.stdev()
    mean = math.fsum(returns) / len(returns)

    reference = ShortfallSpectrum(probability)
    target = tail_share(returns, reference, arguments.deep)

    def matched(build: Callable[[float], Spectrum], low: float, high: float) -> Spectrum:
        """Bisect a family's own parameter onto the shortfall charge.

        Each family is monotone in its parameter, which the tests assert, so a
        bisection is the whole of it and there is no bracket to search for --
        unlike the cap-volatility fit in a sibling package, where the price was
        not monotone and a bisection reported success on the wrong branch.
        """
        for _ in range(100):
            middle = 0.5 * (low + high)
            if tail_share(returns, build(middle), arguments.deep).charge < target.charge:
                low = middle
            else:
                high = middle
        return build(0.5 * (low + high))

    families: list[tuple[str, Spectrum]] = [
        (reference.name, reference),
        ("Wang transform", matched(WangSpectrum, 0.01, 8.0)),
        ("exponential", matched(ExponentialSpectrum, 0.1, 600.0)),
        ("proportional hazards", matched(PowerSpectrum, 1.0, 600.0)),
    ]
    if arguments.exponent is not None:
        families.append(
            (f"power at exponent {arguments.exponent:g}", PowerSpectrum(arguments.exponent))
        )

    half = len(returns) // 2
    rows: list[dict[str, Any]] = []
    for label, spectrum in families:
        split = tail_share(returns, spectrum, arguments.deep)
        coherence = check_coherence(returns[:half], returns[half : 2 * half], spectrum)
        rows.append(
            {
                "spectrum": label,
                "name": spectrum.name,
                "charge": split.charge,
                "deep_tail_share": split.share,
                "is_coherent": spectrum.is_coherent,
                "subadditivity_gap": coherence.subadditivity,
                "subadditive": coherence.subadditive,
                "comonotonic_gap": coherence.comonotonic,
                "sample": spectral_risk(returns, spectrum),
                "normal": normal_spectral(mean=mean, volatility=volatility, spectrum=spectrum),
            }
        )

    payload = {
        "observations": panel.observations,
        "confidence": arguments.confidence,
        "deep": arguments.deep,
        "expected_shortfall": -target.quantile,
        "matched_charge": target.charge,
        "wang_shift_matching_normal": matching_shift(
            normal_spectral(mean=mean, volatility=volatility, spectrum=reference),
            mean=mean,
            volatility=volatility,
        ),
        "spectra": rows,
    }
    if arguments.json:
        return payload

    print(
        f"{panel.observations} periods, every spectrum matched to the "
        f"{arguments.confidence:.1%} expected-shortfall charge of "
        f"{percent(target.charge)}\n",
        file=stream,
    )
    table(
        [
            ["spectrum", "charge", f"worst {arguments.deep:.1%}", "coherent", "subadd gap"],
            *[
                [
                    str(row["spectrum"]),
                    percent(float(row["charge"])),
                    f"{float(row['deep_tail_share']):.1%}",
                    "yes" if row["is_coherent"] else "NO",
                    f"{float(row['subadditivity_gap']):+.2e}",
                ]
                for row in rows
            ],
        ],
        stream,
    )
    shares = [float(row["deep_tail_share"]) for row in rows if row["is_coherent"]]
    if shares and min(shares) > 0.0:
        print(
            f"\nThe charge is the same number in every row. The share of it "
            f"coming from the worst {arguments.deep:.1%} of outcomes runs from "
            f"{min(shares):.1%} to {max(shares):.1%} — a factor of "
            f"{max(shares) / min(shares):.2f}. Two measures agreeing on the "
            "figure a committee sees can disagree by that much about where it "
            "came from, which is the argument for stating a spectrum rather "
            "than a confidence level.",
            file=stream,
        )
    offenders = [row for row in rows if not row["is_coherent"]]
    for row in offenders:
        print(
            f"\n{row['spectrum']} is not coherent: its weight function rises "
            f"with the outcome, and on this sample it fails subadditivity by "
            f"{float(row['subadditivity_gap']):+.4e}. Coherence is a property "
            "of the weight function, not of the construction.",
            file=stream,
        )
    print(
        "\nEvery coherent spectrum here is comonotonically additive to "
        f"{max(abs(float(row['comonotonic_gap'])) for row in rows):.1e}, which "
        "is the property expectiles give up for elicitability.",
        file=stream,
    )
    return payload


def read_obligors(path: Path) -> list[Obligor]:
    """Parse ``probability,exposure`` rows, with an optional name column.

    Probabilities are decimals and a value above one is refused rather than
    used: a file in per cent parses perfectly and is wrong by a factor of a
    hundred, which no later number would reveal.
    """
    try:
        text = path.read_text()
    except OSError as error:
        raise InputError(f"cannot read {path}: {error}") from error
    obligors = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        fields = [field.strip() for field in line.replace(",", " ").split()]
        if len(fields) < 2:
            raise InputError(
                f"line {number} has {len(fields)} fields; an obligor is a default "
                f"probability and an exposure: 0.02,1000"
            )
        try:
            probability = float(fields[0])
            exposure = float(fields[1])
        except ValueError as error:
            if number == 1:
                continue  # a header row
            raise InputError(f"line {number}: {line!r} is not an obligor") from error
        if probability > 1.0:
            raise InputError(
                f"line {number} gives a default probability of {probability}, which "
                "is over one. Probabilities here are decimals: 0.02, not 2."
            )
        obligors.append(Obligor(probability, exposure))
    if not obligors:
        raise InputError(f"{path} has no obligors in it")
    return obligors


def command_portfolio(arguments: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    """The loss tail of a portfolio of obligors, three ways.

    The normal column is in the report to be beaten, and the exact column is
    there whenever the exposures share a common unit -- which is most of the
    time, and is what makes the saddlepoint column's error a measurement
    rather than a claim. On a skewed portfolio the normal approximation is
    already wrong by more than a tenth at the median, so the comparison is not
    a deep-tail curiosity.

    The contributions are printed because the shortfall's numerator is an
    exact decomposition over obligors, so the per-name numbers come out of the
    total for free rather than needing a second method.
    """
    obligors = read_obligors(arguments.obligors)
    portfolio = LossPortfolio.detected(obligors)
    masses: tuple[float, ...] | None = None
    if portfolio.span > 0.0:
        try:
            masses = exact_distribution(portfolio, unit=portfolio.span)
        except SaddlepointError:  # pragma: no cover - span guarantees the lattice
            masses = None

    levels = [
        portfolio.mean * multiple
        for multiple in (1.0, 1.5, 2.0, 3.0, 4.0)
        if portfolio.mean * multiple < portfolio.maximum
    ]
    if arguments.level is not None:
        levels = [arguments.level]
    if portfolio.span > 0.0:
        levels = [round(level / portfolio.span) * portfolio.span for level in levels]

    rows: list[dict[str, Any]] = []
    for level in levels:
        if not 0.0 < level < portfolio.maximum:
            continue
        approximate = tail_probability(portfolio, level)
        entry: dict[str, Any] = {
            "level": level,
            "saddlepoint": approximate.probability,
            "raw": approximate.raw,
            "clamped": approximate.clamped,
            "near_mean": approximate.near_mean,
            "tilt": approximate.tilt,
            "normal": normal_tail(portfolio, level),
            "conditional_mean": saddlepoint_shortfall(portfolio, level),
        }
        if masses is not None:
            exact = exact_tail(masses, level, unit=portfolio.span)
            entry["exact"] = exact
            if exact > 0.0:
                entry["saddlepoint_error"] = approximate.probability / exact - 1.0
                entry["normal_error"] = entry["normal"] / exact - 1.0
        rows.append(entry)

    shares = shortfall_contributions(portfolio, levels[0]) if levels else ()
    ranked = sorted(
        (
            {
                "obligor": position,
                "probability": one.probability,
                "exposure": one.exposure,
                "contribution": share,
            }
            for position, (one, share) in enumerate(zip(portfolio.obligors, shares, strict=True))
        ),
        key=lambda entry: -float(entry["contribution"]),
    )

    payload = {
        "obligors": len(portfolio.obligors),
        "mean": portfolio.mean,
        "volatility": math.sqrt(portfolio.variance),
        "maximum": portfolio.maximum,
        "lattice_span": portfolio.span,
        "exact_available": masses is not None,
        "levels": rows,
        "contributions": ranked[: arguments.top],
    }
    if arguments.json:
        return payload

    print(
        f"{len(portfolio.obligors)} obligors, mean loss {portfolio.mean:.4f}, "
        f"volatility {math.sqrt(portfolio.variance):.4f}, maximum "
        f"{portfolio.maximum:.4f}\n"
        + (
            f"lattice span {portfolio.span:g}, so the exact distribution is a "
            "convolution and the errors below are measured\n"
            if masses is not None
            else "no common exposure unit, so the loss is treated as continuous "
            "and there is no exact column\n"
        ),
        file=stream,
    )
    header = ["loss", "saddlepoint", "normal"]
    if masses is not None:
        header = ["loss", "exact", "saddlepoint", "err", "normal", "err"]
    body = []
    for entry in rows:
        if masses is not None:
            body.append(
                [
                    f"{entry['level']:.4g}",
                    f"{entry['exact']:.6e}",
                    f"{entry['saddlepoint']:.6e}",
                    f"{entry.get('saddlepoint_error', float('nan')):+.2e}",
                    f"{entry['normal']:.6e}",
                    f"{entry.get('normal_error', float('nan')):+.2e}",
                ]
            )
        else:
            body.append(
                [
                    f"{entry['level']:.4g}",
                    f"{entry['saddlepoint']:.6e}",
                    f"{entry['normal']:.6e}",
                ]
            )
    table([header, *body], stream)
    if rows:
        first = rows[0]
        print(
            f"\nConditional mean above {first['level']:.4g}: "
            f"{first['conditional_mean']:.4f}. Its numerator is an exact "
            f"decomposition over obligors, so the contributions below sum to it.",
            file=stream,
        )
        table(
            [
                ["obligor", "probability", "exposure", "contribution"],
                *(
                    [
                        str(entry["obligor"]),
                        f"{float(entry['probability']):.4f}",
                        f"{float(entry['exposure']):.4g}",
                        f"{float(entry['contribution']):.6f}",
                    ]
                    for entry in ranked[: arguments.top]
                ),
            ],
            stream,
        )
    if any(entry["clamped"] for entry in rows):
        print(
            "\nAt least one level left [0, 1] before clamping. Nothing in the "
            "expansion keeps it inside, and with few obligors there is no "
            "asymptotic regime to appeal to.",
            file=stream,
        )
    return payload


def command_stress(arguments: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    """A view imposed by reweighting, beside the shortcut it replaces.

    The output is laid out around one comparison. Reweighting the scenarios to
    satisfy a view moves the mean of the portfolio by the sample's own
    regression coefficient on the view function — which is also what a desk
    gets by shifting the loss distribution by beta times the view, by hand, in
    a spreadsheet. So if the mean were all anybody wanted, none of this would
    be needed, and the command says so.

    The tail is where they part. The reweighting concentrates on the scenarios
    where the *view's* series was extreme, and the portfolio's worst scenarios
    are only partly those, so the expected shortfall moves by a fraction of
    what the parallel shift predicts. That fraction is the last line of the
    report, and it is well under one.

    The effective scenario count is printed next to the entropy because it is
    the number that says whether to believe the tail figure at all: a view
    pushed far enough leaves a thousand-scenario set reporting a 99% shortfall
    off a few hundred.
    """
    parsed = read_table(arguments.returns)
    panel = parsed.panel
    weights = parse_weights(arguments.weights, panel)
    portfolio = panel.portfolio(weights)
    returns = list(portfolio.values)
    count = len(returns)

    if arguments.on is None:
        driver = returns
        driver_name = portfolio.name
    else:
        names = [one.name for one in panel.series]
        if arguments.on not in names:
            raise InputError(
                f"no column named {arguments.on!r}; the file has {', '.join(names)}"
            )
        driver = list(panel.series[names.index(arguments.on)].values)
        driver_name = arguments.on

    prior_mean = math.fsum(driver) / count
    views = []
    if arguments.mean is not None:
        views.append(mean_view(driver, arguments.mean, f"{driver_name} mean"))
    if arguments.below is not None:
        flags = [value < arguments.below for value in driver]
        observed = sum(flags) / count
        if observed == 0.0:
            raise InputError(
                f"no scenario has {driver_name} below {arguments.below}, so no "
                "reweighting of this sample can give that event any probability"
            )
        target = (
            arguments.probability
            if arguments.probability is not None
            else min(observed * arguments.multiple, 1.0 - 1e-12)
        )
        views.append(
            probability_view(flags, target, f"P({driver_name} < {arguments.below})")
        )
    if not views:
        raise InputError(
            "give a view: --mean, or --below with --multiple or --probability"
        )

    posterior = pool(views)
    if arguments.confidence_in_view < 1.0:
        posterior = temper(posterior, arguments.confidence_in_view)

    flat = (1.0 / count,) * count
    before = stressed_risk(returns, flat, arguments.confidence)
    after = stressed_risk(returns, posterior.weights, arguments.confidence)

    # The shortcut: regress the portfolio on the view's series and shift the
    # whole loss distribution by the slope times the view's move.
    variance = math.fsum((value - prior_mean) ** 2 for value in driver) / count
    covariance = (
        math.fsum(
            (one - prior_mean) * (other - before.mean)
            for one, other in zip(driver, returns, strict=True)
        )
        / count
    )
    slope = covariance / variance if variance > 0.0 else float("nan")
    realised_move = (
        math.fsum(
            weight * value
            for weight, value in zip(posterior.weights, driver, strict=True)
        )
        - prior_mean
    )
    predicted = -slope * realised_move
    shortfall_move = after.expected_shortfall - before.expected_shortfall
    captured = shortfall_move / predicted if predicted != 0.0 else float("nan")

    payload = {
        "observations": count,
        "driver": driver_name,
        "views": [view.label for view in views],
        "confidence": arguments.confidence,
        "confidence_in_view": arguments.confidence_in_view,
        "relative_entropy": posterior.relative_entropy,
        "effective_scenarios": posterior.effective_scenarios,
        "concentration": posterior.concentration,
        "driver_move": realised_move,
        "regression_slope": slope,
        "value_at_risk_before": before.value_at_risk,
        "value_at_risk_after": after.value_at_risk,
        "expected_shortfall_before": before.expected_shortfall,
        "expected_shortfall_after": after.expected_shortfall,
        "mean_before": before.mean,
        "mean_after": after.mean,
        "predicted_shortfall_move": predicted,
        "shortfall_move": shortfall_move,
        "captured_fraction": captured,
    }
    if arguments.json:
        return payload
    print(
        f"{count} scenarios, view on {driver_name}: "
        f"{'; '.join(view.label for view in views)}",
        file=stream,
    )
    if arguments.confidence_in_view < 1.0:
        print(
            f"blended back towards the prior at confidence "
            f"{arguments.confidence_in_view:.2f}, so the view holds only in part",
            file=stream,
        )
    print(file=stream)
    table(
        [
            ["", "before", "after"],
            ["mean", percent(before.mean), percent(after.mean)],
            [
                f"value at risk ({arguments.confidence:.1%})",
                percent(before.value_at_risk),
                percent(after.value_at_risk),
            ],
            [
                f"expected shortfall ({arguments.confidence:.1%})",
                percent(before.expected_shortfall),
                percent(after.expected_shortfall),
            ],
        ],
        stream,
    )
    print(
        f"\nThe view cost {posterior.relative_entropy:.6f} nats and left "
        f"{posterior.effective_scenarios:.1f} effective scenarios of {count} "
        f"({posterior.concentration:.1%}). Nothing was discarded: every scenario "
        f"still carries weight, so the dependence in the sample is intact.",
        file=stream,
    )
    print(
        f"\n{driver_name} moved {percent(realised_move)}. Regressing the "
        f"portfolio on it gives a slope of {slope:.4f}, so shifting the whole "
        f"loss distribution by hand would raise the expected shortfall by "
        f"{percent(predicted)}.",
        file=stream,
    )
    reading = (
        f"The reweighting concentrates on scenarios where {driver_name} was "
        "extreme, and the portfolio's worst scenarios are only partly those, "
        "so the shortcut gets the mean right and overstates the tail."
        if captured < 1.0
        else "A view on the probability of a tail event puts its weight where "
        "the losses already are, so the tail moves further than a parallel "
        "shift of the whole distribution would -- the shortcut understates it "
        "here, where a view on the mean makes it overstate. The error changes "
        "sign with the kind of view, so there is no correction factor to apply."
    )
    print(
        f"It actually moved {percent(shortfall_move)}, which is "
        f"{captured:.2f} of that. {reading}",
        file=stream,
    )
    return payload


def command_bounds(arguments: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    """How far value at risk can move on these marginals without a correlation.

    Every other command here answers with one number because it has been told
    what the dependence is. This one fits a normal loss to each column on its
    own and then refuses to say anything about how the columns move together,
    which turns the answer into an interval. The covariance-based figure is
    printed beside it, and the thing to look at is where in the interval it
    falls: a model is a point inside a range this wide, and the range is
    available without the model.

    The interval printed is the attained one, whose ends are both the value at
    risk of a coupling that was constructed. The proved one is wider at the
    bottom, because the inequality below the best case is reachable only in the
    limit, and it is reported too rather than quietly dropped.
    """
    parsed = read_table(arguments.returns)
    panel = parsed.panel
    weights = parse_weights(arguments.weights, panel)
    marginals = []
    for index, weight in enumerate(weights):
        series = panel.column(index)
        if weight == 0.0:
            continue
        # A position's loss is minus its weighted return, so the loss mean
        # flips sign with the weight and the volatility takes its magnitude.
        marginals.append(
            normal_loss(
                -weight * series.mean,
                abs(weight) * series.stdev(),
                label=series.name,
            )
        )
    if not marginals:
        raise InputError("every weight is zero, so there is no book to bound")

    bounds = dependence_bounds(
        marginals,
        confidence=arguments.confidence,
        points=arguments.points,
    )
    covariance = fixed_shrinkage(panel, arguments.shrink, arguments.shrink_target)
    fitted = portfolio_risk(weights, covariance, confidence=arguments.confidence)
    low, high = bounds.attainable
    span = high - low
    position = (fitted.value_at_risk - low) / span if span > 0.0 else 0.0
    payload = {
        "observations": panel.observations,
        "assets": panel.assets,
        "positions": len(marginals),
        "confidence": arguments.confidence,
        "points": arguments.points,
        "fitted_value_at_risk": fitted.value_at_risk,
        "best_case": bounds.best.upper,
        "comonotonic": bounds.comonotonic,
        "worst_case": bounds.worst.lower,
        "proved_floor": bounds.best.lower,
        "proved_ceiling": bounds.worst.upper,
        "worst_case_estimate": bounds.worst.estimate,
        "best_case_estimate": bounds.best.estimate,
        "ratio": bounds.ratio,
        "superadditivity": bounds.worst.superadditivity,
        "subadditivity": bounds.best.subadditivity,
        "fitted_position_in_range": position,
        "worst_mixing_gap": bounds.worst.mixing_gap,
        "worst_discretisation": bounds.worst.discretisation,
        "worst_sweeps": bounds.worst.arrangement.sweeps,
        "worst_settled": bounds.worst.arrangement.settled,
    }
    if arguments.json:
        return payload
    print(
        f"{len(marginals)} positions over {panel.observations} periods, "
        f"{arguments.confidence:.1%} confidence, {arguments.points} tail cells\n",
        file=stream,
    )
    fitted_ratio = fitted.value_at_risk / bounds.comonotonic
    table(
        [
            ["coupling", "value at risk", "against comonotonic"],
            [
                "best case (attained)",
                percent(bounds.best.upper),
                f"{bounds.best.subadditivity:.3f}",
            ],
            ["fitted covariance", percent(fitted.value_at_risk), f"{fitted_ratio:.3f}"],
            ["comonotonic", percent(bounds.comonotonic), "1.000"],
            [
                "worst case (attained)",
                percent(bounds.worst.lower),
                f"{bounds.worst.superadditivity:.3f}",
            ],
        ],
        stream,
    )
    print(
        f"\nthe marginals alone leave value at risk a factor of {bounds.ratio:.2f} wide; "
        f"the fitted number sits {position:.0%} of the way up that range",
        file=stream,
    )
    print(
        f"proved to lie in [{percent(bounds.best.lower)}, {percent(bounds.worst.upper)}], "
        f"which is wider because the bound below the best case is only approached",
        file=stream,
    )
    print(
        f"of the {percent(bounds.worst.gap)} between the attained worst case and its proof, "
        f"{percent(bounds.worst.discretisation)} is the tail grid and "
        f"{percent(bounds.worst.mixing_gap)} is the tail not mixing",
        file=stream,
    )
    return payload


def command_clean(arguments: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    """Which directions of this panel's covariance the data can distinguish.

    The eigenvalues of the correlation matrix are compared against the band that
    the ratio of assets to observations implies for pure noise, and the ones
    inside it are flattened to their average. The count above the band is the
    number of directions this much data can see at all, and the threshold beside
    it is the smallest factor that could have left a trace: a direction carrying
    less additional variance than that is not weakly estimated here, it is
    absent, and no amount of cleaning recovers it.

    The comparison at the end splits the file in two, builds a minimum-variance
    portfolio on the first half and measures it on the second. Equal weighting
    is in the table because it is the control: if it wins, the truth probably
    treats these assets alike and no covariance estimator could have shown
    anything on this panel.
    """
    parsed = read_table(arguments.returns)
    panel = parsed.panel
    cleaned = clip_spectrum(panel)
    lower, upper = marchenko_pastur_edges(panel.assets, panel.observations)
    threshold = detection_threshold(panel.assets, panel.observations)
    comparison = compare_estimators(panel, split=arguments.split) if arguments.compare else ()
    payload: dict[str, Any] = {
        "assets": panel.assets,
        "observations": panel.observations,
        "ratio": panel.assets / panel.observations,
        "noise_band": [lower, upper],
        "detection_threshold": threshold,
        "kept": cleaned.kept,
        "noise_level": cleaned.noise_level,
        "noise_fraction": cleaned.noise_fraction,
        "eigenvalues": list(cleaned.observed),
        "implied_strengths": list(cleaned.implied_strengths),
        "comparison": [
            {
                "estimator": one.estimator,
                "variance": one.variance,
                "concentration": one.concentration,
            }
            for one in comparison
        ],
    }
    if arguments.json:
        return payload
    print(
        f"{panel.assets} assets over {panel.observations} periods, "
        f"q = {panel.assets / panel.observations:.3f}, noise band "
        f"[{lower:.4f}, {upper:.4f}]\n",
        file=stream,
    )
    rows: list[list[str]] = [["eigenvalue", "inside the band", "implied strength"]]
    strengths = cleaned.implied_strengths
    for index, value in enumerate(cleaned.observed[: arguments.show]):
        inside = "yes" if value <= upper else "no"
        implied = f"{strengths[index]:.3f}" if index < len(strengths) else "-"
        rows.append([f"{value:.4f}", inside, implied])
    table(rows, stream)
    print(
        f"\n{cleaned.kept} of {panel.assets} directions are above the band; the other "
        f"{panel.assets - cleaned.kept} carry {cleaned.noise_fraction:.1%} of the trace "
        f"and are flattened to {cleaned.noise_level:.4f}",
        file=stream,
    )
    print(
        f"the smallest factor this much data could have detected adds "
        f"{threshold:.3f} to a direction's variance; below that the largest sample "
        f"eigenvalue sits at the band edge whatever the factor's true size",
        file=stream,
    )
    if comparison:
        print("", file=stream)
        rows = [["estimator", "out-of-sample variance", "sum of squared weights"]]
        for one in comparison:
            rows.append(
                [
                    one.estimator,
                    "singular" if one.variance is None else f"{one.variance:.3e}",
                    f"{one.concentration:.4f}",
                ]
            )
        table(rows, stream)
        print(
            "\nequal weighting is the control, not a candidate: it is exactly "
            "optimal whenever the truth treats the assets alike, so if it wins "
            "here then nothing about these estimators has been measured",
            file=stream,
        )
    return payload


def command_worst_case(arguments: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    """The worst a plausible set of factor moves can do, and what those moves are.

    Two numbers and a scenario. The joint worst case over the ellipsoid, the
    worst a one-factor-at-a-time stress test finds over the same ellipsoid,
    and the factor move that produces the first -- which is the part a
    committee can act on, because it names what to watch rather than how bad
    it could get.
    """
    parsed = read_table(arguments.returns)
    panel = parsed.panel
    covariance = covariance_of(panel, shrink=arguments.shrink, target=arguments.shrink_target)
    size = len(panel.names)
    delta = [float(piece) for piece in arguments.delta.split(",")]
    if len(delta) != size:
        raise InputError(
            f"the delta vector has {len(delta)} entries and the returns file has "
            f"{size} columns"
        )
    gamma = _gamma_matrix(arguments, size, optional=True)
    exposure = Exposure(delta=delta, gamma=gamma)
    radius = (
        arguments.radius
        if arguments.radius is not None
        else radius_for(arguments.confidence, size)
    )
    scenario = worst_case_scenario(exposure, covariance, radius)
    naive = one_at_a_time(exposure, covariance, radius)
    unscaled = one_at_a_time(exposure, covariance, radius, on_the_ellipsoid=False)
    linear = linear_maximum_loss(delta, covariance, radius)

    payload: dict[str, Any] = {
        "radius": radius,
        "confidence": arguments.confidence if arguments.radius is None else None,
        "factors": size,
        "worst_case": scenario.loss,
        "mahalanobis": scenario.mahalanobis,
        "move": list(scenario.move),
        "standardised_move": list(scenario.standardised),
        "hard_case": scenario.detail.hard_case,
        "interior": scenario.detail.interior,
        "multiplier": scenario.detail.multiplier,
        "one_at_a_time_worst": naive.worst,
        "one_at_a_time_worst_factor": panel.names[naive.worst_factor],
        "one_at_a_time_total": naive.total,
        "one_at_a_time_unscaled_inside": unscaled.inside,
        "delta_only_worst_case": linear,
        "understatement": (
            scenario.loss / naive.worst if naive.worst > 0.0 else None
        ),
    }
    if arguments.json:
        return payload

    named = (
        f"the {arguments.confidence:.2%} ellipsoid"
        if arguments.radius is None
        else "the ellipsoid"
    )
    print(
        f"Worst case over {named} of {size} factors, radius {radius:.4f}\n",
        file=stream,
    )
    rows = [["quantity", "value"]]
    rows.append(["joint worst case", percent(scenario.loss)])
    rows.append(["one factor at a time, worst", percent(naive.worst)])
    rows.append(["one factor at a time, summed", percent(naive.total)])
    rows.append(["the same book with no gamma", percent(linear)])
    table(rows, stream)
    if naive.worst > 0.0:
        verdict = (
            "which is more, so the sum is not the conservative number it looks like"
            if scenario.loss > naive.total
            else "which is less here, though the sum is still not a loss this book "
            "can suffer"
        )
        print(
            f"\nSearching the whole ellipsoid finds {scenario.loss / naive.worst:.2f} "
            f"times the worst single-factor loss, and "
            f"{scenario.loss / naive.total:.2f} times the sum of all of them -- "
            f"{verdict}: no single point in the factor space produces that total.",
            file=stream,
        )
    if not unscaled.inside:
        print(
            f"\nMoving each factor by {radius:.2f} of its OWN standard deviations "
            "would leave the ellipsoid, so that version of the test is not even "
            "searching the same set.",
            file=stream,
        )
    print("\nThe move that does it, in each factor's standard deviations:\n", file=stream)
    moves = [["factor", "move", "standard deviations"]]
    for index, name in enumerate(panel.names):
        moves.append(
            [name, f"{scenario.move[index]:+.6f}", f"{scenario.standardised[index]:+.3f}"]
        )
    table(moves, stream)
    if scenario.detail.hard_case:
        print(
            "\nThe direction of fastest loss growth carries no delta, so the "
            "worst case is set by the curvature alone and the move is even in "
            "that direction: its mirror image loses exactly as much.",
            file=stream,
        )
    if scenario.detail.interior:
        print(
            "\nThe worst point is strictly inside the ellipsoid, so a wider one "
            "would not find a larger loss: this book's loss is bounded.",
            file=stream,
        )
    return payload


def command_regime(arguments: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    """Fit two regimes to a book and report the tail they produce.

    The command's reason for existing is the third and fourth columns of its
    first table. A desk that believes its book has a calm state and a stressed
    one will reach for the weighted average of the two states' risk, and that
    number is not the book's risk: the tail is almost entirely the stressed
    state whatever its weight, and the average is low by tens of per cent at
    the levels anybody reports.
    """
    parsed = read_table(arguments.returns)
    panel = parsed.panel
    weights = parse_weights(arguments.weights, panel)
    portfolio = panel.portfolio(weights)
    losses = [-value for value in portfolio.values]
    fitted = fit_mixture(losses, arguments.components, floor=arguments.floor)
    risk = mixture_risk(fitted.mixture, arguments.confidence)
    ordered = sorted(
        range(len(fitted.mixture.components)),
        key=lambda index: fitted.mixture.components[index].deviation,
    )
    payload: dict[str, Any] = {
        "observations": panel.observations,
        "components": arguments.components,
        "confidence": arguments.confidence,
        "log_likelihood": fitted.log_likelihood,
        "iterations": fitted.iterations,
        "converged": fitted.converged,
        "degenerate": fitted.degenerate,
        "excess_kurtosis": fitted.mixture.excess_kurtosis,
        "value_at_risk": risk.value_at_risk,
        "expected_shortfall": risk.expected_shortfall,
        "averaged_shortfall": risk.averaged,
        "averaging_error": risk.averaging_error,
        "regimes": [
            {
                "weight": fitted.mixture.components[index].weight,
                "mean": fitted.mixture.components[index].mean,
                "deviation": fitted.mixture.components[index].deviation,
                "tail_share": risk.responsibility[index],
            }
            for index in ordered
        ],
    }
    if arguments.horizon > 1:
        calm = fitted.mixture.components[ordered[0]]
        stressed = fitted.mixture.components[ordered[-1]]
        chain = (arguments.stay_calm, arguments.stay_stressed)
        # The chain's own long-run distribution, not the fitted weights. A
        # start anywhere else makes the ratio below a statement about the
        # starting point rather than about the regimes.
        start = stationary(chain)
        one = mixture_risk(
            horizon_mixture(calm, stressed, chain, start, 1), arguments.confidence
        ).value_at_risk
        many = mixture_risk(
            horizon_mixture(calm, stressed, chain, start, arguments.horizon),
            arguments.confidence,
        ).value_at_risk
        payload["horizon"] = arguments.horizon
        payload["horizon_value_at_risk"] = many
        payload["square_root_value_at_risk"] = one * math.sqrt(arguments.horizon)
        payload["square_root_ratio"] = many / (one * math.sqrt(arguments.horizon))
        payload["stationary_calm"] = start[0]
    if arguments.json:
        return payload

    print(
        f"{panel.observations} observations, {arguments.components} regimes, "
        f"log-likelihood {fitted.log_likelihood:.4f} after {fitted.iterations} "
        f"iterations.\n",
        file=stream,
    )
    if fitted.degenerate:
        print(
            "A component is sitting on the variance floor. The likelihood of a "
            "normal mixture is unbounded, so this is the search running away "
            "rather than converging, and the fit below is a property of the "
            "floor as much as of the data.\n",
            file=stream,
        )
    rows = [["regime", "weight", "mean", "deviation", "share of the tail"]]
    for one_regime in payload["regimes"]:
        rows.append(
            [
                "calm" if one_regime is payload["regimes"][0] else "stressed",
                f"{one_regime['weight']:.4f}",
                f"{one_regime['mean']:+.6f}",
                f"{one_regime['deviation']:.6f}",
                f"{one_regime['tail_share']:.4f}",
            ]
        )
    table(rows, stream)
    print(
        f"\nAt {100 * arguments.confidence:g}% the value at risk is "
        f"{risk.value_at_risk:.6f} and the expected shortfall "
        f"{risk.expected_shortfall:.6f}. Averaging the regimes' own expected "
        f"shortfalls gives {risk.averaged:.6f}, which is "
        f"{100 * risk.averaging_error:+.1f}% -- the tail is "
        f"{100 * payload['regimes'][-1]['tail_share']:.1f}% the widest regime, "
        "not a blend of the two.",
        file=stream,
    )
    if arguments.horizon > 1:
        print(
            f"\nOver {arguments.horizon} periods under a chain staying calm "
            f"{arguments.stay_calm:g} and stressed {arguments.stay_stressed:g}, "
            f"the value at risk is {payload['horizon_value_at_risk']:.6f} against "
            f"{payload['square_root_value_at_risk']:.6f} from the square-root "
            f"rule, a ratio of {payload['square_root_ratio']:.4f}, from the "
            f"chain's own stationary start of {start[0]:.4f} calm. Which side "
            "of one that lands on depends on the confidence level and on "
            "whether the regimes differ in mean as well as in volatility.",
            file=stream,
        )
    return payload


COMMANDS = {
    "worst-case": command_worst_case,
    "risk": command_risk,
    "contributions": command_contributions,
    "parity": command_parity,
    "drawdown": command_drawdown,
    "factors": command_factors,
    "validate": command_validate,
    "volatility": command_volatility,
    "tail": command_tail,
    "copula": command_copula,
    "bars": command_bars,
    "score": command_score,
    "expectile": command_expectile,
    "spectrum": command_spectrum,
    "portfolio": command_portfolio,
    "stress": command_stress,
    "bounds": command_bounds,
    "clean": command_clean,
    "curvature": command_curvature,
    "regime": command_regime,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shortfall",
        description=(
            "Portfolio risk over a file of returns. The file has a header row of "
            "column names and one row per period; a leading non-numeric column is "
            "taken as dates."
        ),
    )
    # Worth having for its own sake, and it doubles as the cheapest possible
    # smoke test of an install: it imports the package and prints something.
    parser.add_argument("--version", action="version", version=f"shortfall {__version__}")
    parser.add_argument("--json", action="store_true", help="emit machine-readable output")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def common(sub: argparse.ArgumentParser, *, weights: bool = True, shrink: bool = True) -> None:
        sub.add_argument("returns", type=Path, help="CSV of periodic returns")
        if weights:
            sub.add_argument(
                "--weights",
                help="comma-separated portfolio weights; equal weights if omitted. "
                "Not normalised: weights summing to 0.8 mean 20%% in cash.",
            )
        if shrink:
            sub.add_argument(
                "--shrink",
                action="store_true",
                help="use the Ledoit-Wolf shrinkage covariance instead of the sample one",
            )
            sub.add_argument(
                "--shrink-target",
                choices=[member.value for member in ShrinkageTarget],
                default=None,
                help="what the shrinkage pulls towards, and implies --shrink "
                "(default: constant_correlation); single_factor takes the "
                "equal-weighted average of the file's columns as the market",
            )

    risk = subparsers.add_parser("risk", help="value at risk and expected shortfall")
    common(risk)
    risk.add_argument("--confidence", type=float, default=0.99)
    risk.add_argument(
        "--distribution",
        default="normal",
        choices=["normal", "student-t", "cornish-fisher"],
    )
    risk.add_argument("--degrees", type=float, default=5.0)
    risk.add_argument(
        "--periods", type=float, default=None, help="periods per year, for annualising"
    )

    contributions = subparsers.add_parser(
        "contributions", help="Euler allocation of risk across positions"
    )
    common(contributions)
    contributions.add_argument("--confidence", type=float, default=0.99)
    contributions.add_argument(
        "--measure", default="volatility", choices=["volatility", "var", "shortfall"]
    )

    parity = subparsers.add_parser("parity", help="equal risk contribution weights")
    common(parity, weights=False)

    curvature = subparsers.add_parser(
        "curvature",
        help="second-order risk, beside the delta-only number it replaces",
        description=(
            "Value at risk and expected shortfall for a book that is quadratic "
            "in its factors, exactly rather than by expansion: the cumulants of "
            "the quadratic form are closed and the tail is a saddlepoint. The "
            "number worth looking at is the worst case, which a long-gamma book "
            "has and a delta-only model does not -- above a confidence that "
            "depends on the book, a delta-only number is a loss the book cannot "
            "sustain. The returns file supplies the factor covariance; --delta "
            "and one of --gamma or --gamma-diagonal supply the exposure."
        ),
    )
    common(curvature, weights=False)
    curvature.add_argument(
        "--delta",
        required=True,
        help="comma-separated first derivatives, one per column of the returns file",
    )
    curvature.add_argument(
        "--gamma", type=Path, default=None, help="CSV of the full second-derivative matrix"
    )
    curvature.add_argument(
        "--gamma-diagonal",
        dest="gamma_diagonal",
        default=None,
        help="comma-separated diagonal, for a book with no cross-gamma. A short "
        "book's diagonal is negative and needs the equals form, "
        "--gamma-diagonal=-40,-30, because a leading minus reads as another option.",
    )
    curvature.add_argument(
        "--theta",
        type=float,
        default=0.0,
        help="profit at an unchanged factor level, as a decimal",
    )
    curvature.add_argument(
        "--theta-funded",
        dest="theta_funded",
        action="store_true",
        help="set the theta so the expected profit is zero, which is the "
        "configuration the comparison is interesting in",
    )
    curvature.add_argument("--confidence", type=float, default=0.99)

    path = subparsers.add_parser("drawdown", help="drawdown and path statistics")
    common(path)
    path.add_argument("--periods", type=float, default=None, help="periods per year")

    factors = subparsers.add_parser("factors", help="factor exposures and attribution")
    common(factors)
    factors.add_argument("--factors", type=Path, required=True, help="CSV of factor returns")

    moving = subparsers.add_parser(
        "volatility",
        help="fit a GARCH(1,1) and report what it forecasts",
        description=(
            "Fits a conditional volatility model by maximum likelihood. The "
            "horizon figure is what square-root-of-time approximates, and the "
            "ratio between them says by how much and in which direction."
        ),
    )
    common(moving)
    moving.add_argument("--column", default=None, help="fit this column rather than the portfolio")
    moving.add_argument(
        "--horizon", type=int, default=10, help="periods ahead to aggregate. Defaults to 10."
    )
    moving.add_argument(
        "--innovation",
        choices=["auto", "normal", "student-t"],
        default="auto",
        help="the shape assumed for the standardised residuals. 'auto' tests "
        "whether a fat tail is there by likelihood ratio and uses one only if it "
        "is. Defaults to auto.",
    )
    moving.add_argument(
        "--confidence",
        type=float,
        default=0.99,
        help="confidence for the conditional value at risk and expected "
        "shortfall. Defaults to 0.99.",
    )
    moving.add_argument(
        "--paths",
        type=int,
        default=0,
        help="simulate the horizon risk from this many paths. Off by default. "
        "The horizon quantile is not analytic — the sum of the innovations is "
        "not a member of the family they came from — so this is the only honest "
        "route to a multi-period figure.",
    )
    moving.add_argument(
        "--convention",
        choices=["simple", "log"],
        default="simple",
        help="whether the returns in the file are simple or log returns. It "
        "changes nothing about the fit and everything about a horizon longer "
        "than one period: the horizon return of a log series is the sum of its "
        "periods and the horizon return of a simple series is their product, "
        "and adding simple returns overstates a loss. Defaults to simple, "
        "which is this library's default everywhere.",
    )
    moving.add_argument(
        "--draw",
        choices=["bootstrap", "parametric"],
        default="bootstrap",
        help="where simulated innovations come from. 'bootstrap' resamples the "
        "model's own standardised residuals and assumes no tail shape; "
        "'parametric' draws from the fitted distribution. Defaults to bootstrap.",
    )
    moving.add_argument(
        "--seed",
        type=int,
        default=0,
        help="seed for the simulation, so two identical calls agree. Defaults to 0.",
    )
    moving.add_argument(
        "--variance-targeting",
        action="store_true",
        help="fix the long-run variance to the sample variance and estimate only "
        "the two dynamic parameters, which is more robust on a short sample",
    )
    moving.add_argument(
        "--leverage",
        action="store_true",
        help="add a leverage term, so that a loss raises the next variance by "
        "more than a gain of the same size. Off by default.",
    )

    extreme = subparsers.add_parser(
        "tail",
        help="fit a generalised Pareto to the exceedances and read the far tail",
        description=(
            "Fits the tail on its own rather than fitting the whole distribution "
            "and asking about the tail. The figure it returns can exceed every "
            "loss in the file, which is the point; the report says how many "
            "observations the extrapolation rests on."
        ),
    )
    common(extreme)
    extreme.add_argument("--column", default=None, help="fit this column rather than the portfolio")
    extreme.add_argument(
        "--confidence",
        type=float,
        default=0.999,
        help="confidence for the value at risk and expected shortfall. Defaults "
        "to 0.999, which is where this estimator earns its keep.",
    )
    extreme.add_argument(
        "--tail-fraction",
        type=float,
        default=0.05,
        help="fraction of the sample to fit above. Defaults to 0.05, which is "
        "where the applied literature starts rather than a recommendation: use "
        "--curve and then --threshold.",
    )
    extreme.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="fit above this loss instead, as a positive fraction. 0.02 is a 2%% loss.",
    )
    extreme.add_argument(
        "--method",
        choices=[method.value for method in TailMethod],
        default=TailMethod.MAXIMUM_LIKELIHOOD.value,
        help="how to estimate the two parameters. Maximum likelihood is the "
        "default and the only one with a usable standard error; the moment "
        "estimator is steadier on a few dozen exceedances and cannot report a "
        "shape at or above one at all.",
    )
    extreme.add_argument(
        "--curve",
        type=int,
        default=0,
        metavar="POINTS",
        help="also print the mean excess curve with this many points, which is "
        "how the threshold gets chosen rather than defaulted into",
    )

    dependence = subparsers.add_parser(
        "copula",
        help="portfolio risk with the dependence fitted separately from the marginals",
        description=(
            "Every other multi-asset route here ties the joint distribution to a "
            "covariance matrix, which forces the probability of two assets being "
            "in their own tails together to zero under a normal and to one number "
            "for every pair under a multivariate t. This fits the dependence to "
            "the ranks and each marginal on its own, then puts them back together "
            "by simulation, and prints the Gaussian-copula figure beside its own "
            "so the assumption can be priced rather than argued about."
        ),
    )
    common(dependence, shrink=False)
    dependence.add_argument("--confidence", type=float, default=0.99)
    dependence.add_argument(
        "--family",
        choices=[*(family.value for family in Family), BEST_FAMILY],
        default=Family.STUDENT_T.value,
        help="which copula to fit, or best to fit all four and keep the highest "
        "copula likelihood. The Student-t has one extra parameter, the "
        "degrees of freedom, and it is what carries joint tail arrival; the "
        "Gaussian is the special case it is compared against. Clayton puts its "
        "dependence in the lower tail only, where every asset falls at once, and "
        "Gumbel in the upper tail only; each has one parameter for the panel, "
        "read off the average Kendall tau.",
    )
    dependence.add_argument(
        "--marginal",
        choices=[marginal.value for marginal in Marginal],
        default=Marginal.EMPIRICAL.value,
        help="where each asset's own distribution comes from. Empirical assumes "
        "no shape and cannot produce a draw past that asset's worst observation; "
        "extreme_value splices a fitted generalised Pareto onto the loss tail, "
        "which extrapolates deliberately.",
    )
    dependence.add_argument(
        "--degrees",
        type=float,
        default=None,
        help="fix the copula degrees of freedom instead of fitting them, which is "
        "how to ask what a heavier joint tail would cost rather than what this "
        "sample supports",
    )
    dependence.add_argument(
        "--paths",
        type=int,
        default=40_000,
        help="simulated paths. The default takes a few seconds; the reported "
        "standard error is what says whether it was enough.",
    )
    dependence.add_argument(
        "--pairs",
        type=int,
        default=10,
        help="how many pairs of the tail dependence table to print, worst first",
    )
    dependence.add_argument("--seed", type=int, default=0)

    ranked = subparsers.add_parser(
        "score",
        help="rank two forecast series by a strictly consistent score",
        description=(
            "'validate' asks whether one model is adequate. This asks which of "
            "two is better, which needs a scoring function that is minimised at "
            "the truth rather than a hypothesis test. Expected shortfall has no "
            "such score of its own, so the pair is scored jointly by the "
            "Fissler-Ziegel function; with no shortfall columns it falls back "
            "to the pinball loss, which is consistent for the quantile alone. "
            "The obvious alternative -- a pinball loss plus a squared error on "
            "the breaches -- is not consistent, and its optimum sits about a "
            "third above the truth, which is why it is not offered."
        ),
    )
    ranked.add_argument("forecasts", type=Path, help="CSV of returns and forecasts")
    ranked.add_argument(
        "--returns-column", default="return", help="column holding the realised return"
    )
    ranked.add_argument(
        "--var-columns",
        nargs=2,
        default=("var_a", "var_b"),
        metavar=("FIRST", "SECOND"),
        help="the two value-at-risk columns to compare, as positive losses",
    )
    ranked.add_argument(
        "--es-columns",
        nargs=2,
        default=None,
        metavar=("FIRST", "SECOND"),
        help=(
            "the two expected-shortfall columns; omit to score the quantile "
            "alone with the pinball loss"
        ),
    )
    ranked.add_argument("--confidence", type=float, default=0.975)
    ranked.add_argument(
        "--lags",
        type=int,
        default=None,
        help="bandwidth for the long-run variance; the default is the usual rule",
    )

    checked = subparsers.add_parser(
        "validate",
        help="score a value-at-risk forecast series against realised returns",
        description=(
            "Takes a CSV with one row per period holding the realised return and "
            "the forecast made for that period. The rows are used as they stand: "
            "a forecast series is one-step-ahead, and lining it up is the caller's "
            "job because only the caller knows how the file was built."
        ),
    )
    checked.add_argument("forecasts", type=Path, help="CSV of returns and forecasts")
    checked.add_argument(
        "--returns-column", default="return", help="column holding the realised return"
    )
    checked.add_argument(
        "--var-column",
        default="var",
        help="column holding the value-at-risk forecast, as a positive loss",
    )
    checked.add_argument(
        "--es-column",
        default=None,
        help="column holding the expected-shortfall forecast; omit to skip those tests",
    )
    checked.add_argument("--confidence", type=float, default=0.99)
    checked.add_argument(
        "--replications",
        type=int,
        default=0,
        help="simulate the expected-shortfall null this many times for a p-value",
    )
    checked.add_argument(
        "--distribution",
        default="normal",
        choices=["normal", "student-t"],
        help="the predictive distribution the forecasts were built under, "
        "which is what the simulated null draws from",
    )
    checked.add_argument("--degrees", type=float, default=5.0)
    checked.add_argument("--seed", type=int, default=0)
    expectile = subparsers.add_parser(
        "expectile",
        help="the coherent and elicitable risk measure, and what its level means",
        description=(
            "Reports the sample expectile of a portfolio beside the normal and "
            "Student-t closed forms, translates the level into the expected "
            "shortfall it reproduces, and then carries that level over to a "
            "fatter-tailed fit to show what the translation costs. The last "
            "number is the point: a confidence level means the same thing on "
            "every book and an expectile level does not."
        ),
    )
    expectile.add_argument("returns", type=Path, help="CSV of returns")
    expectile.add_argument(
        "--weights", default=None, help="portfolio weights; equal weights if omitted"
    )
    expectile.add_argument("--level", type=float, default=0.99, help="the expectile level, tau")
    expectile.add_argument(
        "--confidence",
        type=float,
        default=0.975,
        help="the expected-shortfall confidence the level is matched against",
    )
    expectile.add_argument("--degrees", type=float, default=5.0)

    spectrum = subparsers.add_parser(
        "spectrum",
        help="several spectra matched to one charge, and where each puts the risk",
        description=(
            "Expected shortfall weights every loss inside its slice equally and "
            "everything outside it at nothing. A spectral risk measure replaces "
            "the slice with a weight function, and is coherent exactly when "
            "that function is non-increasing. This matches a Wang transform, an "
            "exponential spectrum and a proportional-hazards spectrum to the "
            "same expected-shortfall charge, so every row is the same headline "
            "number, and then reports the share of it coming from the far tail "
            "-- which is where they stop agreeing. Pass --exponent below one to "
            "include a spectrum that is not coherent and see it fail."
        ),
    )
    spectrum.add_argument("returns", type=Path, help="CSV of returns")
    spectrum.add_argument(
        "--weights", default=None, help="portfolio weights; equal weights if omitted"
    )
    spectrum.add_argument(
        "--confidence",
        type=float,
        default=0.975,
        help="the expected-shortfall confidence every spectrum is matched to",
    )
    spectrum.add_argument(
        "--deep",
        type=float,
        default=0.005,
        help="the cut-off defining the far tail, as a probability",
    )
    spectrum.add_argument(
        "--exponent",
        type=float,
        default=None,
        help=(
            "also price a power spectrum at this exponent; below one it is not "
            "coherent and the report says so"
        ),
    )

    loss = subparsers.add_parser(
        "portfolio",
        help="the loss tail of a portfolio of obligors, by saddlepoint",
        description=(
            "Reads a file of 'default probability,exposure' rows and reports the "
            "exceedance probability of the portfolio loss by the saddlepoint "
            "approximation, beside a normal with the same first two moments and "
            "-- whenever the exposures share a common unit -- the exact answer "
            "by convolution. The saddlepoint's error is therefore measured "
            "rather than claimed. A normal is already wrong by more than a tenth "
            "near the mean of a skewed portfolio, so this is not a deep-tail "
            "curiosity. The conditional mean's numerator is an exact "
            "decomposition over obligors, so the per-name contributions come out "
            "of the total for free."
        ),
    )
    loss.add_argument("obligors", type=Path, help="CSV of probability,exposure rows")
    loss.add_argument(
        "--level",
        type=float,
        default=None,
        help="one loss level; multiples of the mean if omitted",
    )
    loss.add_argument("--top", type=int, default=10, help="how many contributions to print")

    limits = subparsers.add_parser(
        "bounds",
        help="the range value at risk can take when the dependence is unknown",
        description=(
            "Fits a normal loss to each column separately and then says nothing "
            "about how the columns move together, which turns value at risk from "
            "a number into an interval. Both ends are the value at risk of a "
            "coupling that is constructed rather than assumed, and the "
            "covariance-based figure is printed beside them so it can be read as "
            "what it is: one point inside a range that is available without it. "
            "Value at risk is not subadditive, so the top of the range is above "
            "the comonotonic coupling, not equal to it."
        ),
    )
    limits.add_argument("returns", type=Path, help="CSV of returns")
    limits.add_argument(
        "--weights", default=None, help="portfolio weights; equal weights if omitted"
    )
    limits.add_argument("--confidence", type=float, default=0.99)
    limits.add_argument(
        "--points",
        type=int,
        default=512,
        help="tail cells per marginal; the attained bounds tighten as one over this",
    )
    limits.add_argument(
        "--shrink",
        type=float,
        default=0.0,
        help="shrinkage intensity in [0, 1] for the covariance the fitted comparison "
        "uses: 0 is the sample, 1 the target (default: 0)",
    )
    limits.add_argument(
        "--shrink-target",
        choices=[member.value for member in ShrinkageTarget],
        default=None,
        help="what --shrink pulls towards (default: constant_correlation)",
    )

    cleaned = subparsers.add_parser(
        "clean",
        help="which directions of the covariance the data can distinguish",
        description=(
            "Compares the eigenvalues of this panel's correlation matrix against "
            "the band that pure noise would produce at these dimensions, and "
            "flattens the ones inside it. Reports the smallest factor the data "
            "could have detected at all, which is the number the phase exists "
            "for: a direction carrying less than that much extra variance leaves "
            "no trace in the spectrum whatever its true size, so it is absent "
            "from the estimate rather than poorly estimated in it. The optional "
            "comparison splits the file and measures each estimator out of "
            "sample, with equal weighting as the control."
        ),
    )
    cleaned.add_argument("returns", type=Path, help="CSV of returns")
    cleaned.add_argument(
        "--show", type=int, default=10, help="how many eigenvalues to print"
    )
    cleaned.add_argument(
        "--compare",
        action="store_true",
        help="also build a minimum-variance portfolio four ways and measure each",
    )
    cleaned.add_argument(
        "--split",
        type=float,
        default=0.5,
        help="the fraction of the file the comparison estimates on",
    )

    worst = subparsers.add_parser(
        "worst-case",
        help="the worst a plausible set of factor moves can do, and what those moves are",
        description=(
            "The largest loss over the Mahalanobis ellipsoid x' Sigma^-1 x <= "
            "radius^2, exactly rather than by search: in whitened coordinates "
            "that set is a ball and the problem is a trust-region subproblem "
            "with a diagonal Hessian. Printed beside it is the stress test a "
            "risk report actually contains -- one factor at a time, scaled "
            "onto the same ellipsoid so the comparison is fair -- and the "
            "factor move that produces the joint answer, which is the part a "
            "committee can act on. For a book with no gamma the whole exercise "
            "is the radius times the book's volatility, so the fourth row is "
            "the same book with its curvature removed."
        ),
    )
    common(worst, weights=False)
    worst.add_argument(
        "--delta",
        required=True,
        help="comma-separated first derivatives, one per column of the returns file",
    )
    worst.add_argument(
        "--gamma",
        type=Path,
        default=None,
        help="CSV of the full second-derivative matrix. Omit both gamma options "
        "for a book with no curvature, where the answer is the radius times the "
        "book's volatility",
    )
    worst.add_argument(
        "--gamma-diagonal",
        dest="gamma_diagonal",
        default=None,
        help="comma-separated diagonal, for a book with no cross-gamma. A short "
        "book's diagonal is negative and needs the equals form, "
        "--gamma-diagonal=-40,-30, because a leading minus reads as another option.",
    )
    worst.add_argument(
        "--confidence",
        type=float,
        default=0.99,
        help="the probability the ellipsoid holds, which fixes its radius through "
        "the chi-square quantile. Over fifty factors a 99%% ellipsoid has a radius "
        "of 8.73, not 3",
    )
    worst.add_argument(
        "--radius",
        type=float,
        default=None,
        help="name the radius directly, in Mahalanobis units, instead of by its "
        "probability content",
    )

    stressed = subparsers.add_parser(
        "stress",
        help="impose a view by reweighting the scenarios, and price the tail under it",
        description=(
            "Reweights the rows of the returns file so that a view holds exactly, "
            "taking the distribution closest to the original in relative entropy, "
            "and reports the portfolio's risk before and after. Nothing is "
            "discarded, so the dependence between columns survives the stress -- "
            "which is the whole difference from a scenario filter. The report "
            "ends on the comparison that matters. The mean moves by exactly the "
            "regression coefficient a parallel shift would use; the expected "
            "shortfall does not, and which way it misses depends on the view. A "
            "view on a mean moves the tail by about half of what the shift "
            "predicts and a view on a tail probability moves it by nearly twice, "
            "so the shortcut has no correction factor."
        ),
    )
    common(stressed, shrink=False)
    stressed.add_argument(
        "--on",
        default=None,
        metavar="COLUMN",
        help="place the view on one column instead of on the portfolio",
    )
    stressed.add_argument(
        "--mean",
        type=float,
        default=None,
        help="a view on the posterior mean of the column the view is on",
    )
    stressed.add_argument(
        "--below",
        type=float,
        default=None,
        metavar="LEVEL",
        help="a view on the probability of falling below this level",
    )
    stressed.add_argument(
        "--multiple",
        type=float,
        default=2.0,
        help="multiply the observed probability of that event by this, with --below",
    )
    stressed.add_argument(
        "--probability",
        type=float,
        default=None,
        help="set that probability outright instead, with --below",
    )
    stressed.add_argument("--confidence", type=float, default=0.99)
    stressed.add_argument(
        "--confidence-in-view",
        type=float,
        default=1.0,
        metavar="C",
        help="blend the posterior back towards the prior: 1 holds the view exactly",
    )

    regime = subparsers.add_parser(
        "regime",
        help="fit a calm and a stressed state, and the tail they produce together",
        description=(
            "Fits a finite normal mixture to the portfolio's losses and reports "
            "the tail it implies, beside the weighted average of the regimes' "
            "own expected shortfalls. The gap between those two is the point: "
            "the tail of a mixture is almost entirely its widest component "
            "whatever that component's weight, so the average is low, and it is "
            "worse at the levels that get reported. With a horizon it also "
            "compares the aggregated risk against square-root scaling, which "
            "under regime switching is wrong in a direction that depends on the "
            "confidence level."
        ),
    )
    regime.add_argument("returns", type=Path, help="CSV of periodic returns")
    regime.add_argument(
        "--weights", default=None, help="portfolio weights; equal weights if omitted"
    )
    regime.add_argument("--components", type=int, default=2, help="how many regimes")
    regime.add_argument("--confidence", type=float, default=0.99)
    regime.add_argument(
        "--floor",
        type=float,
        default=DEFAULT_FLOOR,
        help="the smallest deviation a regime may take; the likelihood is unbounded without one",
    )
    regime.add_argument(
        "--horizon", type=int, default=1, help="periods to aggregate over, if more than one"
    )
    regime.add_argument("--stay-calm", type=float, default=0.98)
    regime.add_argument("--stay-stressed", type=float, default=0.90)

    bars = subparsers.add_parser(
        "bars",
        help="volatility from open, high, low and close",
        description=(
            "Reads a CSV of open, high, low and close -- with an optional leading "
            "date column and an optional header -- and reports every estimator in "
            "the library beside the close-to-close baseline. The disagreement "
            "between them is the output: a trend inflates the estimators that "
            "assume no drift, an overnight gap deflates the ones that only look "
            "inside the bar, and too few trades deflates all of them."
        ),
    )
    bars.add_argument("--bars", type=Path, required=True, help="CSV of OHLC rows")
    bars.add_argument("--periods", type=float, default=252.0, help="bars per year, for annualising")
    bars.add_argument(
        "--ticks",
        type=int,
        default=None,
        help="price observations within a bar; reports the discretisation correction alongside",
    )
    bars.add_argument("--json", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None, stream: TextIO | None = None) -> int:
    out = stream if stream is not None else sys.stdout
    arguments = build_parser().parse_args(argv)
    try:
        payload = COMMANDS[arguments.command](arguments, out)
    except (InputError, ValueError) as error:
        print(f"shortfall: {error}", file=sys.stderr)
        return 2
    if arguments.json:
        print(json.dumps(payload, indent=2, default=str), file=out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
