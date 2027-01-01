"""Measure what the choice of copula family does to a loss figure, against the truth.

A portfolio whose assets fall together more often than they rise together is
the case the Archimedean families exist for. This script draws such a book from
a Clayton copula, where the true expected shortfall can be computed by brute
force, fits all four families to the same sample, and reports how far each
lands from the truth. Then it draws a book with no tail dependence at all and
asks the question that decides whether the first result is worth anything:
does a one-tail family invent the crash it was built to describe?

Four things, all of them measured:

1. The true 99% expected shortfall of the book, from 400,000 draws of the model
   that generated the data.
2. How far each fitted family lands from it, over three samples and three
   simulation seeds each.
3. Which family the copula likelihood ranks first on each sample.
4. On data from a Gaussian copula, the premium Clayton reports anyway, and
   which family the likelihood ranks first there.

Exits non-zero if any of them moves, so a change to the fit, the densities or
the sampler cannot quietly rewrite a figure the README quotes.

Run with ``python examples/one_tailed_copula.py``.
"""

from __future__ import annotations

import math
import random
import sys
from collections.abc import Callable

from shortfall import (
    Family,
    Panel,
    copula_risk,
    fit_copula,
    historical_risk,
    normal_cdf,
    normal_ppf,
)

ASSETS = 5
OBSERVATIONS = 1_500
PATHS = 20_000
TAU = 0.35
CONFIDENCE = 0.99
SAMPLES = (100, 101, 102)
SIMULATION_SEEDS = (0, 1, 2)
TRUTH_DRAWS = 400_000
SCALE = 0.01
WEIGHTS = [1.0 / ASSETS] * ASSETS

Draw = Callable[[random.Random], list[float]]


def clayton_draw(rng: random.Random) -> list[float]:
    """Marshall and Olkin's construction, written out here rather than imported.

    One gamma frailty ``V`` with shape ``1/theta`` shared by every asset, then
    ``u_i = (1 + E_i / V)^(-1/theta)`` for independent unit exponentials. The
    library samples the same way; this is a second transcription, so the data
    the fits are judged on does not come from the code being judged.
    """
    theta = 2.0 * TAU / (1.0 - TAU)
    frailty = rng.gammavariate(1.0 / theta, 1.0)
    return [
        math.pow(1.0 + rng.expovariate(1.0) / frailty, -1.0 / theta)
        for _ in range(ASSETS)
    ]


def gaussian_draw(rng: random.Random) -> list[float]:
    """Equicorrelated normals at the correlation with the same Kendall tau."""
    rho = math.sin(math.pi * TAU / 2.0)
    common = rng.gauss(0.0, 1.0)
    return [
        normal_cdf(math.sqrt(rho) * common + math.sqrt(1.0 - rho) * rng.gauss(0.0, 1.0))
        for _ in range(ASSETS)
    ]


def panel_from(draw: Draw, seed: int) -> Panel:
    """Normal marginals at 1% on the copula ``draw`` samples from."""
    rng = random.Random(seed)
    columns: dict[str, list[float]] = {f"a{i}": [] for i in range(ASSETS)}
    for _ in range(OBSERVATIONS):
        for i, value in enumerate(draw(rng)):
            columns[f"a{i}"].append(SCALE * normal_ppf(value))
    return Panel.from_columns(columns)


def true_expected_shortfall() -> float:
    rng = random.Random(2027)
    returns = [
        sum(w * SCALE * normal_ppf(u) for w, u in zip(WEIGHTS, clayton_draw(rng), strict=True))
        for _ in range(TRUTH_DRAWS)
    ]
    return historical_risk(returns, confidence=CONFIDENCE).expected_shortfall


def percent(value: float) -> str:
    return f"{value:+.1%}"


def main() -> dict[str, object]:
    truth = true_expected_shortfall()
    print(
        f"{ASSETS} assets, {OBSERVATIONS:,} observations from a Clayton copula at "
        f"tau {TAU}, normal marginals; {PATHS:,} paths, "
        f"{len(SAMPLES)} samples x {len(SIMULATION_SEEDS)} seeds\n"
    )
    print(f"true {CONFIDENCE:.0%} expected shortfall  {truth:.4f}  ({TRUTH_DRAWS:,} draws)\n")

    shortfalls: dict[Family, list[float]] = {family: [] for family in Family}
    winners: list[Family] = []
    margins: list[float] = []
    degrees: list[float] = []
    for sample in SAMPLES:
        panel = panel_from(clayton_draw, sample)
        fits = {family: fit_copula(panel, family=family) for family in Family}
        winners.append(max(fits, key=lambda family: fits[family].log_likelihood))
        margins.append(
            fits[Family.CLAYTON].log_likelihood
            - max(fits[f].log_likelihood for f in Family if f is not Family.CLAYTON)
        )
        fitted_degrees = fits[Family.STUDENT_T].degrees_of_freedom
        assert fitted_degrees is not None
        degrees.append(fitted_degrees)
        for seed in SIMULATION_SEEDS:
            for family in Family:
                result = copula_risk(
                    panel,
                    WEIGHTS,
                    confidence=CONFIDENCE,
                    family=family,
                    degrees_of_freedom=(
                        fitted_degrees if family is Family.STUDENT_T else None
                    ),
                    paths=PATHS,
                    seed=seed,
                )
                shortfalls[family].append(result.expected_shortfall / truth - 1.0)

    print("family     against the truth   range")
    measured: dict[str, str] = {}
    for family in Family:
        values = shortfalls[family]
        mean = math.fsum(values) / len(values)
        measured[family.value] = percent(mean)
        print(
            f"{family.value:<10} {percent(mean):>8}            "
            f"{percent(min(values))} to {percent(max(values))}"
        )
    clayton_first = sum(1 for winner in winners if winner is Family.CLAYTON)
    print(
        f"\nfitted t degrees of freedom {min(degrees):.1f} to {max(degrees):.1f}; "
        f"the likelihood ranks Clayton first on {clayton_first} of {len(SAMPLES)}, "
        f"by at least {min(margins):.0f}\n"
    )

    premiums: list[float] = []
    control_winners: list[Family] = []
    control_margins: list[float] = []
    compared = (Family.GAUSSIAN, Family.CLAYTON, Family.GUMBEL)
    for sample in SAMPLES:
        panel = panel_from(gaussian_draw, sample)
        fits = {family: fit_copula(panel, family=family) for family in compared}
        control_winners.append(max(fits, key=lambda family: fits[family].log_likelihood))
        control_margins.append(
            fits[Family.GAUSSIAN].log_likelihood
            - max(fits[Family.CLAYTON].log_likelihood, fits[Family.GUMBEL].log_likelihood)
        )
        for seed in SIMULATION_SEEDS:
            result = copula_risk(
                panel, WEIGHTS, confidence=CONFIDENCE, family=Family.CLAYTON,
                paths=PATHS, seed=seed,
            )
            premiums.append(result.tail_dependence_premium)
    premium = math.fsum(premiums) / len(premiums)
    gaussian_first = sum(1 for winner in control_winners if winner is Family.GAUSSIAN)
    print(
        f"on a Gaussian copula at the same tau, Clayton still reports a premium of "
        f"{percent(premium)} ({percent(min(premiums))} to {percent(max(premiums))}); "
        f"the likelihood ranks the Gaussian first on {gaussian_first} of {len(SAMPLES)}, "
        f"by at least {min(control_margins):.0f}"
    )
    return {
        "truth": f"{truth:.4f}",
        **measured,
        "clayton_first": clayton_first,
        "clayton_margin": f"{min(margins):.0f}",
        "premium": percent(premium),
        "gaussian_first": gaussian_first,
        "gaussian_margin": f"{min(control_margins):.0f}",
    }


#: The figures the README quotes. A change that moves one is a change to what
#: the page claims, and has to be made there too.
EXPECTED: dict[str, object] = {
    "truth": "0.0251",
    "gaussian": "-16.9%",
    "student_t": "-16.5%",
    "clayton": "-3.1%",
    "gumbel": "-28.9%",
    "clayton_first": 3,
    "clayton_margin": "367",
    "premium": "+21.5%",
    "gaussian_first": 3,
    "gaussian_margin": "259",
}


def moved(figures: dict[str, object]) -> dict[str, tuple[object, object]]:
    """Every quoted figure the run did not reproduce, as (measured, expected)."""
    return {
        key: (figures.get(key), value)
        for key, value in EXPECTED.items()
        if figures.get(key) != value
    }


if __name__ == "__main__":
    figures = main()
    print("\n", figures)
    moved_figures = moved(figures)
    if moved_figures:
        print(f"\nfigures moved (measured, expected): {moved_figures}", file=sys.stderr)
        sys.exit(1)
