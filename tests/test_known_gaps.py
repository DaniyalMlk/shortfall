"""The README's known-gaps list defends itself.

A list of shortcomings is the first thing in a document to go stale, because
closing a gap is satisfying and deleting the line that described it is not. So
each line carries a predicate, and the predicate holds only while the gap is
real: implement the feature and its line fails, forcing the line out.

Two rules about what belongs on the list:

**Absences, not refusals.** Most of what this library declines to do it
declines on purpose -- an unconverged integral is refused, a sample too short
for the tail it is asked about is refused, an expectile level is not passed off
as a confidence -- and those are documented as behaviour where they belong. A
list of deliberate refusals relabelled as gaps would read as candour and be
worth less than no list at all.

**Call something.** A predicate that searches for a name cannot see the feature
arriving under a different one. Each predicate below either calls an entry
point and observes what happens, or asserts the exact shape of a public
signature, so that a new parameter under any name breaks it.
"""

from __future__ import annotations

import inspect
import random
import re
from collections.abc import Callable
from pathlib import Path

import pytest

from shortfall import (
    BadMixture,
    Family,
    Panel,
    fit_copula,
    fit_mixture,
    horizon_mixture,
    occupation_law,
    stationary,
)

README = Path(__file__).resolve().parent.parent / "README.md"

#: The heading the list lives under, and the heading that ends it.
SECTION = "## Known gaps"
NEXT_SECTION = "## Development"


def parameters(function: Callable[..., object]) -> tuple[str, ...]:
    return tuple(inspect.signature(function).parameters)


def correlated_panel(seed: int, observations: int = 400) -> Panel:
    """Three assets on one common factor, enough for every fit below."""
    rng = random.Random(seed)
    columns: dict[str, list[float]] = {name: [] for name in ("a", "b", "c")}
    for _ in range(observations):
        common = rng.gauss(0.0, 1.0)
        for name in columns:
            columns[name].append(0.01 * (0.7 * common + 0.71 * rng.gauss(0.0, 1.0)))
    return Panel.from_columns(columns)


# --- one predicate per line of the list ----------------------------------- #


def heterogeneous_panel(seed: int, observations: int = 400) -> Panel:
    """Two assets close to each other and a third barely related to either."""
    rng = random.Random(seed)
    columns: dict[str, list[float]] = {"a": [], "b": [], "c": []}
    for _ in range(observations):
        common = rng.gauss(0.0, 1.0)
        columns["a"].append(0.01 * (0.95 * common + 0.31 * rng.gauss(0.0, 1.0)))
        columns["b"].append(0.01 * (0.95 * common + 0.31 * rng.gauss(0.0, 1.0)))
        columns["c"].append(0.01 * (0.2 * common + 0.98 * rng.gauss(0.0, 1.0)))
    return Panel.from_columns(columns)


def an_archimedean_copula_has_one_parameter() -> None:
    """Pairs whose taus differ widely get one tail-dependence figure between them."""
    panel = heterogeneous_panel(5)
    for family in (Family.CLAYTON, Family.GUMBEL):
        fitted = fit_copula(panel, family=family)
        assert isinstance(fitted.parameter, float)
        taus = [fitted.kendall[0][1], fitted.kendall[0][2], fitted.kendall[1][2]]
        assert max(taus) - min(taus) > 0.5, taus
        tails = {(pair.lower_tail, pair.upper_tail) for pair in fitted.tail_dependence()}
        assert len(tails) == 1, tails
    # No argument through which a grouping, a nesting or a per-pair parameter
    # could be passed.
    assert parameters(fit_copula) == ("panel", "family", "degrees_of_freedom")


def the_regime_chain_has_two_states() -> None:
    """A mixture can have three components; the chain over them cannot have three states."""
    rng = random.Random(11)
    sample = [rng.gauss(0.0, 0.01) for _ in range(300)]
    sample += [rng.gauss(-0.02, 0.03) for _ in range(60)]
    sample += [rng.gauss(0.01, 0.005) for _ in range(60)]
    assert len(fit_mixture(sample, 3).mixture.components) == 3
    with pytest.raises(BadMixture, match="two states"):
        occupation_law((0.9, 0.8, 0.7), (0.5, 0.3, 0.2), 5)  # type: ignore[arg-type]
    with pytest.raises(BadMixture, match="two states"):
        stationary((0.9, 0.8, 0.7))  # type: ignore[arg-type]
    assert parameters(horizon_mixture) == ("calm", "stressed", "persistence", "start", "periods")


GAPS: tuple[tuple[str, Callable[[], None]], ...] = (
    (
        "An Archimedean copula has one parameter for every pair.",
        an_archimedean_copula_has_one_parameter,
    ),
    (
        "The regime chain has two states.",
        the_regime_chain_has_two_states,
    ),
)


def gaps_section() -> str:
    """The text from the list's heading up to the heading that follows it."""
    text = README.read_text(encoding="utf-8")
    start = text.index(SECTION)
    end = text.index(NEXT_SECTION, start + len(SECTION))
    return text[start:end]


def rendered_bullets() -> list[str]:
    """The bold lead of each bullet under the heading, in page order."""
    return re.findall(r"^- \*\*(.+?)\*\*", gaps_section(), re.MULTILINE)


@pytest.mark.parametrize("line, predicate", GAPS, ids=[line for line, _ in GAPS])
def test_the_gap_is_still_real(line: str, predicate: Callable[[], None]) -> None:
    predicate()


@pytest.mark.parametrize("line", [line for line, _ in GAPS])
def test_the_line_is_still_on_the_page(line: str) -> None:
    assert line in rendered_bullets(), f"not a bullet under {SECTION!r}: {line!r}"


def test_the_page_lists_nothing_that_has_no_predicate() -> None:
    """Same lines, same order: a bullet added to the page needs a predicate too."""
    assert rendered_bullets() == [line for line, _ in GAPS]


def test_every_predicate_is_distinct() -> None:
    predicates = [predicate for _, predicate in GAPS]
    assert len({p.__name__ for p in predicates}) == len(predicates)


def test_a_bold_lead_does_not_wrap() -> None:
    """A lead broken across two lines is invisible to the bullet reader.

    The reader matches within a line, so a wrapped lead is not seen and the page
    appears to list one gap fewer. The first draft of this list had exactly
    that: the copula line's lead ran onto a second line, and only the
    same-lines check noticed. This names the cause rather than the symptom.
    """
    for line in gaps_section().splitlines():
        if line.startswith("- **"):
            assert line.count("**") >= 2, f"the bold lead wraps: {line!r}"


def test_the_section_ends_at_the_heading_that_follows_it() -> None:
    """The list is bounded by the next ``## `` heading, whatever it is called.

    ``NEXT_SECTION not in gaps_section()`` looks like it checks this and cannot
    fail, because the slice is cut at that heading. What can go wrong is a new
    section inserted between the two, whose bullets would then be read as gaps.
    """
    headings = re.findall(r"^## .+$", README.read_text(encoding="utf-8"), re.MULTILINE)
    assert SECTION in headings
    following = headings[headings.index(SECTION) + 1]
    assert following == NEXT_SECTION, (
        f"the list is bounded by {NEXT_SECTION!r} and is followed by {following!r}"
    )
