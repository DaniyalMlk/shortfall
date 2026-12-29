"""The front page's count of the roadmap is the roadmap's own count.

A number written into prose is a claim that stops being true quietly. The
README said "All seven phases are done" and enumerated seven; the roadmap has
twenty-nine phase sections. The sentence was true when it was written, nothing
recomputed it, and the suite stayed green because nothing in it read either
document — so the front page understated the library by twenty-two phases.

The suite size on the same page had a related problem, fixed in
:mod:`tests.test_readme_evidence`: the guard over it read only the *first*
figure the page states, and the page states two.

Four things are asserted here, each demonstrated to fail by being broken the
way the bug would break it:

* the phase count the README states equals the number of sections the roadmap
  has;
* no two phases share a number;
* the numbering has no gap;
* the headings ascend, so a phase is not filed out of order.

The last three are not what went wrong this time. They are cheap, and a
document whose count is checked while its numbering is not can still be a
document with two phase sevens in it — which is a real way for a roadmap to
drift and one that a count alone cannot see.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
ROADMAP = ROOT / "ROADMAP.md"

#: A phase heading: ``## Phase 12 — Something``. The dash is an em dash in
#: every heading, and matching it rather than any dash keeps a hyphen inside a
#: title from being read as the separator.
HEADING = re.compile(r"^## Phase (\d+) — (.+)$", re.MULTILINE)

#: The sentence the count is written in, on the front page.
STATED_COUNT = re.compile(r"All ([a-z]+(?:-[a-z]+)?) phases are done")

#: The count is written as a word, so the words that could plausibly appear are
#: mapped rather than a numeral being required. A count outside this range needs
#: a line added here, which is the point at which somebody notices the document
#: is being counted.
_UNITS = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_TENS = ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def _spelled(number: int) -> str:
    """English for 0 to 99, hyphenated the way the front page writes it."""
    if number < 20:
        return _UNITS[number]
    tens, units = divmod(number, 10)
    return _TENS[tens - 2] + ("" if units == 0 else "-" + _UNITS[units])


#: Built by rule rather than typed out. A typed table ran one entry ahead of the
#: roadmap and so failed on every new phase until someone extended it by hand,
#: which made adding a phase a two-file change for no reason the gate cared about.
WORDS = {_spelled(number): number for number in range(100)}


def phase_numbers(roadmap: str) -> list[int]:
    """Every phase number in the roadmap, in the order it appears."""
    return [int(number) for number, _ in HEADING.findall(roadmap)]


def stated_phase_count(readme: str) -> int:
    """The phase count the front page claims, read off its own sentence."""
    found = STATED_COUNT.search(readme)
    assert found is not None, (
        "the README no longer states a phase count in the form this gate reads. "
        "Either the sentence moved, in which case fix the pattern, or the claim "
        "was deleted, in which case delete this check with it rather than "
        "leaving a pattern that matches nothing and passes."
    )
    word = found.group(1)
    assert word in WORDS, f"unmapped number word {word!r}; add it to WORDS"
    return WORDS[word]


@pytest.fixture(scope="module")
def roadmap() -> str:
    return ROADMAP.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def readme() -> str:
    return README.read_text(encoding="utf-8")


def test_the_front_page_count_is_the_number_of_phases(readme: str, roadmap: str) -> None:
    """The README's stated count equals the sections the roadmap has.

    This is the check the defect needed: the sentence said seven and the
    roadmap had twenty-nine.
    """
    numbers = phase_numbers(roadmap)
    stated = stated_phase_count(readme)
    assert stated == len(numbers), (
        f"the README claims {stated} phases and the roadmap has {len(numbers)} "
        "sections"
    )


def test_no_two_phases_share_a_number(roadmap: str) -> None:
    """Each phase number appears once."""
    numbers = phase_numbers(roadmap)
    repeated = {n: c for n, c in Counter(numbers).items() if c > 1}
    assert not repeated, f"phase numbers used more than once: {repeated}"


def test_the_numbering_has_no_gap(roadmap: str) -> None:
    """The numbers run 1 to N with nothing missing."""
    numbers = phase_numbers(roadmap)
    expected = set(range(1, len(numbers) + 1))
    assert set(numbers) == expected, (
        f"missing: {sorted(expected - set(numbers))}; "
        f"unexpected: {sorted(set(numbers) - expected)}"
    )


def test_the_headings_ascend(roadmap: str) -> None:
    """A phase is filed in the order its number says."""
    numbers = phase_numbers(roadmap)
    out_of_order = [
        (numbers[i], numbers[i + 1])
        for i in range(len(numbers) - 1)
        if numbers[i + 1] <= numbers[i]
    ]
    assert not out_of_order, f"headings out of order at: {out_of_order}"


def test_the_probe_reads_a_roadmap_worth_counting(roadmap: str) -> None:
    """The checks above are not passing because they found nothing.

    Every assertion here is satisfied by an empty roadmap: a count of zero
    equals a count of zero, and an empty list has no duplicates, no gaps and no
    disorder. So the probe is required to have read something, with a loose
    bound — the claim is that phases were found at all, not that there are
    exactly this many.
    """
    numbers = phase_numbers(roadmap)
    assert len(numbers) >= 20, (
        f"the heading probe found {len(numbers)} phases; the roadmap had 29 when "
        "this was written, and a sharp drop means the pattern stopped matching"
    )
    assert numbers[0] == 1, f"the first phase found is numbered {numbers[0]}"


#: Any unchecked item, and an unchecked item that mentions a release however
#: it is worded. The release was open twice, worded differently each time.
UNCHECKED = re.compile(r"^\s*- \[ \]", re.MULTILINE)
OPEN_RELEASE_ITEM = re.compile(r"^- \[ \] .*\brelease\b", re.MULTILINE | re.IGNORECASE)
RELEASE_ITEM = re.compile(r"^- \[( |x)\] A first release on the index", re.MULTILINE)


def release_recorded(roadmap: str) -> bool:
    found: list[str] = RELEASE_ITEM.findall(roadmap)
    assert len(found) == 1, f"expected one release item in the roadmap, found {len(found)}"
    return found[0] == "x"


def test_a_page_that_says_every_phase_is_done_has_no_open_item(
    readme: str, roadmap: str
) -> None:
    """The page said all thirty-two phases were done with two items still open."""
    stated_phase_count(readme)  # the claim is on the page, so it has to be true
    assert UNCHECKED.findall(roadmap) == []


def test_the_release_stays_recorded(roadmap: str) -> None:
    """0.1.0 is published, and a published version is permanent."""
    assert release_recorded(roadmap)


def test_no_open_item_waits_on_a_release(roadmap: str) -> None:
    assert OPEN_RELEASE_ITEM.findall(roadmap) == []


def test_an_open_release_item_is_seen_however_it_is_worded() -> None:
    assert len(OPEN_RELEASE_ITEM.findall("- [ ] A first release on the package index\n")) == 1
    assert OPEN_RELEASE_ITEM.findall("- [x] A first release on the index: 0.1.0\n") == []


@pytest.mark.parametrize(("box", "expected"), [("x", True), (" ", False)])
def test_release_recorded_reads_the_box(box: str, expected: bool) -> None:
    assert release_recorded(f"- [{box}] A first release on the index: 0.1.0\n") is expected


def test_a_missing_release_item_is_an_error() -> None:
    with pytest.raises(AssertionError, match="found 0"):
        release_recorded("## Phase 8 — X\n")
