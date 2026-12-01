from datetime import datetime, timezone

import pytest

from markovbot.insights.periods import PeriodError, parse_period

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)  # a Tuesday


def p(text, tz="UTC", default="all"):
    return parse_period(text, tz, default=default, now=NOW)


def span(text, tz="UTC"):
    period = p(text, tz)
    return period.start, period.end


def d(*args):
    return datetime(*args)


@pytest.mark.parametrize(
    "text,start,end",
    [
        ("2024", d(2024, 1, 1), d(2025, 1, 1)),
        ("2024-03", d(2024, 3, 1), d(2024, 4, 1)),
        ("2024-3", d(2024, 3, 1), d(2024, 4, 1)),
        ("2024-03-15", d(2024, 3, 15), d(2024, 3, 16)),
        ("March 2024", d(2024, 3, 1), d(2024, 4, 1)),
        ("mar 2024", d(2024, 3, 1), d(2024, 4, 1)),
        ("mart 2024", d(2024, 3, 1), d(2024, 4, 1)),
        ("march", d(2026, 3, 1), d(2026, 4, 1)),
        ("december", d(2026, 12, 1), d(2027, 1, 1)),
        ("q1 2024", d(2024, 1, 1), d(2024, 4, 1)),
        ("2024 Q4", d(2024, 10, 1), d(2025, 1, 1)),
        ("today", d(2026, 12, 1), d(2026, 12, 2)),
        ("yesterday", d(2026, 11, 30), d(2026, 12, 1)),
        ("this week", d(2026, 11, 30), d(2026, 12, 7)),
        ("last week", d(2026, 11, 23), d(2026, 11, 30)),
        ("this month", d(2026, 12, 1), d(2027, 1, 1)),
        ("last month", d(2026, 11, 1), d(2026, 12, 1)),
        ("this year", d(2026, 1, 1), d(2027, 1, 1)),
        ("last year", d(2025, 1, 1), d(2026, 1, 1)),
        ("7d", d(2026, 11, 25), d(2026, 12, 2)),
        ("last 7 days", d(2026, 11, 25), d(2026, 12, 2)),
        ("past 2 weeks", d(2026, 11, 18), d(2026, 12, 2)),
        ("2023..2024", d(2023, 1, 1), d(2025, 1, 1)),
        ("jan 2024 to mar 2024", d(2024, 1, 1), d(2024, 4, 1)),
        ("2024-01 - 2024-06", d(2024, 1, 1), d(2024, 7, 1)),
        ("since march 2024", d(2024, 3, 1), None),
        ("after 2023", d(2024, 1, 1), None),
        ("before 2023", None, d(2023, 1, 1)),
        ("until 2023", None, d(2024, 1, 1)),
        ("all", None, None),
    ],
)
def test_forms(text, start, end):
    assert span(text) == (start, end)


def test_default_and_label():
    assert p("", default="this year").label == "2026"
    assert p(None).contains_all()
    assert p("last 30 days").label == "last 30 days"


def test_timezone_shifts_to_utc():
    start, end = span("2024-03-15", tz="Europe/Istanbul")
    assert start == d(2024, 3, 14, 21) and end == d(2024, 3, 15, 21)


@pytest.mark.parametrize("text", ["blah", "2024-13", "2024-02-30", "2025..2024"])
def test_errors(text):
    with pytest.raises(PeriodError):
        p(text)
