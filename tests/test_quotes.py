from __future__ import annotations

import pytest

from fish.quotes import split_reply


def test_gmail_on_wrote():
    s = split_reply(
        "I disagree, the second vendor is cheaper. On Mon, Jan 2, 2023 at 9:00 AM Jo Smith "
        "<jo@example.org> wrote: We should drop the second vendor."
    )
    assert s.marker == "on_wrote"
    assert s.own == "I disagree, the second vendor is cheaper."
    assert s.quoted.endswith("We should drop the second vendor.")


def test_outlook_from_sent():
    s = split_reply(
        "Agreed. From: Jo Smith <jo@example.org> Sent: Monday, January 2, 2023 9:00 AM "
        "To: Ken Subject: vendor Drop it."
    )
    assert s.marker == "outlook_from_sent"
    assert s.own == "Agreed."


def test_original_message_and_earliest_wins():
    s = split_reply(
        "Fine by me. -----Original Message----- From: Jo Sent: Mon To: Ken "
        "On Sun, Jan 1 Al wrote: older"
    )
    assert s.marker == "original_message"
    assert s.own == "Fine by me."


def test_forward():
    s = split_reply("FYI see below. Forwarded message From: Jo Date: Mon Subject: x text")
    assert s.marker == "forwarded"
    assert s.own == "FYI see below."


def test_no_header_is_reported_not_hidden():
    s = split_reply("Just my own words, nothing quoted.")
    assert s.marker is None
    assert s.own == "Just my own words, nothing quoted."
    assert s.quoted == ""


def test_once_in_text_is_not_a_header():
    s = split_reply("On balance I think we should keep it. Thanks.")
    assert s.marker is None


def test_none_raises():
    with pytest.raises(ValueError):
        split_reply(None)  # type: ignore[arg-type]
