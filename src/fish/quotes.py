"""Split an email's own words from the quoted history below them.

Works on fish's stored ``body_text``, which ``parse.mesg_to_text`` has already
flattened: newlines collapsed to single spaces and stand-alone symbol runs
(``>`` quote markers, ``----------`` rules) removed. Line structure is gone, so
the split is at the first reply or forward header ("On ... wrote:", Outlook's
"From: ... Sent:", "Original Message", "Forwarded message").

What this cannot see: replies written inline between quoted lines, and quotes
with no header. Those come back with ``marker=None`` and the whole text as
``own``; callers count them, they are not silently treated as clean.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Order does not matter: the earliest match in the text wins.
_MARKERS: dict[str, re.Pattern[str]] = {
    # Gmail / Apple Mail / most clients: "On Mon, Jan 2, 2023 at 9:00 AM Jo <jo@x.org> wrote:"
    "on_wrote": re.compile(r"\bOn\s(?:(?!\bOn\s).){4,240}?\swrote:", re.S),
    # Outlook: "From: Jo <jo@x.org> Sent: Monday, ... To: ..."
    "outlook_from_sent": re.compile(r"\bFrom:\s.{1,240}?\sSent:\s", re.S),
    "original_message": re.compile(r"-*\s*Original Message\s*-*", re.I),
    "forwarded": re.compile(r"(?:Begin forwarded message:|-*\s*Forwarded message\s*-*)", re.I),
}


@dataclass(frozen=True)
class ReplySplit:
    own: str
    quoted: str
    marker: str | None  # which header cut the text; None = no header found


def split_reply(body_text: str) -> ReplySplit:
    """Cut ``body_text`` at the earliest reply/forward header."""
    if body_text is None:
        raise ValueError("split_reply: body_text is None")
    best: tuple[int, str] | None = None
    for name, pattern in _MARKERS.items():
        m = pattern.search(body_text)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), name)
    if best is None:
        return ReplySplit(own=body_text.strip(), quoted="", marker=None)
    pos, name = best
    return ReplySplit(own=body_text[:pos].strip(), quoted=body_text[pos:].strip(), marker=name)
