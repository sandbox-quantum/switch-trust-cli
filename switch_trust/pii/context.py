"""Questions about the text around a match, shared by the per-type validators."""

import re

_DIGIT_BEFORE = re.compile(r"\d[.\-]?\Z")
_DIGIT_AFTER = re.compile(r"[.\-]?\d")
_GLUED_BEFORE = re.compile(r"[A-Za-z0-9]*\Z")
_GLUED_AFTER = re.compile(r"[A-Za-z0-9]*")
_HEX = re.compile(r"[0-9A-Fa-f]*")
_MIN_GLUED_BLOB = 8
_TOKEN_BREAK = re.compile(r"[\s\"'<>()\[\]{}`,;|]")
_URL = re.compile(
    r":\\?/\\?/|www\.|\w\.[A-Za-z]{2,}(?::\d+)?\\?/"
    r"|(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}[:/]|localhost[:/]"
)
_PATH_START = re.compile(r"(?:\.{1,2}|~)?/\w|\w+=/\w")
TOKEN_SCAN = 512


def embedded_in_longer_token(text: str, start: int, end: int) -> bool:
    """True when digits continue the match, or it sits inside a hash or encoded blob.

    Letters glued to the match are allowed when they read as a label (SSN123-45-6789).
    """
    if _DIGIT_BEFORE.search(text, max(0, start - 2), start) or _DIGIT_AFTER.match(
        text, end
    ):
        return True
    glued = (
        _GLUED_BEFORE.search(text, max(0, start - 64), start).group()
        + _GLUED_AFTER.match(text, end, end + 64).group()
    )
    return len(glued) >= _MIN_GLUED_BLOB and (
        _HEX.fullmatch(glued) is not None or any(c.isdigit() for c in glued)
    )


def token_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    """Bounds of the token holding text[start:end], split on spaces, quotes, brackets and ,;|.

    Clipped to TOKEN_SCAN chars each side, so a long unbroken run of matches
    (a CSV line, a minified path) stays linear in the text length.
    """
    lo = max(0, start - TOKEN_SCAN)
    before = _TOKEN_BREAK.search(text[lo:start][::-1])
    if before:
        lo = start - before.start()
    after = _TOKEN_BREAK.search(text, end, end + TOKEN_SCAN)
    return lo, after.start() if after else min(len(text), end + TOKEN_SCAN)


def in_url_or_path(text: str, lo: int = 0, hi: int | None = None) -> bool:
    """True when text[lo:hi] is a URL or starts like a path (`/`, `../`, `~/`, `href=/`).

    A bare `/` inside the token is not enough: dates and `SSN/DOB` records use it.
    """
    hi = len(text) if hi is None else hi
    return bool(_URL.search(text, lo, hi) or _PATH_START.match(text, lo, hi))


def label_keyword(*words: str) -> str:
    """Regex for `words` as a label: standalone in any case, or a camelCase part.

    Matches `ssn`, `SSN:`, `customerSsn`, `employeeSSN` and a JSON-escaped
    `\\nSSN`, but not the `ssn` inside `classname`.
    """
    camel = "|".join(f"[{w[0].upper()}](?i:{w[1:]})" for w in words)
    standalone = "|".join(words)
    return (
        rf"(?:(?:(?<![A-Za-z])|(?<=\\[ntr]))(?i:{standalone})"
        rf"|(?<=[a-z0-9])(?:{camel}))"
    )


def keyword_near(
    keyword: re.Pattern[str],
    text: str,
    start: int,
    end: int,
    before: int,
    after: int,
    bounds: tuple[int, int] | None = None,
) -> bool:
    """True when `keyword` occurs within `before`/`after` chars of the match.

    With `bounds`, the search windows are clipped to text[bounds[0]:bounds[1]].
    """
    lo, hi = bounds if bounds else (0, len(text))
    return bool(
        keyword.search(text, max(lo, start - before), start)
        or keyword.search(text, end, min(hi, end + after))
    )
