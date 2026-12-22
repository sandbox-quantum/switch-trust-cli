import re

from switch_trust.pii.context import (
    embedded_in_longer_token,
    in_url_or_path,
    keyword_near,
    label_keyword,
    token_bounds,
)

_FORMATTED = re.compile(r"\d{3}-\d{2}-\d{4}")
_KEYWORD = re.compile(
    label_keyword(
        "ssn",
        r"ss\#",
        r"s\.s\.n\.?",
        r"social[ _-]?security",
        r"seguro[ _-]?social",
        r"s[ée]curit[ée][ _-]?sociale",
        r"ss[ _-]?(?:no\.?|num|number|nbr)",
        r"social(?=\s*[\"']?\s*[:=#]|\s+(?:is|was|number|num|no)\b)",
        r"soc\.?[ _-]?sec",
        r"taxpayer[ _-]?id",
        r"tax[ _-]?id",
    )
    + r"|(?<![A-Za-z])I?TINs?(?![A-Za-z])"
)
_ID_WORDS = (
    "order",
    "invoice",
    "tracking",
    "shipment",
    "sku",
    "part",
    "p/n",
    "pn",
    "serial",
    "item",
    "model",
    "catalog",
    "ticket",
    "case",
    "ref",
    "reference",
    "request",
    "trace",
    "span",
    "event",
    "build",
    "job",
    "batch",
    "lot",
    "product",
    "transaction",
    "txn",
    "campaign",
    "membership",
    "account",
    "acct",
    "confirmation",
    "receipt",
    "project",
)
_ID_WORD_LABEL = (
    label_keyword(*_ID_WORDS) + r"s?(?:[ _-]?(?i:id|no\.?|num|number|nbr|\#|code))?"
)
_ID_LABEL = re.compile(
    "(?:"
    + _ID_WORD_LABEL
    + r"""[ :=#*_"'`(\[-]{0,8}(?:(?i:is|was)[ :=#*-]{1,4})?"""
    + r"|(?:^|(?<=\n))[ \t]*\|?[ *`]*"
    + _ID_WORD_LABEL
    + r"[ :=#*_`-]{0,8}\|[ *`]{0,4}"
    + r")\Z"
)
_KEYWORD_BEFORE = 48
_KEYWORD_AFTER = 24


def valid_ssn(match: str) -> bool:
    digits = re.sub(r"\D", "", match)
    if len(digits) != 9:
        return False
    area, group, serial = digits[:3], digits[3:5], digits[5:]
    return (
        area not in ("000", "666")
        and area[0] != "9"
        and group != "00"
        and serial != "0000"
    )


def plausible_ssn_end(text: str, start: int, end: int) -> int | None:
    """Accept a valid SSN unless the text around it says it is something else.

    Product ids and SKUs are routinely 9 digits, so a bare run is dropped when it
    sits in a URL or path token without an SSN keyword in that token, or right
    after an id label (`order #`, `SKU`, `ref`) with no SSN keyword nearby.
    Anything else is kept: a DLP check fails closed.
    """
    if not valid_ssn(text[start:end]) or embedded_in_longer_token(text, start, end):
        return None
    if _FORMATTED.fullmatch(text, start, end):
        return end
    lo, hi = token_bounds(text, start, end)
    in_url = in_url_or_path(text, lo, hi)
    bounds = (lo, hi) if in_url else None
    if keyword_near(
        _KEYWORD, text, start, end, _KEYWORD_BEFORE, _KEYWORD_AFTER, bounds
    ):
        return end
    if in_url:
        return None
    window = max(0, start - _KEYWORD_BEFORE)
    before = text[window:start].lower()
    if any(w in before for w in _ID_WORDS) and _ID_LABEL.search(text, window, start):
        return None
    return end
