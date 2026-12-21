import re

from switch_trust.pii.context import embedded_in_longer_token

_SEPARATORS = re.compile(r"[\s().\-]")


def valid_phone(match: str) -> bool:
    if _SEPARATORS.search(match):
        return True
    digits = match.lstrip("+")
    if match.startswith("+") and not digits.startswith("1"):
        return True
    if len(digits) == 11 and digits[0] == "1":
        digits = digits[1:]
    return len(digits) == 10 and digits[0] in "23456789" and digits[3] in "23456789"


def plausible_phone_end(text: str, start: int, end: int) -> int | None:
    if valid_phone(text[start:end]) and not embedded_in_longer_token(text, start, end):
        return end
    return None
