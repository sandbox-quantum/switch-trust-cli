import re

from switch_trust.pii.context import embedded_in_longer_token

_CARD_TAIL = re.compile(r"[ \-]\d{3}")


def luhn_valid(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def _known_issuer(digits: str) -> bool:
    n = len(digits)
    if digits[0] == "4":
        return n in (13, 16, 19)
    if 51 <= int(digits[:2]) <= 55 or 2221 <= int(digits[:4]) <= 2720:
        return n == 16
    if digits[:2] in ("34", "37"):
        return n == 15
    if digits[:4] == "6011" or digits[:2] == "65" or 644 <= int(digits[:3]) <= 649:
        return n in (16, 19)
    return False


def valid_credit_card(match: str) -> bool:
    digits = re.sub(r"\D", "", match)
    return 13 <= len(digits) <= 19 and _known_issuer(digits) and luhn_valid(digits)


def plausible_credit_card_end(text: str, start: int, end: int) -> int | None:
    """datafog stops a grouped 19-digit card at its 16th digit; extend to the tail."""
    tail = _CARD_TAIL.match(text, end)
    if (
        tail
        and text[start + 4 : start + 5] == tail.group()[:1]
        and valid_credit_card(text[start : tail.end()])
    ):
        end = tail.end()
    if valid_credit_card(text[start:end]) and not embedded_in_longer_token(
        text, start, end
    ):
        return end
    return None
