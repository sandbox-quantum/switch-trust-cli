"""The label set and the validator contract every PII type implements."""

import enum
from typing import Protocol


class PiiLabel(enum.StrEnum):
    """datafog regex labels this package can validate; values are datafog's tags."""

    EMAIL = "EMAIL"
    PHONE = "PHONE"
    SSN = "SSN"
    CREDIT_CARD = "CREDIT_CARD"
    IP_ADDRESS = "IP_ADDRESS"


class Validator(Protocol):
    def __call__(self, text: str, start: int, end: int) -> int | None:
        """End offset of the PII matched at text[start:end], or None to drop it.

        May return an end past `end` when the regex stopped short of the value.
        """
        ...
