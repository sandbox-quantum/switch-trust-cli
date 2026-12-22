import bisect
import itertools
from collections.abc import Iterable, Mapping
from types import MappingProxyType

from switch_trust.pii.contract import PiiLabel, Validator
from switch_trust.pii.credit_card import plausible_credit_card_end
from switch_trust.pii.ip_notation import ip_address_spans
from switch_trust.pii.network import plausible_email_end, plausible_ip_end
from switch_trust.pii.phone import plausible_phone_end
from switch_trust.pii.ssn import plausible_ssn_end

VALIDATORS: Mapping[PiiLabel, Validator] = MappingProxyType(
    {
        PiiLabel.EMAIL: plausible_email_end,
        PiiLabel.PHONE: plausible_phone_end,
        PiiLabel.SSN: plausible_ssn_end,
        PiiLabel.CREDIT_CARD: plausible_credit_card_end,
        PiiLabel.IP_ADDRESS: plausible_ip_end,
    }
)
if VALIDATORS.keys() != set(PiiLabel):
    raise ImportError(
        f"PiiLabel without a validator: {set(PiiLabel) - VALIDATORS.keys()}"
    )


def plausible_end(label: str, text: str, start: int, end: int) -> int | None:
    """End offset of the PII at text[start:end] tagged `label`, or None to drop it.

    Labels outside PiiLabel (datafog's DOB, ZIP, ...) are always dropped.
    """
    validator = VALIDATORS.get(label)
    return validator(text, start, end) if validator else None


def findings(
    text: str, candidates: Iterable[tuple[str, int, int]]
) -> list[tuple[PiiLabel, int, int]]:
    """(label, start, end) of the regex `candidates` that validate, plus IPs in
    notations the regexes miss (`ip_address_spans`).

    A candidate IP inside one of those spans is dropped, so each address is
    reported once.
    """
    ip_spans = sorted(ip_address_spans(text))
    ip_starts = [s for s, _ in ip_spans]
    ip_max_ends = list(itertools.accumulate((e for _, e in ip_spans), max))
    found = []
    for label, start, end in candidates:
        if label == PiiLabel.IP_ADDRESS:
            i = bisect.bisect_right(ip_starts, start) - 1
            if i >= 0 and ip_max_ends[i] >= end:
                continue
        end = plausible_end(label, text, start, end)
        if end is not None:
            found.append((PiiLabel(label), start, end))
    found.extend((PiiLabel.IP_ADDRESS, start, end) for start, end in ip_spans)
    return found
