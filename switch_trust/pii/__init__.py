"""Finds regex PII matches that really are the PII their label claims, plus IP
addresses in notations the regexes miss.

Stdlib-only, so depending on it adds no third-party packages.
"""

from switch_trust.pii.contract import PiiLabel, Validator
from switch_trust.pii.ip_notation import ip_address_spans
from switch_trust.pii.registry import findings, plausible_end

__all__ = ["PiiLabel", "Validator", "findings", "ip_address_spans", "plausible_end"]
