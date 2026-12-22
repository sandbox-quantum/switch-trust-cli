"""IP addresses in notations dotted-decimal matching misses: hex, octal, zero-padded, IPv6."""

import ipaddress
import re

_IPV4_HEX_PART = r"0[xX](?:0*[1-9A-Fa-f][0-9A-Fa-f]{0,7}|0+)"
_IPV4_ALT = re.compile(
    rf"(?=[0-9])(?<![\w.])(?:(?:{_IPV4_HEX_PART}|[0-9]{{1,12}})\.){{0,3}}"
    rf"(?:{_IPV4_HEX_PART}|0[0-9]{{1,11}})"
    rf"(?:\.(?:{_IPV4_HEX_PART}|[0-9]{{1,12}})){{0,3}}(?![\w]|\.\w)"
)
_IPV6_RUN = re.compile(r"(?=[0-9A-Fa-f]{0,4}:)(?<![0-9A-Fa-f:.])[0-9A-Fa-f:.]+")
_MAX_IPV6_TEXT = len("ffff:ffff:ffff:ffff:ffff:ffff:255.255.255.255")
_OCTAL_DIGITS = frozenset("01234567")
_MAX_IPV4_PARTS = 4
_MIN_IPV6_GROUPS = 2
_MIN_IPV6_HEX_DIGITS = 4
_MIN_UNMIXED_IPV6_GROUPS = 3
_MIN_PADDED_PART_DIGITS = 3


def _is_hex(part: str) -> bool:
    return part[:2] in ("0x", "0X")


def _is_octal(part: str) -> bool:
    return len(part) > 1 and part[0] == "0"


def _octal_reading(parts: list[str]) -> list[int] | None:
    values = []
    for part in parts:
        if _is_hex(part):
            values.append(int(part, 16))
        elif _is_octal(part):
            if not _OCTAL_DIGITS.issuperset(part):
                return None
            values.append(int(part, 8))
        else:
            values.append(int(part))
    return values


def _ipv4_from_parts(values: list[int]) -> ipaddress.IPv4Address | None:
    n = len(values)
    if any(v > 0xFF for v in values[:-1]) or values[-1] >= 1 << (8 * (5 - n)):
        return None
    address = 0
    for v in values[:-1]:
        address = address << 8 | v
    ip = ipaddress.IPv4Address(address << (8 * (5 - n)) | values[-1])
    return None if ip.packed[0] == 0 or ip.is_reserved else ip


def _alternate_ipv4(text: str) -> ipaddress.IPv4Address | None:
    """IPv4 written with hex or zero-padded parts, which dotted-decimal matching misses.

    Hex forms follow inet_aton (1-4 parts, the last filling the remaining bytes).
    Without hex, only four parts with a part zero-padded to 3+ digits count, read
    as octal where valid and as decimal otherwise: versions pad to two digits.
    """
    parts = text.split(".")
    # A 5+ part run is rejected whole, so 0x4.5.6.7 in 1.2.3.0x4.5.6.7 is missed.
    if len(parts) > _MAX_IPV4_PARTS:
        return None
    if any(_is_hex(p) for p in parts):
        values = _octal_reading(parts)
        return None if values is None else _ipv4_from_parts(values)
    if len(parts) != 4 or not any(
        _is_octal(p) and len(p) >= _MIN_PADDED_PART_DIGITS for p in parts
    ):
        return None
    octal = _octal_reading(parts)
    ip = None if octal is None else _ipv4_from_parts(octal)
    return ip if ip is not None else _ipv4_from_parts([int(p) for p in parts])


def _plausible_ipv6(text: str) -> bool:
    """Valid IPv6 that is unlikely to be a slice, path, MAC-style id or hex word.

    Under three groups the address must mix digits and letters, which keeps
    fe80::1 and drops x[1024::2] and dead::beef. Eight uncompressed groups of at
    most two digits read as an EUI-64 or WWN, not an address.
    """
    try:
        ipaddress.IPv6Address(text)
    except ValueError:
        return False
    groups = [g for g in text.split(":") if g]
    count = sum(2 if "." in g else 1 for g in groups)
    digits = sum(8 if "." in g else len(g) for g in groups)
    if count < _MIN_IPV6_GROUPS or digits < _MIN_IPV6_HEX_DIGITS:
        return False
    if count < _MIN_UNMIXED_IPV6_GROUPS:
        joined = "".join(groups)
        if joined.isdigit() or not any(c.isdigit() for c in joined):
            return False
    return "::" in text or count < 8 or any(len(g) > 2 for g in groups)


def _ipv6_in_run(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Plausible IPv6 in text[start:end], or in it minus one leading label group.

    A run glued to a word (IPv6:2001:db8::1) never starts at its first group.
    """
    if end < len(text) and (text[end].isalnum() or text[end] == "_"):
        return None
    while end > start and text[end - 1] == ".":
        end -= 1
    if end - start >= 2 and text[end - 1] == ":" and text[end - 2] != ":":
        end -= 1
    glued = start > 0 and (text[start - 1].isalnum() or text[start - 1] == "_")
    candidates = [] if glued else [start]
    label_end = text.find(":", start, end)
    if label_end >= 0 and text[label_end + 1 : label_end + 2] != ":":
        candidates.append(label_end + 1)
    for i in candidates:
        if end - i <= _MAX_IPV6_TEXT and _plausible_ipv6(text[i:end]):
            return i, end
    return None


def ip_address_spans(text: str):
    """(start, end) of IPv4 in hex/octal/zero-padded notation and of IPv6.

    Dotted-decimal IPv4 is left to datafog; bare decimal integers are never reported.
    """
    for m in _IPV4_ALT.finditer(text):
        if _alternate_ipv4(m.group()) is not None:
            yield m.span()
    for m in _IPV6_RUN.finditer(text):
        span = _ipv6_in_run(text, *m.span())
        if span is not None:
            yield span
