import ipaddress


def valid_ip(match: str) -> bool:
    try:
        ipaddress.ip_address(match.strip())
    except ValueError:
        return False
    return True


def plausible_ip_end(text: str, start: int, end: int) -> int | None:
    return end if valid_ip(text[start:end]) else None


def plausible_email_end(text: str, start: int, end: int) -> int | None:
    return end
