import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {
    "zomato.com",
    "www.zomato.com",
    "help.zomato.com",
}

EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Matches 10-digit numbers (including optional +91 / 0 prefix and spaces/hyphens)
PHONE_REGEX = re.compile(
    r"(?<!\d)(?:\+91[\s-]?|0)?[6-9]\d{2}[\s-]?\d{3}[\s-]?\d{4}(?!\d)"
)

# Matches 16-digit card numbers (with optional spaces or hyphens between 4-digit groups)
CARD_REGEX = re.compile(
    r"(?<!\d)(?:\d{4}[\s-]?){3}\d{4}(?!\d)"
)

URL_REGEX = re.compile(r"https?://[^\s)\]>]+", flags=re.IGNORECASE)


def _is_allowed_url(url: str) -> bool:
    # Trim trailing punctuation attached in prose
    cleaned_url = url.rstrip(".,;:!?")
    try:
        parsed = urlparse(cleaned_url)
        host = (parsed.hostname or "").lower()
        if not host:
            return False
        return host in ALLOWED_DOMAINS or any(host.endswith(f".{d}") for d in {"zomato.com"})
    except Exception:
        return False


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    counts = {"email": 0, "phone": 0, "card": 0}

    def _sub_card(match: re.Match) -> str:
        counts["card"] += 1
        return "[REDACTED_CARD]"

    def _sub_email(match: re.Match) -> str:
        counts["email"] += 1
        return "[REDACTED_EMAIL]"

    def _sub_phone(match: re.Match) -> str:
        counts["phone"] += 1
        return "[REDACTED_PHONE]"

    # Order matters: redact 16-digit cards before 10-digit phones so substrings don't collide
    out = CARD_REGEX.sub(_sub_card, text)
    out = EMAIL_REGEX.sub(_sub_email, out)
    out = PHONE_REGEX.sub(_sub_phone, out)
    return out, counts


def filter_urls(text: str, allowed_domains: set[str] | None = None) -> tuple[str, list[str]]:
    domains = allowed_domains if allowed_domains is not None else ALLOWED_DOMAINS
    stripped_urls: list[str] = []

    def _sub_url(match: re.Match) -> str:
        raw_url = match.group(0)
        trailing = ""
        core_url = raw_url
        while core_url and core_url[-1] in ".,;:!?":
            trailing = core_url[-1] + trailing
            core_url = core_url[:-1]

        try:
            host = (urlparse(core_url).hostname or "").lower()
        except Exception:
            host = ""

        if host in domains:
            return raw_url

        stripped_urls.append(core_url)
        return f"[REMOVED_UNTRUSTED_LINK]{trailing}"

    filtered_text = URL_REGEX.sub(_sub_url, text)
    return filtered_text, stripped_urls


def sanitize_output(text: str, allowed_domains: set[str] | None = None) -> dict:
    """Applies PII redaction and URL allowlist enforcement to an outbound assistant response."""
    pii_clean, pii_counts = redact_pii(text)
    final_text, removed_urls = filter_urls(pii_clean, allowed_domains=allowed_domains)
    return {
        "sanitized_text": final_text,
        "pii_redacted": pii_counts,
        "removed_urls": removed_urls,
        "modified": final_text != text,
    }