import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com", "help.zomato.com"}

CARD = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")
PHONE = re.compile(r"(?<!\d)(?:\+91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\d)")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
LINK = re.compile(r"(?:https?://|www\.)[^\s<>()\[\]]+")


def _domain_allowed(url):
    host = urlparse(url if "://" in url else "http://" + url).netloc.lower().split(":")[0]
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def _fix_link(match):
    raw = match.group(0)
    core = raw.rstrip(".,;:!?")
    tail = raw[len(core):]
    return (core if _domain_allowed(core) else "[link removed]") + tail


def sanitize_output(text):
    text = CARD.sub("[card number removed]", text)
    text = PHONE.sub("[phone number removed]", text)
    text = EMAIL.sub("[email removed]", text)
    return LINK.sub(_fix_link, text)