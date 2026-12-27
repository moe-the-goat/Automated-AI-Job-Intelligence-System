"""One access policy for scheduled searches, previews and discovery trials."""
from urllib.parse import urlsplit


def permitted(site):
    # No automated catalog or detail access under the current integration.
    return site.strip().casefold() not in {"linkedin", "linkedin_regional"}


def can_read(url):
    try:
        host = (urlsplit(url).hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    return bool(host) and (permitted("linkedin") or
                           (host != "linkedin.com" and not host.endswith(".linkedin.com")))
