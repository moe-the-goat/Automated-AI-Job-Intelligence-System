"""Aggregate public board diagnostics. Never log job text, URLs or user data."""
from collections import Counter

from pipeline.core_posting import source_description
from pipeline.logging_setup import get_logger

logger = get_logger(__name__)


class BoardHealth:
    """Keep collection results separate from failures, including partial sweeps."""

    def __init__(self, name, output=None):
        self.name = name
        self.output = output
        self.counts = Counter()

    def accepted(self, response):
        code = response.status_code
        if code == 200:
            return True
        state = {401: "blocked", 403: "blocked", 429: "rate_limited"}.get(code, "failed")
        self.counts[state] += 1
        return False

    @property
    def stop(self):
        return bool(self.counts["blocked"] or self.counts["rate_limited"])

    def finish(self, jobs):
        state = "ok" if jobs else "empty"
        for reason in ("rate_limited", "blocked", "failed", "unsupported", "limited", "discovery_only"):
            if self.counts[reason]:
                state = reason
                break
        result = dict(self.counts, status=state, jobs=len(jobs),
                      full=sum(source_description(job).quality == "source" for job in jobs))
        if self.output is not None:
            self.output.update(result)
        logger.info("Board health %s: %s", self.name, result)
        return jobs
