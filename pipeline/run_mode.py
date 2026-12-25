"""Scope cache and telemetry write policy to a single search."""
import os
from contextvars import ContextVar
from functools import wraps

preview = ContextVar("job_search_preview", default=False)


def search_mode(run):
    @wraps(run)
    def scoped(*args, dry_run, **kwargs):
        token = preview.set(dry_run)
        try:
            return run(*args, dry_run=dry_run, **kwargs)
        finally:
            preview.reset(token)
    return scoped


def sample_preview():
    """Opt-in small diagnostic. Never affect scheduled runs or live dispatches."""
    return preview.get() and os.getenv("JOB_PREVIEW_SAMPLE", "").lower() == "true"
