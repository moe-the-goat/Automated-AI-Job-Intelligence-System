"""Scope cache and telemetry write policy to a single search."""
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
