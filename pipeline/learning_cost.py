"""Keep optional learning out of model adapters and report aggregate resource use."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import json
import logging
from time import perf_counter

_usage = ContextVar("learning_usage", default=None)
logger = logging.getLogger(__name__)


def require_model_access():
    meter = _usage.get()
    if meter is not None:
        meter["blocked"] += 1
        raise PermissionError("Model access is disabled during search learning")


def record_model_usage(tokens):
    """Flag any future adapter that reports usage without passing the guard."""
    meter = _usage.get()
    if meter is not None:
        meter["model_calls"] += 1
        meter["reported_tokens"] += int(tokens or 0)


@contextmanager
def measure(stage):
    meter = dict(reads=0, writes=0, response_bytes=0, payload_bytes=0,
                 blocked=0, model_calls=0, reported_tokens=0)
    token = _usage.set(meter)
    started = perf_counter()
    try:
        yield meter
    finally:
        _usage.reset(token)
        meter["ms"] = round((perf_counter() - started) * 1000, 3)
        if meter["model_calls"] or meter["blocked"]:
            logger.error("Unexpected model access during search learning %s %s", stage, meter)
        else:
            logger.info("Search learning %s %s", stage, meter)


def measured(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        with measure(fn.__name__):
            return fn(*args, **kwargs)
    return wrapper


def execute(query, payload=None):
    """Count attempted requests and compact JSON bodies, excluding transport overhead."""
    meter = _usage.get()
    meter["reads" if payload is None else "writes"] += 1
    if payload is not None:
        meter["payload_bytes"] += len(json.dumps(payload, separators=(",", ":")).encode())
    result = query.execute().data
    if isinstance(result, list):
        meter["response_bytes"] += len(json.dumps(result, separators=(",", ":")).encode())
    return result
