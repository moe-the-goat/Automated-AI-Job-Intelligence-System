"""Filter both output streams at the hosted dry-run boundary."""
import re
import sys


_ENCRYPTED = re.compile(r"JOB_PREVIEW_V1 \d+/\d+ [A-Za-z0-9+/=]{1,2000}")
_PREFIX = re.compile(r"^\d\d:\d\d:\d\d (?:INFO|WARNING)\s+(?:__main__|pipeline\.provider_health|pipeline\.core_local_sources): ")
_SUMMARY = re.compile(
    r"Multi-user runner: \d+ user\(s\) to process\."
    r"|Preview failure: (?:startup|profiles|search) at line \d{1,6} \((?:configuration|schema|timeout|connection|database|code|other)\)"
    r"|"
    r"Shortlist: \d+ candidates, \d+ verdicts, \d+ provider failures, \d+ skipped, "
    r"\d+ matches, \d+ review leads before deduplication\."
    r"|Preview only: \d+ confirmed, \d+ review leads\. No results saved or emails sent\."
    r"|Unusable postings removed before selection: \d+"
    r"|Local coverage: \d+/\d+ employer sites, \d+ company searches, \d+ web searches, \d+ verified links, \d+ budget stops\."
    r"|Reserve before evaluation: \d+ candidates, \d+ complete"
    r"|(?:Primary|Secondary) (?:missing descriptions|unusable selections) replaced: \d+"
    r"|Multi-user runner: \d+ user\(s\), \d+ failed, [\d.]+s elapsed\."
)
_USAGE = re.compile(
    r"Preview usage (?:Groq|Cerebras|Gemini)/[a-zA-Z0-9./_-]{1,60}: "
    r"\d+ attempts, \d+ failed, \d+ reported tokens \(\d+ reports\)"
)
_FAILURE = re.compile(r"'((?:Groq|Cerebras|Gemini)\.(?:rate_limit|billing_or_quota|other))': (\d+)")


def failure(stage, exc):
    """Report only a worker line and fixed category. Provider errors may contain user data."""
    line = 0
    frame = exc.__traceback__
    while frame:
        if frame.tb_frame.f_code.co_filename.endswith("multi_user_runner.py"):
            line = frame.tb_lineno
        frame = frame.tb_next
    cause = exc.__cause__ or exc
    name = type(cause).__name__
    if "Timeout" in name:
        category = "timeout"
    elif "Connect" in name or isinstance(cause, ConnectionError):
        category = "connection"
    elif name == "SupabaseConfigError":
        category = "configuration"
    elif name == "APIError":
        category = "schema" if getattr(cause, "code", None) in {"42703", "PGRST204", "PGRST205"} else "database"
    elif isinstance(cause, (TypeError, ValueError, LookupError, AttributeError, ImportError, NameError)):
        category = "code"
    else:
        category = "other"
    return f"Preview failure: {stage} at line {line} ({category})"


def public_lines(lines):
    for raw in lines:
        line = raw.rstrip("\r\n")
        if _ENCRYPTED.fullmatch(line):
            yield line
            continue
        message = _PREFIX.sub("", line)
        if _SUMMARY.fullmatch(message):
            yield message
        elif usage := _USAGE.match(message):
            yield usage[0]
        elif message.startswith("Verdict attempt failures "):
            for label, count in _FAILURE.findall(message):
                yield f"Verdict attempt failures {label} {count}"


if __name__ == "__main__":
    for message in public_lines(sys.stdin):
        print(message, flush=True)
