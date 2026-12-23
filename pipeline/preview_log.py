"""Filter both output streams at the hosted dry-run boundary."""
import re
import sys


_ENCRYPTED = re.compile(r"JOB_PREVIEW_V1 \d+/\d+ [A-Za-z0-9+/=]{1,2000}")
_PREFIX = re.compile(r"^\d\d:\d\d:\d\d (?:INFO|WARNING)\s+(?:__main__|pipeline\.provider_health|pipeline\.core_local_sources): ")
_SUMMARY = re.compile(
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
    r"Preview usage (?:(?:Groq|Cerebras|Gemini)/[a-zA-Z0-9./_-]{1,60}|Cloudflare/@cf/openai/gpt-oss-120b): "
    r"\d+ attempts, \d+ failed, \d+ reported tokens \(\d+ reports\)"
)
_FAILURE = re.compile(r"'((?:Groq|Cerebras|Gemini)\.(?:rate_limit|billing_or_quota|other))': (\d+)")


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
