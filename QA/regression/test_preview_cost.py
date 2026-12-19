"""Exercise diagnostic cost controls without provider calls."""
from unittest.mock import patch
from pipeline.core_llm import _VerdictRun
from pipeline.run_mode import sample_preview, search_mode


def test_sample_preview_is_opt_in_and_never_applies_to_live_searches():
    @search_mode
    def check(*, dry_run):
        return sample_preview()
    with patch.dict("os.environ", JOB_PREVIEW_SAMPLE="true"):
        assert check(dry_run=True)
        assert not check(dry_run=False)
        assert not sample_preview()
    with patch.dict("os.environ", JOB_PREVIEW_SAMPLE="false"):
        assert not check(dry_run=True)


def test_provider_failure_summary_reports_recovered_attempts_without_keys():
    run = _VerdictRun()
    run.failure("Cerebras", RuntimeError("402 Payment Required"))
    run.failure("Groq", RuntimeError("429 Too many requests"))
    run.failure("Gemini", RuntimeError("429 Daily quota exhausted"))
    run.failure("Groq", RuntimeError("timeout secret"))
    assert run.errors == {"Cerebras.billing_or_quota": 1, "Groq.rate_limit": 1,
                          "Gemini.billing_or_quota": 1, "Groq.other": 1}
