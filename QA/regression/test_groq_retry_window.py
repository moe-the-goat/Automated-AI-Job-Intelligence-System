"""Replay the observed Groq minute throttles without network calls or real waits."""
from types import SimpleNamespace
from unittest.mock import patch

from pipeline import core_llm as llm


def _limit(seconds):
    return Exception(f"Error code: 429 - Rate limit reached on tokens per minute (TPM): "
                     f"Limit 8000, Used 6922, Requested 3227. Please try again in {seconds}s.")


def test_groq_retry_after_parses_provider_delays_and_ignores_unrelated_numbers():
    error = _limit(16.1175)
    assert llm._groq_retry_delay(error) == 16.1175
    error.response = SimpleNamespace(status_code=429, headers={"retry-after": "17"})
    assert llm._groq_retry_delay(error) == 17
    error.response.status_code = 413
    assert llm._groq_retry_delay(error) == 0
    assert llm._groq_retry_delay(Exception("429 try again in 700ms.")) == 700 * .001
    assert llm._groq_retry_delay(Exception("429 try again in 1m5.2s.")) == 65.2
    assert llm._groq_retry_delay(Exception("429 Used 10413, Requested 2000")) == 0


def test_groq_waits_for_reset_when_cerebras_cannot_take_the_retry():
    with patch.object(llm, "_call_cerebras", side_effect=Exception("402 Payment Required")) as cerebras, \
            patch.object(llm, "_call_groq", side_effect=[_limit(16.1175), "ok"]) as groq, \
            patch.object(llm.time, "monotonic", return_value=0), patch.object(llm.time, "sleep") as sleep, \
            llm.verdict_provider_run():
        assert llm.call_llm_with_fallback("p", "c", "g") == "ok"
        sleep.assert_called_once_with(16.1175)
        assert cerebras.call_count == 1 and groq.call_count == 2


def test_groq_uses_ready_account_without_sleep_and_shares_deadline_across_jobs():
    with patch.dict(llm._KEY_CURSOR, Groq=0), patch.object(llm.time, "monotonic", return_value=0), \
            patch.object(llm, "_call_groq", side_effect=[_limit(17), "ok", "ok", "ok"]) as groq, \
            patch.object(llm.time, "sleep") as sleep, llm.verdict_provider_run():
        for _ in range(3):
            assert llm.call_llm_with_fallback("p", "", "a,b") == "ok"
        assert [entry.args[1] for entry in groq.call_args_list] == ["a", "b", "b", "b"]
        sleep.assert_not_called()


def test_groq_long_or_over_budget_cooldown_defers_without_hammering():
    for delay, remaining in [(45, 60), (12, 5)]:
        with patch.object(llm, "_call_groq", side_effect=_limit(delay)) as groq, \
                patch.object(llm.time, "monotonic", return_value=0), patch.object(llm.time, "sleep") as sleep, \
                llm.verdict_provider_run() as run:
            run.groq_waited = llm._GROQ_WAIT_BUDGET_SECONDS - remaining
            try:
                llm.call_llm_with_fallback("p", "", "g")
            except Exception as error:
                assert "429" in str(error)
            else:
                raise AssertionError("Should report the rate limit for the existing fallback pass")
            assert groq.call_count == 1 and run.groq_deferred == 3
            sleep.assert_not_called()
