"""Attribution belongs to the successful response, never the attempted route."""
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from nacl.public import PrivateKey

import multi_user_runner as runner
from pipeline import core_llm as llm
from pipeline.preview_report import show_report, decode

ROW = dict(title="Engineer", company="Example", posting_key="1", location="Nablus",
           description_quality="source", job_url="https://example.org/jobs/1")
BODY = "Build Python services with PostgreSQL."
CV = "Built Python services with PostgreSQL."
JSON = '{"is_valid":true,"tech_fit":80,"experience_fit":80,"review_provider":"Spoof","review_model":"Spoof"}'


def test_fallback_reports_serving_provider_and_version_privately():
    reply = llm.VerdictText(JSON, "Groq", "requested-name", SimpleNamespace(model="actual-version"))
    with patch.object(llm, "_call_cerebras", side_effect=RuntimeError("429")), \
            patch.object(llm, "_call_groq", return_value=reply), patch.object(llm.time, "sleep"), \
            patch.object(runner, "quick_viability_check", return_value=(True, "")), \
            patch("pipeline.core_ai._prepare_posting", return_value=(ROW, BODY, None)), \
            patch("pipeline.core_ai._apply_india_scam_check", side_effect=lambda r, *_: r):
        frame = runner._run_ai_loop(pd.DataFrame([ROW]), CV, provider="cerebras_groq",
                                    groq_key="sample", cerebras_key="dummy")
    private = PrivateKey.generate()
    output = StringIO()
    with patch.dict("os.environ", GITHUB_ACTIONS="true", PREVIEW_PUBLIC_KEY=bytes(private.public_key).hex()):
        with redirect_stdout(output):
            show_report(frame, frame)
    assert "actual-version" not in output.getvalue()
    job = decode(output.getvalue().splitlines(), private)[0]
    assert job["review_route"] == "cerebras_groq"
    assert job["review_provider"] == "Groq"
    assert job["review_model"] == "actual-version" and job["review_model_source"] == "reported"


def test_retry_clears_old_attribution_for_skips_and_failures():
    reply = llm.VerdictText(JSON, "Gemini", "configured-model", SimpleNamespace())
    old = dict(ROW, review_provider="Old", review_model="Old", review_model_source="reported")
    with patch.object(llm, "_call_gemini", side_effect=[reply, "invalid"]), \
            patch.object(runner, "quick_viability_check", side_effect=[(True, ""), (False, "skip"), (True, "")]), \
            patch("pipeline.core_ai._prepare_posting", return_value=(ROW, BODY, None)):
        frame = runner._run_ai_loop(pd.DataFrame([old] * 3), CV, provider="gemini", gemini_key="sample")
    assert frame.review_provider.tolist() == ["Gemini", "", ""]
    assert frame.review_model.tolist() == ["configured-model", "", ""]
    assert frame.review_model_source.tolist() == ["requested", "", ""]
    assert frame.evaluation_failed.tolist() == [False, False, True]
