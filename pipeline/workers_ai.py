"""Small, explicitly enabled Workers AI verdict client.

The account must be Workers Free. This local request limit is a second
guard, not a substitute for an account-wide billing limit.
"""
import json
import re
from types import SimpleNamespace

import requests

from pipeline.core_llm import VerdictText

MODEL = "@cf/openai/gpt-oss-120b"


class Unavailable(RuntimeError):
    """Only a safe category may reach workflow output."""


class WorkersAI:
    def __init__(self, account, token, *, free_account=False, limit=6):
        if (free_account is not True or not re.fullmatch("[a-fA-F0-9]{32}", account or "")
                or not token or not token.strip() or not 1 <= limit <= 12):
            raise Unavailable("configuration")
        self.endpoint = f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1/chat/completions"
        self._token = token
        self.remaining = limit
        self.attempts = self.prompt_tokens = self.completion_tokens = 0

    @property
    def estimated_neurons(self):
        # https://developers.cloudflare.com/workers-ai/platform/pricing/
        return (31818 * self.prompt_tokens + 68182 * self.completion_tokens) / 1_000_000

    def request(self, prompt):
        if self.remaining <= 0 or self.estimated_neurons >= 1500:
            raise Unavailable("budget")
        if not isinstance(prompt, str) or not 0 < len(prompt) <= 16000:
            raise Unavailable("prompt_size")
        self.remaining -= 1
        self.attempts += 1
        try:
            response = requests.post(
                self.endpoint, headers={"Authorization": f"Bearer {self._token}"},
                json={"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                      "max_tokens": 1600, "temperature": 0, "stream": False},
                timeout=(5, 55), allow_redirects=False,
            )
            if response.status_code != 200:
                raise Unavailable(f"http_{int(response.status_code)}")
            result = response.json()
            usage = result["usage"]
            sent, received = usage["prompt_tokens"], usage["completion_tokens"]
            if type(sent) is not int or type(received) is not int or min(sent, received) <= 0:
                raise Unavailable("usage")
            self.prompt_tokens += sent
            self.completion_tokens += received
            reported = result.get("model")
            if reported and reported not in (MODEL, "openai/gpt-oss-120b", "gpt-oss-120b"):
                raise Unavailable("unexpected_model")
            choice = result["choices"][0]
            if choice.get("finish_reason") != "stop":
                raise Unavailable("incomplete")
            content = choice["message"]["content"]
            data = json.loads(content)
            if (not isinstance(data, dict)
                    or not all(type(data.get(k)) is bool for k in ("is_valid", "suspicious"))
                    or not all(type(data.get(k)) is int and 0 <= data[k] <= 100
                               for k in ("tech_fit", "experience_fit"))
                    or not all(isinstance(data.get(k), str) for k in
                               ("role_evidence", "cv_evidence", "gap_evidence", "verdict"))):
                raise Unavailable("schema")
            return VerdictText(content, "Cloudflare", MODEL, SimpleNamespace(model=reported))
        except Unavailable:
            self.remaining = 0
            raise
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, requests.RequestException):
            self.remaining = 0
            raise Unavailable("response_or_network") from None


def for_approved_user(user_id):
    """A single approved profile, disabled unless both controls are explicit."""
    import os
    approved = os.getenv("WORKERS_AI_APPROVED_USER_ID", "")
    if (os.getenv("WORKERS_AI_FREE_BACKUP") != "true" or not approved
            or approved != str(user_id) or not re.fullmatch(r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}", approved)):
        return None
    try:
        return WorkersAI(os.getenv("CLOUDFLARE_ACCOUNT_ID"), os.getenv("CLOUDFLARE_API_TOKEN"),
                         free_account=True, limit=6)
    except Unavailable:
        return None


def recover_verdict(client, error, prompt_for_backup):
    """Only recover capacity errors, never overturn a decision or a safety refusal."""
    from pipeline.core_llm import _is_hard_quota_error
    from pipeline.core_llm_usage import get_tracker
    status = getattr(error, "status_code", None) or getattr(getattr(error, "response", None), "status_code", None)
    if not client or not client.remaining:
        raise error
    if status is not None:
        recoverable = str(status) in {"402", "429", "500", "502", "503", "504"}
    else:
        recoverable = (
            _is_hard_quota_error(error)
            or isinstance(error, (TimeoutError, ConnectionError))
            or str(error).endswith("verdict accounts are unavailable for this run")
            or re.search(r"^(?:http |error code: )?(?:429|50[0234])\b|\brate limit reached\b|"
                         r"\bservice unavailable\b|\btimed out\b", str(error), re.I)
        )
    if not recoverable:
        raise error
    before = client.prompt_tokens + client.completion_tokens
    attempts = client.attempts
    success = False
    try:
        result = client.request(prompt_for_backup())
        success = True
        return result
    except Unavailable:
        raise error from None
    finally:
        if client.attempts > attempts:
            get_tracker().record("Cloudflare", MODEL, ok=success,
                                 tokens=client.prompt_tokens + client.completion_tokens - before)
