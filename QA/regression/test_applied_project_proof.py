"""Apply concrete project requirements without turning generic stack overlap into delivery."""

from QA.regression.test_verified_cross_cv import evaluate


API = "Python, TypeScript or both; some experience with APIs and language models."
AI = "You have built and shipped something with AI, whether in a project or on your own."
PRODUCT = "Ship end-to-end product features that directly impact users and revenue."


def test_language_alternative_needs_both_api_and_model_work():
    cv = "Built a Python agent using the Gemini API."
    result = evaluate(cv, API)
    assert result["is_valid"] and result["match_percentage"] == 83
    assert cv in result["match_note"] and API in result["match_note"]
    assert evaluate("Built a TypeScript agent using an LLM API.", API)["is_valid"]
    for bad in ("Built a Python REST API.", "Implemented a TypeScript chatbot.",
                "Built a Ruby tool using an LLM API.", "Built a Python tool.\nSkills: LLM APIs",
                "Our team " + cv, "Never " + cv, "=== PUBLIC GITHUB PROJECTS ===\n" + cv):
        assert not evaluate(bad, API)["is_valid"]
    for bad in ("Nice to have\n" + API, "Our customers use " + API,
                API.replace("and language models", "or language models"), API.replace(" or both", "")):
        assert not evaluate(cv, bad)["is_valid"]
    for changes in (dict(is_valid=False), dict(experience_fit=54), dict(tech_fit=54),
                    dict(gap_evidence="experience with APIs and language models")):
        assert not evaluate(cv, API, **changes)["is_valid"]


def test_shipping_requires_applied_delivery_in_the_same_project():
    delivered = "Built and launched a Python AI assistant for paying customers."
    assert evaluate(delivered, AI)["is_valid"]
    assert evaluate("Shipped end-to-end TypeScript features for 300 users.", PRODUCT)["is_valid"]
    for bad in ("Built a Python AI prototype.", "Built an AI tool. Shipped a Python portal.",
                "Shipped a Python app to staging.", "Never " + delivered,
                "Built a Python AI agent and shipped a separate app.",
                "Our team " + delivered, "Skills: Python and AI"):
        assert not evaluate(bad, AI)["is_valid"]
    for bad in ("Built a Python product for users.", "Shipped TypeScript features.",
                "Deployed a TypeScript feature for testing.", "Shipped packages to customers."):
        assert not evaluate(bad, PRODUCT)["is_valid"]
    assert not evaluate(delivered, "Preferred skills\n" + AI)["is_valid"]
