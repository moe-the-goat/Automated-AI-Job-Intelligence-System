"""Geographic eligibility is established by a posting, never a search result alone."""
from unittest.mock import patch

from pipeline import core_ats, core_search
from pipeline.core_match import classify_posting_location


def test_feed_countries_override_generic_anywhere_banner():
    ad = {
        "region": "Anywhere in the World",
        "country": "🇦🇺 Australia, 🇨🇦 Canada, 🇬🇧 United Kingdom of Great Britain and Northern Ireland, and 🇺🇸 United States of America",
    }
    row = core_search.parse_wwr_feed({"entries": [ad]}).iloc[0]
    assert row["hiring_scope"] == "Australia, Canada, United Kingdom, United States"
    assert classify_posting_location(row)[0] == "excluded"


def test_specialist_boards_need_explicit_remote_mode_and_global_hiring():
    lever = core_ats.parse_lever_payload([
        {"text": "Backend Engineer", "categories": {"location": "Global", "commitment": "Contract"},
         "workplaceType": "remote", "hostedUrl": "https://jobs.lever.co/sample/101"},
        {"text": "Hybrid vacancy", "categories": {"location": "Global"}, "workplaceType": "hybrid"},
        {"text": "US vacancy", "categories": {"location": "United States"}, "workplaceType": "remote"},
    ], "CoinMarketCap")
    ashby = core_ats.parse_ashby_payload({"jobs": [
        {"title": "QA Engineer", "location": "Remote - Global", "isRemote": True, "workplaceType": "Remote"},
        {"title": "Join our talent network", "location": "Remote - Global", "isRemote": True},
        {"title": "Mixed signals", "location": "Remote - Global", "isRemote": True, "workplaceType": "Hybrid"},
    ]}, "Trust Wallet")
    with patch("pipeline.international_careers.fetch_careers_jobs", return_value=[]), \
            patch.object(core_ats, "fetch_greenhouse_jobs", return_value=[]), \
            patch.object(core_ats, "fetch_lever_jobs", return_value=lever), \
            patch.object(core_ats, "fetch_ashby_jobs", side_effect=lambda token, _: ashby if token == "trust-wallet" else []):
        rows = core_search.fetch_international_employer_jobs().to_dict("records")
    assert [row["title"] for row in rows] == ["QA Engineer", "Backend Engineer"]
    assert rows[1]["job_type"] == "contract" and rows[1]["job_url"] == "https://jobs.lever.co/sample/101"
    assert all(classify_posting_location(row)[0] == "eligible" for row in rows)
    assert all(classify_posting_location(row, "You must reside in Canada.")[0] == "excluded" for row in rows)
