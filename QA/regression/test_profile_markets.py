from unittest.mock import patch
import pandas as pd
from pipeline.countries import residence
from pipeline.core_search import fetch_himalayas_jobs, search_segments, _FEED_TERMS
from pipeline.core_match import classify_posting_location
from pipeline.region_weighting import PATH_LABELS


def test_market_rotation_is_bounded_and_independent_of_private_inputs():
    assert set(_FEED_TERMS) == set(PATH_LABELS)
    profiles = [dict(country_code=code, experience_level="senior", paths=["security"],
                     cv_text="private", search_queries=[{"search_term":"private"}])
                for code in "PS US GB CA DE JP IN ES FR".split()]
    observed = set()
    for day in range(9):
        segments = search_segments(profiles, day)
        assert len(segments) == 8 and segments == search_segments(profiles[::-1], day)
        observed.update(code for code, level, term in segments if level == "Senior" and term == "security")
    assert len(observed) == 9
    assert not search_segments([], 0)
    assert len({search_segments([dict(paths=list(PATH_LABELS))], d)[0][-1] for d in range(13)}) == 13


def test_feed_pages_share_space_under_the_cap():
    def page(url):
        assert "private" not in url
        return pd.DataFrame([dict(job_url=url+str(i), company="Example", hiring_scope="Worldwide")
                             for i in range(20)])
    segments = search_segments([dict(country_code="DE", experience_level="mid", paths=["qa"])])
    with patch("pipeline.core_search._himalayas_page", side_effect=page) as fetch:
        frame = fetch_himalayas_jobs(limit=4, segments=segments)
    assert fetch.call_count == 4
    assert len(frame) == 4 and all(url.endswith("0") for url in frame.job_url)
    assert any("country=DE" in url and "seniority=Mid-level" in url for url in frame.job_url)


def test_workplace_is_individual_and_citizenship_is_not_inferred():
    assert len(residence({"home_country":None})) == 2
    assert residence({"home_country":"PS"})["home_country"] == "Palestine"
    row = dict(location="Remote", hiring_scope="Canada", is_remote=True)
    for country, expected in (("CA","eligible"), ("PS","excluded"), (None,"unknown")):
        home = residence(dict(home_country=country))["home_country"]
        assert classify_posting_location(row, "", home)[0] == expected
    assert classify_posting_location(row, "Canadian citizenship is required.", "Canada")[0] == "unknown"


def test_region_is_neither_exclusion_nor_proof_and_preserves_explicit_limits():
    for region, country in [("Europe", "Germany"), ("North America", "Canada"), ("APAC", "Japan")]:
        vacancy = dict(is_remote=True, location="Remote - " + region)
        assert classify_posting_location(vacancy, "Work from anywhere in the world.", country)[0] == "unknown"
        assert classify_posting_location(vacancy, f"We cannot hire in {country}.", country)[0] == "excluded"
    assert classify_posting_location(dict(location="Remote", hiring_scope="Turkey"), "", "Türkiye")[0] == "eligible"
    for body in ("You must be legally authorized to work in Canada.", "Work authorization is required."):
        assert classify_posting_location(dict(location="Toronto, Canada"), body, "Canada")[0] == "unknown"


def test_each_selectable_country_respects_explicit_hiring_lists_and_denials():
    from pipeline.countries import COUNTRIES
    for country in COUNTRIES.values():
        role = dict(location="Remote", hiring_scope=country)
        assert classify_posting_location(role, "", country)[0] == "eligible", country
        assert classify_posting_location(role, "", "Unspecified")[0] == "unknown", country
        denial = f"We cannot hire in {country}."
        role["hiring_scope"] = "Worldwide"
        assert classify_posting_location(role, denial, country)[0] == "excluded", country
        assert classify_posting_location(role, denial, "Unspecified")[0] == "unknown", country
