"""Protect actionable roles from title noise and already known screening failures."""
from unittest.mock import patch

import pandas as pd

from pipeline.core_filter import _is_english_description, apply_pipeline_filters
from pipeline.core_shortlist import candidate_path_matches, evaluable_candidates, split_shortlist


EN = ("What you will do: Build and maintain cloud services and APIs. Work with our team to "
      "design reliable systems and document your decisions. You will write tests and support "
      "our customers. Requirements: Experience with Python and SQL, good communication skills "
      "and an understanding of software development.")
DE = ("Wir suchen einen Entwickler für unser Team in Berlin. Sie arbeiten eng mit unseren "
      "Kunden zusammen und unterstützen uns bei der Entwicklung neuer Anwendungen. ")


def test_technical_title_noise_does_not_remove_english_employer_listing():
    jobs = pd.DataFrame([dict(title="Web Engineer - JS, TS, Flutter", description=EN,
                              description_completeness="full", origin="global")])
    with patch("pipeline.core_filter._is_english_title", lambda _: False):
        assert len(apply_pipeline_filters(jobs, preserve_postings=True)) == 1


def test_known_non_english_global_text_does_not_occupy_shortlist_slots():
    row = dict(origin="global", _complete_source=True, description=DE * 3)
    frame = pd.DataFrame([dict(row, title="German-only"), dict(row, title="Local", origin="local"),
                          dict(row, title="Snippet", _complete_source=False),
                          dict(row, title="Unresolved", job_url_direct="https://boards.greenhouse.io/x/jobs/4"),
                          dict(row, title="English", description=EN),
                          dict(row, title="Missing", _missing_body=True)])
    assert list(evaluable_candidates(frame).title) == ["Local", "Snippet", "Unresolved", "English"]


def test_bilingual_duties_survive_the_english_screen_but_a_footer_is_not_a_translation():
    assert _is_english_description(DE * 18 + "\n\n" + EN)
    assert not _is_english_description(DE * 18 + "\nWe are an equal opportunity employer. " * 12)


def test_coverage_does_not_displace_full_listing_with_a_multipath_teaser():
    base = dict(path_fit=True, has_location_evidence=True, hiring_route="local", type_fit=True)
    frame = pd.DataFrame([dict(base, title="Ruby on Rails Engineer", path_matches=("backend",),
                               _complete_source=True),
                          dict(base, title="Software Engineer", path_matches=("backend", "fullstack"),
                               _complete_source=False)])
    top, _ = split_shortlist(frame, 1, 0, ["backend", "fullstack"])
    assert list(top.title) == ["Ruby on Rails Engineer"]


def test_specialized_engineering_titles_match_requested_tracks():
    paths = ("backend", "ai_ml", "embedded")
    for title, expected in (("Ruby on Rails Engineer", "backend"), ("AI Platform Engineer", "ai_ml"),
                            ("Junior Linux Kernel Engineer - Ubuntu", "embedded")):
        assert expected in candidate_path_matches(title, "", paths)
    assert not candidate_path_matches("AI Account Manager", "", paths)
