"""Employer fallback works without a search engine, platform access or a model."""
from datetime import datetime, timezone, timedelta
from unittest.mock import Mock, patch

import requests
from bs4 import BeautifulSoup

from pipeline import core_ats as ats, core_search as search, core_local_sources as local
from pipeline import employer_inventory, scalable_careers, palestine_employers
from pipeline.board_watch import identity
from pipeline.core_match import classify_posting_location
from QA.regression.test_local_employer_discovery import _info, PATH


def test_office_details_only_expand_an_unambiguous_workplace():
    card = dict(location={"name": "London"}, offices=[dict(name="London", location="London, United Kingdom")])
    def location(item):
        return ats.parse_greenhouse_payload({"jobs": [item]}, "Firm")[0]["location"]
    assert location(card) == "London, United Kingdom"
    assert location(dict(card, offices=card["offices"] * 2)) == "London"
    assert location(dict(card, location=dict(name="Remote"))) == "Remote"
    office = dict(addressLocality="Seattle", addressCountry="United States")
    job = dict(location="Seattle", address=dict(postalAddress=office), isRemote=False)
    def place(card):
        return ats.parse_ashby_payload({"jobs": [card]}, "Firm")[0]["location"]
    assert place(job) == "Seattle, United States"
    assert place(dict(job, isRemote=True)) == "Seattle"
    assert place(dict(job, secondaryLocations=["Berlin"])) == "Seattle"


def test_tower_custom_url_needs_exact_tenant_host_and_requisition():
    url = "https://www.tower-research.com/open-positions/?gh_jid=123"
    assert identity("greenhouse", "towerresearchcapital", url).endswith("?gh_jid=123")
    assert not identity("greenhouse", "another", url)
    assert not identity("greenhouse", "towerresearchcapital", url + "&gh_jid=999")
    assert not identity("greenhouse", "towerresearchcapital", url.replace(".com/", ".com.example/"))


def test_shared_recovery_uses_public_board_and_keeps_country_restrictions():
    spec, = [s for s in search.employer_boards() if s[1] == "practicebetter"]
    role = dict(title="Analytics Engineer", location={"name": "Remote - Canada"},
                absolute_url="https://job-boards.greenhouse.io/practicebetter/jobs/123",
                first_published="2026-12-18T13:00:00Z",
                content="Develop and test SQL workflows and maintain reliable company data warehouse pipelines.")
    response = Mock(status_code=200, content=b"public")
    response.json.return_value = {"jobs": [role]}
    with patch.object(requests, "get", return_value=response) as get:
        result = employer_inventory.observe(spec, {}, "sample", datetime.now(timezone.utc))
    assert get.call_count == 1 and get.call_args.args[0].startswith("https://boards-api.greenhouse.io/")
    row, = result["p_rows"]
    assert classify_posting_location(row, row["description"], "Palestine")[0] != "eligible"
    assert classify_posting_location(row, row["description"], "Canada")[0] == "eligible"


def test_smartrecruiters_checks_public_active_detail_and_does_not_follow_ref():
    index = "https://api.smartrecruiters.com/v1/companies/ScalableGmbH/postings?limit=100"
    card = dict(id="744000168741139", name="Junior Software Engineer", company=dict(identifier="ScalableGmbH"),
                ref="https://other.example", releasedDate=datetime.now(timezone.utc).isoformat())
    detail = dict(card, active=True, visibility="PUBLIC", location=dict(fullLocation="Berlin, Germany", hybrid=True),
                  postingUrl="https://jobs.smartrecruiters.com/ScalableGmbH/744000168741139-junior",
                  jobAd=dict(sections=dict(jobDescription=dict(text="Build and test Java web services with the team."),
                                           qualifications=dict(text="Practical work on university projects is accepted."))))
    with patch.object(scalable_careers, "_read", side_effect=[{"content": [card, card]}, detail]) as get:
        row, = scalable_careers.openings(index, "Scalable Capital")
    assert get.call_args.args[0] == index.split("?")[0] + "/" + card["id"]
    assert not row["is_remote"]
    for changes in (dict(active=False), dict(visibility="PRIVATE"), dict(name="Senior Software Engineer"),
                    dict(postingUrl=card["ref"]), dict(jobAd={}), dict(id="744000168741138")):
        assert not scalable_careers._role(card, dict(detail, **changes), "Scalable Capital")
    assert not scalable_careers._listed(dict(card, releasedDate=(datetime.now(timezone.utc)-timedelta(days=31)).isoformat()))


def test_workday_keeps_cities_together_without_inventing_workplaces():
    info = _info(additionalLocations=["Palestine, Nablus", "Palestine, Nablus", "Canada", None])
    row = local._nvidia_posting(info, PATH)
    assert row["location"] == "Palestine, Rawabi / Palestine, Nablus"


def test_jobsps_profile_can_keep_an_independent_verified_domain():
    from QA.regression.test_local_collection_budget import _collect
    import pandas as pd
    frame = pd.DataFrame([{"company name": "Inab Technologies", "jobs website":
                           "https://www.jobs.ps/employers/inab/jobs"}])
    employer = Mock(return_value=[])
    with patch.object(palestine_employers, "discover", return_value=[]) as discover:
        _collect(frame, [0], employer, Mock(return_value=pd.DataFrame()), Mock(return_value=[]))
    employer.assert_not_called()
    assert discover.call_args.args[0] == [("Inab Technologies", "inabtech.com")]


def test_ramallah_audit_recovery_requires_verified_apply_link_and_technology_duties():
    from pipeline.core_shortlist import candidate_path_matches
    title = "Intern | IT Audit | Ramallah"
    url = "https://middleeastjobs.deloitte.com/careersME/PipelineDetail/IT-Audit/123"
    markup = (f'<main><h2>{title}</h2><article class="article--details"><p>Ramallah, Palestine</p>'
              'Assist in testing and evaluating records, systems, and controls. Learn risk assessment.</article>'
              '<a href="https://middleeastjobs.deloitte.com/careersME/Login?pipelineId=123">Apply</a></main>'
              '<script type="application/ld+json">{"@type":"JobPosting","title":"' + title + '",'
              '"datePosted":"2025-12-20"}</script>')
    def parse(html):
        return palestine_employers._deloitte_detail(BeautifulSoup(html, "html.parser"), title, url, "Deloitte")
    row = parse(markup)
    assert row["job_type"] == "internship"
    assert candidate_path_matches(title, row["description"], ["security", "qa"]) == ("security",)
    assert not candidate_path_matches("Financial Audit", row["description"], ["security"])
    assert not parse(markup.replace("pipelineId=123", "pipelineId=999"))
    assert not parse(markup.replace("Ramallah, Palestine", "Dubai"))


def test_next_dynamics_requires_a_named_role_and_live_application():
    url = "https://nextdynamicsinc.com/careers/data-engineer"
    markup = ('<main><h1>Data Engineer</h1><a href="#apply">Apply</a><div>'
              '<section>Key responsibilities</section><section><h2>Required qualifications</h2>SQL</section></div>'
              '<div id="apply"><form></form></div></main>'
              '<script type="application/ld+json">{"@type":"JobPosting","title":"Data Engineer",'
              '"directApply":true,"datePosted":"2025-11-10T18:00:00Z","url":"' + url + '",'
              '"hiringOrganization":{"name":"Next Dynamics Inc."}}</script>')
    def parse(html):
        return palestine_employers._next_detail(BeautifulSoup(html, "html.parser"), "Data Engineer", url, "Next Dynamics")
    row = parse(markup)
    assert row["date_posted"].startswith("2025-11") and not row["location"]
    assert row["date_posted"] == parse(markup.replace("00Z", "00+00:00"))["date_posted"]
    assert not parse(markup.replace("00Z", "00"))
    assert not parse(markup.replace(url, url+"2"))
    assert not parse(markup.replace("<form></form>", ""))
