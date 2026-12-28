from datetime import datetime, timezone
import json
from unittest.mock import patch

from bs4 import BeautifulSoup

from pipeline import core_local_sources as local, core_search as search
from pipeline.core_ats import _employer_board
from pipeline.core_match import classify_posting_location
from pipeline.international_careers import _remote_entry
from QA.regression.test_local_employer_discovery import PATH, _info, _response
from QA.regression.test_quality_funnel import BODY


def test_remote_worldwide_invitation_needs_unrestricted_role_evidence():
    row = dict(title="DevOps Engineer", location="Remote", is_remote=True,
               description="Hiring a DevOps Engineer (Hong Kong, hybrid or remote, full-time, worldwide candidates welcome).")
    for country in ("Palestine", "India"):
        assert classify_posting_location(row, home_country=country)[0] == "eligible"
    for change in (dict(hiring_scope="Canada"), dict(secondary_locations=["Canada"]),
                   dict(description=row["description"] + " Canada only."),
                   dict(description="Remote, full-time, worldwide customers welcome.")):
        assert classify_posting_location(dict(row, **change))[0] != "eligible"


def test_remote_entry_country_list_overrides_broad_ad_and_expiry_is_enforced():
    index = "https://macrocoderz.com/careers"
    url = index + "/python-developer"
    title = "Python Developer"
    job = dict(title=title, url=url, hiringOrganization={"name":"MacroCoderz"},
               jobLocationType="TELECOMMUTE", directApply=True, datePosted="2026-12-01",
               validThrough="2027-01-01T00:00:00Z", employmentType="FULL_TIME",
               description=BODY + " Remote worldwide.", applicantLocationRequirements=[
                   {"@type":"Country", "name":"India"}])
    job["@type"] = "JobPosting"

    def read(link):
        if link == index:
            html = f'<main><a href="/careers/python-developer"><h3>{title}</h3><li>Remote</li><li>Entry level</li></a></main>'
        else:
            assert link == url
            html = (f'<main><h1>{title}</h1><form><input name="cv"><input name="role" value="{title}">'
                    f'<button type="submit"></button></form><script type="application/ld+json">{json.dumps(job)}</script></main>')
        return BeautifulSoup(html, "html.parser")

    now = datetime(2026,12,27,tzinfo=timezone.utc)
    row, = _remote_entry(index, read, now)
    row["source"] = "ats_macrocoderz"
    assert classify_posting_location(row, home_country="India")[0] == "eligible"
    assert classify_posting_location(row, home_country="Palestine")[0] == "excluded"
    assert classify_posting_location(row, home_country="Unspecified")[0] == "unknown"
    assert not _remote_entry(index, read, now.replace(year=2027))
    job["url"] += "-other"
    assert not _remote_entry(index, read, now)


def test_personal_search_terms_never_occupy_unused_feed_slots():
    profile = dict(paths=["mobile"], experience_level="entry", country_code="PS", search_term="private")
    segments = search.search_segments([profile], 0)
    assert len(set(segments)) == len(segments) == 8
    assert ("PS", "", "graduate") in segments and ("PS", "", "intern") in segments
    assert "private" not in str(segments)


def test_local_priority_does_not_increase_detail_requests():
    jobs = [dict(externalPath=PATH.replace("2001",str(i)), title="Engineer") for i in range(15)]
    jobs.append(dict(externalPath=PATH,title="Graduate Software Engineer"))
    with patch.object(local.requests,"post",return_value=_response({"jobPostings":jobs})), \
            patch.object(local.requests,"get",return_value=_response({"jobPostingInfo":_info()})) as get:
        found = local._nvidia_palestine_jobs()
    assert len(found) == 1 and get.call_count == 10
    assert get.call_args_list[0].args[0].endswith(PATH)


def test_vatrin_location_is_link_specific_and_requires_full_detail():
    html = ('<a href="/careers/backend"><p>Backend Engineer</p><p>Full Time, Partially Remote, Ramallah Office</p></a>'
            '<a href="/careers/frontend"><p>Frontend Engineer</p></a>')
    one, two = _employer_board(html,"https://vatrin.app/en/careers","Vatrin")
    assert one["location"] == "Ramallah" and one["description_completeness"] == "partial"
    assert two["location"] != "Ramallah"


def test_graduate_sponsorship_requires_matching_application_and_no_denial():
    role = dict(title="Graduate FPGA Engineer", location="Chicago, United States", company="Optiver",
                job_url="https://www.optiver.com/join-us/jobs/123/?gh_jid=123",
                description=BODY + " Optiver is supportive of US immigration sponsorship for this role.",
                description_completeness="full")
    row, = search.board_openings("optiverus", [role])
    assert classify_posting_location(row)[0] == "international"
    assert not search.board_openings("optiverus", [dict(role, job_url=role["job_url"]+"4")])
    assert not search.board_openings("optiverus", [dict(role, description=role["description"]+" No visa sponsorship.")])
    assert classify_posting_location(dict(role, company="Other"))[0] != "international"
