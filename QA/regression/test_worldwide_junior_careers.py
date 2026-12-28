"""Public career page fixtures. Never follow email controls or submit forms."""
import json
from unittest.mock import patch
from urllib.parse import quote, urlsplit

import requests

from pipeline import international_careers as careers
from pipeline.core_match import classify_posting_location


def page(url, markup):
    response = requests.Response()
    response.status_code = 200
    response._content = f'<link rel="canonical" href="{url}"><main>{markup}</main>'.encode()
    return response


def read(token, title, index_html, metadata, mailbox, **changes):
    company, index = careers.CAREERS[token]
    url = index.rstrip("/") + "/role"
    board = index_html.format(path=urlsplit(url).path, title=title.replace(" — ", ", "))
    job = {"@type": "JobPosting", "title": title, "url": url, "jobLocationType": "TELECOMMUTE",
           "datePosted": "2026-09-01", "hiringOrganization": {"name": company}, **changes}
    body = f"""<script type="application/ld+json">{json.dumps(job)}</script>
        <article><h1>{title}</h1>{metadata}<h2>Requirements</h2>
        Build APIs in Python and write tests for the distributed platform. Work with the product team.
        <a href="mailto:{mailbox}?subject=Application%3A%20{quote(title)}">{mailbox}</a></article>"""
    with patch("requests.get", side_effect=[page(index, board), page(url, body)]) as get:
        rows = careers.fetch_careers_jobs(token, company)
        assert [call.args[0] for call in get.call_args_list] == [index, url]
        return rows


SENDNOW = ("sendnow", "Junior AI Engineer", '<li><a href="{path}"><div><div>{title}</div></div></a></li>',
           "<dt>Location</dt><dd>Remote, worldwide</dd>", "careers@sendnow.live")
SNAP = ("snapvibr", "Software Engineering Intern", '<article><h3><a href="{path}">{title}</a></h3></article>',
        '<header><span class="career-badge-remote">100% Remote (Worldwide)</span>'
        '<span class="career-badge">Accepting Applications</span></header>', "careers@snapvibr.com")


def test_junior_employer_layouts_retain_role_dates_and_application_pages():
    recast = ("recastagency", "Junior Developer", '<a href="{path}"><h3>{title}</h3></a>',
              "<dt>Location</dt><dd>Remote · Worldwide</dd>", "info@recast-agency.com")
    proofline = ("proofline", "Software Engineering Intern — Developer Tools",
                 '<a class="career-link" href="{path}"><h3>{title}</h3></a>',
                 '<header><p class="learn-meta">Fully remote worldwide · Paid</p></header>',
                 "intern-applicants@proofline.sh")
    for spec in (SENDNOW, SNAP, recast, proofline):
        [row] = read(*spec)
        assert row["date_posted"] == "2026-09-01" and row["title"] == spec[1]
        assert row["job_url"].endswith("/role") and "@" not in row["description"]
        assert classify_posting_location(row)[0] == "eligible"
        if "Intern" in row["title"]:
            assert row["job_type"] == "internship"


def test_worldwide_metadata_cannot_override_a_country_list_or_expired_posting():
    assert not read(*SENDNOW, validThrough="2020-09-10")
    assert not read(*SENDNOW, jobLocationType="OnSite")
    world = {"@type": "Country", "name": "Worldwide"}
    assert read(*SNAP, applicantLocationRequirements=world)
    for countries in ([], None, [world, {}], [world, "US"], [{"@type": "Country", "name": "India"}]):
        assert not read(*SENDNOW, applicantLocationRequirements=countries)
    assert not read(*SENDNOW, jobLocation={"address": {"addressCountry": "US"}})
    assert not read(*SNAP[:3], SNAP[3].replace("Accepting Applications", "Closed"), SNAP[4])
    assert not read(*SENDNOW[:3], SENDNOW[3].replace("worldwide", "US"), SENDNOW[4])
    for mailbox, changes in (("other@example.org", {}), (SENDNOW[4], {"url": "https://wrong.example/role"}),
                             (SENDNOW[4], {"hiringOrganization": {"name": "Another employer"}})):
        try:
            read(*SENDNOW[:4], mailbox, **changes)
        except ValueError:
            continue
        raise AssertionError("Unverified employer application accepted")


def test_late_internship_and_explicit_junior_cards_survive_one_board_pass():
    from pipeline.core_shortlist import candidate_path_matches
    company, base = careers.CAREERS["sendnow"]
    titles = [f"Junior Backend Engineer {i}" for i in range(5)] + ["AI Engineering Intern",
             "Browser Extension Engineer", "Technical Support Engineer", "Senior AI Engineer"]
    cards = "".join(f'<li><a href="/careers/r{i}"><div><div>{name}</div></div>'
                    f'{"Junior" if i in (6, 7) else "Other"} · Remote, worldwide</a></li>'
                    for i, name in enumerate(titles))
    with patch("requests.get", side_effect=[page(base, cards)] + [page(base + f"/r{i}", "")
                                                                for i in range(8)]), \
            patch.object(careers, "_structured_role", return_value={"datePosted":"2026-12-22"}), \
            patch.object(careers, "_detail", side_effect=lambda token, url, title, *args: title):
        assert careers.fetch_careers_jobs("sendnow", company) == titles[:8]
    assert candidate_path_matches(titles[5], "", ["ai_ml"]) == ("ai_ml",)
    assert candidate_path_matches(titles[6], "", ["frontend"]) == ("frontend",)
    assert not candidate_path_matches("AI sales intern", "", ["ai_ml"])


def test_internships_require_role_specific_evidence_for_generic_titles():
    from pipeline.core_shortlist import candidate_path_matches as paths
    from pipeline.core_filter import technical_roles
    import pandas as pd
    agent = "Agent Trust and Identity Intern"
    cloud = "Cloud Services Intern"
    assert len(technical_roles(pd.DataFrame({"title": [agent, cloud]}))) == 2
    assert paths(agent, "Build and test multi-agent systems using MCP.", ["ai_ml"]) == ("ai_ml",)
    assert not paths(agent, "Join our AI team.", ["ai_ml"])
    assert paths(cloud, "", ["devops"]) == ("devops",)
    title = "Software Engineering Intern"
    line = "Fix several real customer-reported bugs to learn how the frontend, backend, database and deploys fit together."
    assert paths(title, line, ["fullstack"]) == ("fullstack",)
    assert not paths(title, "Optional skills include frontend, backend, database.", ["fullstack"])
