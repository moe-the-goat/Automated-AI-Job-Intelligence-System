"""Small, synthetic HTML fixtures. No CVs, network calls or saved board copies."""
from datetime import date, timedelta
import json
from types import SimpleNamespace
from unittest.mock import patch, Mock

import pandas as pd
from bs4 import BeautifulSoup

from pipeline import core_local_sources as local, palestine_employers as boards, dooz
from pipeline.core_match import classify_posting_location
from pipeline.local_registry import DISCOVERY, BOARDS, ADDITIONS
from QA.regression.test_local_collection_budget import _collect

BODY = "Build data pipelines, implement automated tests and work with Python and SQL every day."
ROLE = "Mobile Developer"


def response(html="", code=200):
    return SimpleNamespace(content=html.encode(), text=html, status_code=code)


def read(url, *pages):
    health = {}
    with patch("requests.get", side_effect=pages) as get:
        jobs = local.get_ats_jobs("Sample", url, health=health)
    assert all(call.kwargs["allow_redirects"] is False for call in get.call_args_list)
    return jobs, health


def test_missing_addresses_are_filled_without_replacing_manual_urls_or_duplicating_aliases():
    aliases = ["حساباتي - Hesabate", "MMS Software Solutions"]
    employers = aliases + [name for name in BOARDS if name not in aliases]
    df = pd.DataFrame({"Company Name": employers + ["Other"], "Jobs Website": ""})
    df.loc[2, "Jobs Website"] = "https://example.org/new"
    with patch.object(local, "LOCAL_COMPANY_FILES", [__file__]), patch.object(pd, "read_excel", return_value=df):
        frame = local.load_local_companies()
    assert frame.iloc[2]["jobs website"] == "https://example.org/new"
    assert frame.iloc[len(BOARDS)]["jobs website"] == ""
    assert len(frame) == len(df) + len(ADDITIONS)
    fetch = Mock(return_value=[])
    _collect(frame.iloc[:2], [0], fetch, Mock(return_value=pd.DataFrame()), Mock(return_value=[]))
    assert fetch.call_count == 1
    assert fetch.call_args.args[1] == "https://hesabate.hesabate.com/jobs"


def test_employer_sites_rotate_and_never_include_unrelated_domains():
    assert not {"codeskytech.com", "safarway.com"} & set(DISCOVERY.values())
    assert set().union(*(set(local._rotate(list(DISCOVERY), day)[:6]) for day in range(21))) == set(DISCOVERY)
    for name, url in {**BOARDS, **ADDITIONS}.items():
        assert name == "Klinico" or url in boards.DIRECT or url in boards.MONITORS


def test_shared_application_widgets_do_not_become_confirmed_postings():
    for name, page in [
        ("Mediflex Cloud", '<div class="job-card"><h4 class="job-title">Developer</h4>'
         '<button>Apply Now</button></div><form><select><option>Developer</option></select></form>'),
        ("Unicoders", '<main>Open Positions Developer Ramallah, Palestine <button>Apply Now</button></main>'),
    ]:
        jobs, health = read(ADDITIONS[name], response(page))
        assert not jobs and health["status"] == "discovery_only"
        assert read(ADDITIONS[name], response("<main>Join us</main>"))[1]["status"] == "unsupported"


def test_supercode_verifies_the_application_id_and_ignores_talent_pools():
    url = "https://www.supercode.ps/en/job/apply/new?id=4"
    card = f'<div class="job-item"><h2>{ROLE}</h2><a href="{url}">Apply</a></div>'
    index = card + card.replace(ROLE, "Join the Super Code team") + card.replace("www.supercode.ps", "else.example")
    detail = (f'<h1>Apply {ROLE}</h1><div class="contact-area">Qualifications {BODY}'
              '<form action="/en/job/apply/new"><input name="job_id" value="4">'
              '<button type="submit">Submit</button></form></div>')
    jobs, _ = read(ADDITIONS["Super Code"], response(index), response(detail))
    assert len(jobs) == 1 and jobs[0]["job_url"] == url and not jobs[0]["location"]
    assert "Submit" not in jobs[0]["description"]
    for invalid in (detail.replace('value="4"', 'value="7"'), detail.replace(ROLE, "Other"),
                    detail.replace("<button", "<button disabled")):
        assert not read(ADDITIONS["Super Code"], response(index), response(invalid))[0]


def test_empty_current_sections_cannot_resurrect_previous_or_speculative_roles():
    for url, markup in [
        (BOARDS["Logitude PS"], "<h2>Current Openings</h2>No open positions​ currently"
         "<h2>Previous Opportunities</h2><a href='/jobs/old'>Developer</a>"),
        (BOARDS["Alameen Technologies"], "<h2>No open positions right now</h2>Upload your CV"),
        (BOARDS["MMS Software Solutions"], "لا يوجد شاغر وظيفي متاح في الوقت الحالي"),
        ("https://www.adham.ps/career", "No open positions at the moment."),
        ("https://iscosoft.com/careers", "لا توجد وظائف شاغرة حالياً"),
        ("https://www.bisan.com/careers", "we don't have open positions"),
        ("https://provision.ps/en/careers", '<a href="https://provision.ps/en/careers/3">Developer Closed</a>'),
    ]:
        rows, health = read(url, response(markup))
        assert not rows and health["status"] == "empty", health
        assert read(url, response("Apply for future consideration"))[1]["status"] == "unsupported"
        assert read(url, response(code=403))[1]["status"] == "blocked"


def test_homyt_requires_same_title_and_number_and_never_assumes_workplace():
    base = "https://homyt.com/en/join_show/11"
    links = f'<a href="https://homyt.com/join_detail/3">{ROLE}</a><a href="https://bad.example/4">Else</a>'
    detail = (f'<article class="blog-item"><h1>{ROLE}</h1><h3>{ROLE}</h3>{BODY}'
              '<a href="https://homyt.com/join_apply/3">Apply</a></article>')
    jobs, h = read(base, response(links), response(detail))
    assert len(jobs) == h["full"] == 1 and jobs[0]["job_url"] == "https://homyt.com/en/join_detail/3"
    assert not jobs[0]["date_posted"] and classify_posting_location(jobs[0])[0] == "unknown"
    for wrong in (detail.replace("apply/3", "apply/4"), detail.replace(ROLE, "Other")):
        assert not read(base, response(links), response(wrong))[0]


def test_degree_alternative_does_not_merge_independent_training_requirements():
    from bs4 import BeautifulSoup
    from pipeline.cv_evidence import recover

    def evidence(items):
        page = BeautifulSoup(
            '<main><div id="wrap" class="js_hr_recruitment"><h1>Trainee</h1>'
            '<h3>Requirements</h3><ul><li>Degree in computing or IT</li>'
            + items + '</ul><a href="/jobs/apply/trainee-1">Apply</a></div></main>', "html.parser")
        row = boards._krioza_detail(page, "Trainee", ADDITIONS["Krioza"] + "/trainee-1", "Krioza")
        return recover("Built Python services backed by SQL databases.", row["description"], "", "")

    assert evidence("<li>Basic Python</li><li>Basic SQL and databases</li>")[0]
    assert not evidence("<li>Basic <b>Python</b> or <b>SQL</b></li>")[0]


def test_training_requires_positive_count_and_job_specific_apply():
    base = ADDITIONS["Krioza"]
    listing = f'<main><a href="/jobs/trainee-1"><h3>{ROLE}</h3><h5>1 open position</h5></a></main>'
    detail = (f'<main><div id="wrap" class="js_hr_recruitment"><h1>{ROLE}</h1>'
              f'<h3>Requirements</h3>{BODY}<address>Ramallah</address><a href="/jobs/apply/trainee-1">Apply</a></div></main>')
    rows, h = read(base, response(listing), response(detail))
    assert len(rows) == h["full"] == 1 and rows[0]["location"] == "Ramallah"
    assert not read(base, response(listing.replace("1 open", "0 open")))[0]
    assert not read(base, response(listing), response(detail.replace("trainee-1", "something")))[0]


def test_erpmax_closed_position_never_inherits_another_roles_form():
    url = BOARDS["ERPMax Solutions"]
    card = (f'<div class="result"><div class="my-5"><h3>{ROLE}</h3>{BODY}'
            '<a href="/job_application?new=1&job_title=mobile-developer">Apply Now</a></div></div>')
    old = card.replace(BODY, BODY+" آخر موعد للتقديم هو 1/1/2020.")
    jobs, h = read(url, response(old+card))
    assert h["expired"] == h["full"] == 1 and jobs[0]["job_url"].endswith("mobile-developer")
    assert not read(url, response(card.replace("mobile-developer", "manager")))[0]


def test_arabic_training_requires_application_route_and_employer_workplace():
    base = ADDITIONS["Astra"]
    title = "فرصة تدريب في الدعم الفني"
    listing = f'<a class="careers-job" href="/careers/7/"><b>{title}</b></a>'
    detail = (f'<h1>{title}</h1><article class="careers-about">{BODY}</article>'
              '<div class="careers-hero-job"><span class="careers-chip">تدريب</span>'
              '<span class="careers-chip">مكتب بيت أولا</span></div>'
              '<a class="careers-cta" href="#apply">Apply</a><form id="apply"></form>')
    jobs, _ = read(base, response(listing), response(detail))
    assert jobs[0]["job_type"] == "internship" and classify_posting_location(jobs[0])[2] == "local"
    assert not read(base, response(listing), response(detail.replace('id="apply"', 'id="closed"')))[0]


def test_ooredoo_checks_both_closing_dates_and_keeps_tokens_out():
    base = ADDITIONS["Ooredoo Palestine"]
    link = '<a href="/palestine/vacancy/4">Developer</a>'
    listing = f'<tr><td>VAC7</td><td>{link}</td><td>IT</td><td>02-Jan-2027</td></tr>'
    detail = ('<div class="vacancydetails"><h3 class="vac-num">VAC7 - Developer</h3>'
              '<ul class="searchCategs"><li><div class="descr">Closing Date:</div>'
              '<div class="sc-val">02-Jan-2027</div></li><li><div class="descr">Location:</div>'
              '<div class="sc-val">Palestine - Ramallah</div></li></ul>'
              f'<div class="sectn">{BODY}</div><div class="sectn">More skills</div>'
              '<a href="/register?token=secret">Apply for this Vacancy</a></div>')
    with patch.object(boards, "_today", return_value=date(2027, 1, 2)):
        jobs, _ = read(base, response(listing), response(detail))
        assert jobs[0]["valid_through"] == "2027-01-02" and "secret" not in str(jobs)
        for wrong in (detail.replace("02-Jan", "01-Jan"), detail.replace("VAC7", "VAC8")):
            assert not read(base, response(listing), response(wrong))[0]
    with patch.object(boards, "_today", return_value=date(2027, 1, 3)):
        assert not read(base, response(listing))[0]


def test_site_search_requires_exact_host_and_open_structured_evidence_even_for_older_ads():
    name = "InterTech"
    host = DISCOVERY[name]
    url = f"https://{host}/jobs/developer-7"
    post = {"@type":"JobPosting", "title": ROLE, "url":url, "hiringOrganization":{"name":name},
            "datePosted":(boards._today()-timedelta(days=15)).isoformat(), "description":BODY}
    def html(record):
        return '<script type="application/ld+json">'+json.dumps(record)+'</script>'
    sites = [(name,host)]
    hits = [dict(href=f"https://{host}.example.org/jobs/7"), dict(href=url), dict(href=url)]
    with patch("pipeline.core_websearch.search_paused", return_value=False), \
            patch("pipeline.core_websearch.web_search", return_value=hits) as search, \
            patch("requests.get", return_value=response(html(post))) as get:
        rows = boards.discover(sites, float("inf"), set())
        assert len(rows) == 1 and rows[0]["job_url"] == url and get.call_count == 1
        assert search.call_args.kwargs["timelimit"] is None
    for change in (dict(url=url+"8"), dict(validThrough="2001-04-01"), dict(hiringOrganization={"name":"Other"})):
        assert not boards._indexed_role(html({**post, **change}), url, name)


def test_dooz_requires_recent_identified_notices_and_strips_contact_instructions():
    url = "https://www.dooz.ps/p/123"
    title = "مطلوب محلل بيانات"
    markup = (f'<link rel="canonical" href="{url}"><div class="body-story"><h1>{title}</h1>'
              '<h4>آخر موعد للتقديم هو 21.12.2026.</h4><div>تعلن شركة تدريب عن توفر شاغر'
              f'<p>متطلبات الوظيفة: {BODY}</p><p>المكان: بيت لحم</p><p>How to Apply private@example.org</p></div>'
              '<small>2026-12-17 || 11:59</small></div>')
    def parse(html, now=date(2026,12,21)):
        return dooz.parse_ad(BeautifulSoup(html,"html.parser"),url,title,now,7)
    job = parse(markup)
    assert job["company"] == "شركة تدريب" and job["location"] == "بيت لحم"
    assert job["valid_through"] == "2026-12-21" and "private" not in str(job)
    assert not parse(markup, date(2026,12,22))
    assert not parse(markup.replace(url, url+"1"))
    assert not parse(markup.replace("تعلن", "غير معلوم"))
    assert not parse(markup.replace("2026-12-17", "2026-11-17"))


def test_local_path_clues_require_relevant_evidence():
    from pipeline.core_shortlist import candidate_path_matches
    paths = ("backend", "security", "data_analysis")
    title = "Odoo Technical & Integration Trainee"
    assert candidate_path_matches(title, "", paths) == ()
    assert candidate_path_matches(title, "Python and API integration", paths) == ("backend",)
    assert candidate_path_matches("محلل إحصائي", "", paths) == ("data_analysis",)
    assert candidate_path_matches("مساعد في الأمن السيبراني", "", paths) == ("security",)


def test_palaid_requires_matching_detail_even_if_slug_is_misleading():
    board = '<h3>Product Design Intern</h3><a href="https://www.palaid.ps/electrical-engineer">Apply Now</a>'
    detail = (f'<main><h1>Product Design Intern</h1>Internship West Bank, Palestine {BODY}'
              '<a href="https://www.palaid.ps/submit-your-application">Apply</a></main>')
    url = ADDITIONS["Palaid"]
    jobs, h = read(url, response(board), response(detail))
    assert h["full"] == 1 and jobs[0]["job_type"] == "internship"
    assert not read(url, response(board), response(detail.replace("Product Design", "Electrical")))[0]


def test_monitor_rechecks_new_details_but_never_reads_archive_or_redirects():
    listing = ('Current Openings<a href="/jobs/dev">Dev</a><a href="https://unrelated.org/jobs/dev">Ignore</a>'
               '<h2>Previous Opportunities</h2><a href="/jobs/old">Archive</a>')
    url = BOARDS["Logitude PS"]
    jobs, h = read(url, response(listing), response(code=429))
    assert not jobs and h["status"] == "rate_limited"
    jobs, h = read(url, response(listing), response(code=302))
    assert not jobs and h["status"] == "failed"


def test_dooz_stops_on_denial_and_follows_only_own_article_ids():
    def entry(link):
        return f'<div class="main-title2"><a href="{link}">مطلوب مطور</a></div>'
    index = entry("https://other.example/p/1") + entry("https://www.dooz.ps/p/2") + entry("https://www.dooz.ps/p/3")
    health = {}
    with patch("requests.get", side_effect=[response(index),response(code=403)]) as get:
        assert not dooz.fetch_dooz(7, health)
    assert health["status"] == "blocked" and get.call_count == 2
    assert get.call_args.args[0] == "https://www.dooz.ps/p/2"


def test_old_open_requisition_survives_only_with_current_employer_deadline():
    url = "https://www.intertech.ps/jobs/123"
    today = boards._today()
    posting = {"@type":"JobPosting", "title":ROLE, "url":url, "hiringOrganization":{"name":"InterTech"},
               "datePosted":(today-timedelta(days=95)).isoformat(), "description":BODY}
    def parse(record):
        markup = '<script type="application/ld+json">'+json.dumps(record)+'</script>'
        return boards._indexed_role(markup, url, "InterTech")
    assert not parse(posting)
    assert not parse(dict(posting, validThrough=(today-timedelta(days=1)).isoformat()))
    open_role = parse(dict(posting, validThrough=(today+timedelta(days=5)).isoformat()))
    assert open_role and local.drop_stale_ats_jobs([open_role]) == [open_role]
    assert not local.drop_stale_ats_jobs([dict(open_role,valid_through="2020-02-01")])
