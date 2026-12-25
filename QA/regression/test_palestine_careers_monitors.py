"""Reduced public-page layouts. A recruitment introduction is not a vacancy."""
from datetime import datetime, timezone
import json
from unittest.mock import patch

import requests

from pipeline.local_registry import BOARDS
from pipeline.palestine_employers import monitor


VITA = "AIPilot Software, Inc."
RADIX = "Radix Technologies"
VITA_PAGE = '<div id="root"></div><script src="/assets/index-X-y.js"></script>'
RADIX_PAGE = ('<main class="careers-prerender"><section id="jobs">Open positions</section></main>'
              '<script src="/static/js/main.ab54.js"></script>')


def response(text, code=200):
    result = requests.Response()
    result.status_code = code
    result._content = text.encode()
    result._content_consumed = True
    return result


def check(company, markup, *responses):
    health = {}
    with patch("requests.get", side_effect=[response(markup), *responses]) as get:
        jobs = monitor(BOARDS[company], company, health)
    assert get.call_count == 1 + len(responses)
    assert all(not call.kwargs["allow_redirects"] for call in get.call_args_list)
    return health["status"], jobs


def test_vita_requires_the_actual_careers_message_not_translations_or_role_examples():
    translations = 'noOpenings:"No Open Positions",departments:[{roles:["Engineer"]}]'
    component = ('t("static.careers.title"),jsx("h2",{children:t("static.careers.noOpenings")}),'
                 't("static.careers.contactUs")')
    assert check(VITA, VITA_PAGE, response(translations + component)) == ("empty", [])
    assert check(VITA, VITA_PAGE, response(translations)) == ("unsupported", [])
    assert check(VITA, VITA_PAGE.replace("/assets/", "https://other.test/assets/")) == ("unsupported", [])


def test_radix_all_published_positions_must_be_filled_to_count_as_empty():
    role = '{id:1,key:"ai",department:"engineering",location:"palestine",status:"hired"}'
    script = '["unused"]; "hired"===e.status && t("careers.positionFilled"); roles=['
    assert check(RADIX, RADIX_PAGE, response(script + role + "]")) == ("empty", [])
    mixed = script + role + "," + role.replace("id:1", "id:2").replace("hired", "open") + "]"
    assert check(RADIX, RADIX_PAGE, response(mixed)) == ("unsupported", [])
    assert check(RADIX, RADIX_PAGE, response("x" * 750001)) == ("limited", [])
    with patch("time.monotonic", side_effect=[0, 7]):
        assert check(RADIX, RADIX_PAGE, response(script + role + "]")) == ("limited", [])
    assert check(RADIX, RADIX_PAGE, response("", 429)) == ("rate_limited", [])
    assert check(RADIX, RADIX_PAGE, requests.Timeout()) == ("failed", [])


def test_recruitment_intros_are_discovery_only_and_layout_changes_are_visible():
    endeavor = ('<div id="__nuxt"></div><script>window.__NUXT__.config={public:{'
                'disableFeaturedJob:"true",featuredJobOneURL:"https://example.com/jobs/old"}}</script>')
    intro = ('<main><h1>Join the team</h1><div class="inner-body-desc">'
             'Progmix supports equal employment opportunities.</div></main>')
    assert check("Endeavor", endeavor) == ("discovery_only", [])
    assert check("Endeavor", endeavor.replace("true", "false")) == ("unsupported", [])
    assert check("ProgmiX", intro) == ("discovery_only", [])
    assert check("ProgmiX", intro.replace("</main>", "<h3>Developer</h3></main>")) == ("unsupported", [])


def test_structured_listing_requires_same_site_current_requisition_and_skips_closed_links():
    url = BOARDS[VITA] + "/developer-100"
    def listing(target):
        record = {"@type": "JobPosting", "url": target, "title": "Software Developer",
                  "hiringOrganization": {"name": "AiPilot LLC"},
                  "datePosted": datetime.now(timezone.utc).isoformat(),
                  "description": "Develop Python services, test backend APIs and work with engineers on the full software lifecycle."}
        return '<script type="application/ld+json">' + json.dumps(record) + '</script>'

    index = VITA_PAGE + listing("https://other.test/jobs/100") + listing(url)
    state, jobs = check(VITA, index, response(listing(url)))
    assert state == "ok" and [job["job_url"] for job in jobs] == [url]
    assert check(VITA, index, response(listing(url + "-other"))) == ("unsupported", [])
    duplicate = f'<a href="{url}">Developer</a><a href="{url}/">Hired</a>'
    assert check(VITA, index + duplicate, response("")) == ("unsupported", [])
