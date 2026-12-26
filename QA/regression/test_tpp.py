from unittest.mock import patch

from pipeline.international_careers import fetch_careers_jobs
from QA.regression.test_early_career_boards import response


def test_tpp_requires_live_booking_and_retains_academic_requirements():
    base = "https://tpp-careers.com/"
    path = "roles/graduate-software-developer/"
    title = "Graduate Software Developer"

    def page(slug, content):
        return response(f'<link rel="canonical" href="{base}{slug}"><main>{content}</main>')

    def fetch(option, policy):
        pages = [
            page("roles/", f'<a href="{base}{path}">{title}</a>'),
            page("aptitude-test/", f'<form action="/aptitude-test/"><select><option>{option}</option></select></form>'),
            page("faqs/", f'We have one office in Leeds and most of our roles are based here.'
                          f'<div class="panel-collapse">{policy}</div>'),
            page(path, f'<h1>{title}</h1><a href="/aptitude-test/">Apply Now</a>'
                       f'<div class="role-content">{"Develop and maintain clinical software. " * 12}'
                       '<div class="requirements-container">AAA at A Level</div></div>'),
        ]
        with patch("requests.get", side_effect=pages):
            return fetch_careers_jobs("tpp", "TPP")

    policy = "We can sponsor visa applications for the Skilled Worker visa"
    row, = fetch(title, policy)
    assert row["job_url"] == base + path and not row["is_remote"]
    assert "AAA at A Level" in row["description"] and policy in row["description"]
    assert not fetch("Summer internship", policy)
    assert not fetch(title, "We cannot sponsor visas.")
