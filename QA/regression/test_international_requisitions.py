"""International openings require the employer's requisition and role-level evidence."""

from pipeline import core_ats, core_search
from pipeline.core_match import classify_posting_location


BODY = "Build Python tools to optimize routes, test algorithms and review production data models."
BENEFIT = "Relocation support, including visa sponsorship and allowance"


def test_wheely_requisitions_require_the_same_board_and_job_id():
    url = "https://boards.greenhouse.io/wheely/jobs/123?gh_jid=123"
    job = dict(title="Associate Data Scientist - Operations Research", location={"name": "Nicosia, Cyprus"},
               content=f"<p>{BODY}</p><p>{BENEFIT}</p>", absolute_url=url)
    invalid = [url.replace("jid=123", "jid=125"), url.replace("wheely", "other"),
               url + "&redirect=elsewhere", url.replace("io/", "io.example/")]
    rows = core_ats.parse_greenhouse_payload(
        {"jobs": [job] + [dict(job, absolute_url=link) for link in invalid]}, "Wheely")
    [opening] = core_search.board_openings("wheely", rows)
    assert opening["job_url"] == url
    assert classify_posting_location(opening)[0] == "international"
    assert not opening.get("is_remote")
    assert not core_search.board_openings("monzo", rows)


def test_relocation_benefit_is_not_a_question_condition_or_denial():
    row = dict(location="Nicosia, Cyprus")
    for statement in ("No " + BENEFIT, BENEFIT + "?", BENEFIT + " if approved",
                      BENEFIT + " for other offices", BENEFIT + "\nWe cannot sponsor visas."):
        assert classify_posting_location(row, BODY + "\n" + statement)[0] != "international"


def test_new_sponsoring_boards_do_not_bypass_eligibility():
    boards = {token: name for _, token, name in core_search.employer_boards()}
    for token, name in (("wafer", "Wafer"), ("plumerai", "Plumerai"), ("wheely", "Wheely")):
        assert boards[token] == name
    for token in ("plumerai", "wafer"):
        job = dict(title="Software Engineer", location="London", jobUrl=f"https://jobs.ashbyhq.com/{token}/abc",
                   descriptionPlain=BODY + " Visa sponsorship available.")
        rows = core_ats.parse_ashby_payload({"jobs": [
            job, dict(job, jobUrl=job["jobUrl"] + "1", descriptionPlain=BODY + " No sponsorship.")
        ]}, boards[token])
        [opening] = core_search.board_openings(token, rows)
        assert opening["job_url"] == job["jobUrl"]
        assert classify_posting_location(opening)[0] == "international"
