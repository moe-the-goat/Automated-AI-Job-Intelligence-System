"""Recheck full sentences before using bounded, literal evidence."""
from pipeline.core_match import assess_match


TAIL = " with a distributed team across multiple products and a deployment process that includes automated integration checks and performance monitoring"
CV = "Built Python and SQL services" + TAIL
ROLE = "You will build Python and SQL services" + TAIL


def check(cv=CV, role=ROLE, **values):
    verdict = dict(is_valid=True, suspicious=False, scam=False, tech_fit=85, experience_fit=80)
    verdict.update(values)
    return assess_match(dict(title="Junior Developer", location="Ramallah",
                             job_url="https://example.org/jobs/32"), verdict, cv, role, "entry")


def test_second_look_recovers_literal_work_and_keeps_the_original_score():
    result = check()
    assert result["is_valid"] and result["match_percentage"] == 83
    for quote, source in zip(result["match_note"].split("“")[1:], (CV, ROLE)):
        excerpt = quote.split("”")[0]
        assert excerpt in source and 8 <= len(excerpt) <= 170


def test_second_look_cannot_hide_restrictions_or_replace_an_unrelated_verdict():
    for row in (check(cv=CV + " but never used SQL"), check(role=ROLE + " or Java"),
                check(role="Preferred skills: " + ROLE), check(cv=CV.replace("Built", "Learning")),
                check(cv_evidence="Built programs in Rust"), check(is_valid=False),
                check(experience_fit=54), check(role=ROLE + ". Security certification required.",
                                               gap_evidence="Security certification required")):
        assert not row["is_valid"]
