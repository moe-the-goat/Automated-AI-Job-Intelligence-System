from pipeline.core_match import classify_posting_location


def test_global_employer_location_requires_agreement_and_no_restrictions():
    row = dict(source="ats_sample", location="Home Based - Americas; Home Based - APAC; Home based - EMEA")
    body = "Location: This is a Globally remote role\nBuild Linux tools."
    def eligible(job, posting):
        return classify_posting_location(job, posting)[0] == "eligible"
    assert eligible(row, body)
    assert not eligible(dict(row, source="jobicy"), body)
    assert not eligible(dict(row, location="Home Based - APAC"), body)
    assert not eligible(row, body + " Residents only.")
    assert not eligible(row, body + " You must be based in Germany.")
    assert not eligible(row, "We are a globally remote company.")
