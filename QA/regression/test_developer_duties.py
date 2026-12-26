import pandas as pd

from pipeline.core_filter import apply_pipeline_filters
from pipeline.core_shortlist import candidate_path_matches


def test_generic_developer_requires_verified_software_work():
    body = ("Connect APIs, work with application data and build backend functionality.\n"
            "Review pull requests and maintain code using Git and database tests.\n") * 4
    base = dict(title="Junior Developer", location="Remote", company="Example",
                source="ats_example", description_completeness="full", description=body)
    cases = [base, dict(base, description_completeness="partial"),
             dict(base, source="search"), dict(base, description="Our clients build APIs. " * 22),
             dict(base, title="Junior Business Developer")]
    frame = pd.DataFrame([dict(row, job_url=f"https://example.org/jobs/{i}") for i, row in enumerate(cases)])
    result = apply_pipeline_filters(frame, preserve_postings=True)
    assert result.job_url.tolist() == ["https://example.org/jobs/0"]
    assert candidate_path_matches("Junior Developer", body, ["backend"]) == ("backend",)


def test_generic_roles_need_specific_implementation_duties():
    paths = ["backend", "frontend", "fullstack"]
    both = "Assist with frontend and backend development tasks"
    assert set(candidate_path_matches("Software Developer Intern", both, paths)) == set(paths)
    duties = "Build customer-specific integrations and configurations in Python and TypeScript"
    assert candidate_path_matches("Forward Deployed Engineer", duties, paths) == ("backend",)
    for sentence in ("Assist with frontend and backend hiring", "Connect API developers with customers",
                     "Build customer relationships in Python communities"):
        assert not candidate_path_matches("Junior Developer", sentence, paths)
