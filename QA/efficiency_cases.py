"""Deterministic paired job-review fixtures. Run python -m QA.efficiency_cases.

The first 12 reproduce the original diagnostic. The other 288 cross 24 role
profiles with 12 conditions, six positive and six negative per profile.
Labels describe confirmation, not a distinction between leads and exclusions.
These are correlated counterfactuals, not independent samples of real jobs.
"""
from collections import Counter

from QA.quality_benchmark import CASES, CV, DUTY
from pipeline.core_shortlist import shortlist_metadata
from pipeline.region_weighting import PATH_LABELS


# Path, role, required stack, task, completed candidate work, absent tool.
_ROLES = (
    ("backend", "Junior Backend Engineer", "Python and FastAPI",
     "build booking APIs", "Built a reservation API", "Kubernetes"),
    ("frontend", "Graduate Frontend Developer", "TypeScript and React",
     "develop accessible forms", "Developed a keyboard-accessible registration form", "Vue"),
    ("mobile", "Junior Android Developer", "Kotlin and Android",
     "build offline maps", "Created an offline trail map", "Flutter"),
    ("data_engineering", "Junior Data Engineer", "Airflow and SQL",
     "maintain warehouse loads", "Implemented daily warehouse imports", "Kafka"),
    ("devops", "Junior DevOps Engineer", "Terraform and AWS",
     "deploy repeatable test environments", "Deployed disposable staging environments", "Azure"),
    ("qa", "QA Automation Engineer", "Playwright and TypeScript",
     "test checkout flows", "Automated browser tests for cart updates", "Selenium"),
    ("ai_ml", "Graduate Machine Learning Engineer", "PyTorch and Python",
     "train image classifiers", "Trained a recyclable waste classifier", "TensorFlow"),
    ("fullstack", "Junior Full Stack Developer", "Vue and Laravel",
     "build inventory portals", "Delivered a stock management portal", "React"),
    ("embedded", "Junior Firmware Engineer", "C++ and firmware",
     "implement sensor drivers", "Programmed temperature sensor drivers", "Verilog"),
    ("backend", "Associate Backend Developer", "Java and Spring Boot",
     "maintain transaction services", "Built a transaction reconciliation service", "Redis"),
    ("data_analysis", "Junior Data Analyst", "SQL and Tableau",
     "create retention dashboards", "Created cohort retention dashboards", "Power BI"),
    ("mobile", "Junior iOS Developer", "Swift and SwiftUI",
     "develop native scheduling screens", "Shipped a native calendar view", "React Native"),
    ("devops", "Site Reliability Engineer I", "Prometheus and Grafana",
     "implement availability alerts", "Implemented service uptime alerts", "Ansible"),
    ("backend", "Junior Backend Engineer", "Ruby and PostgreSQL",
     "build subscription services", "Maintained a subscription billing service", "Elasticsearch"),
    ("frontend", "Frontend Engineer I", "Angular and TypeScript",
     "develop reusable charts", "Designed a reusable chart library", "NextJS"),
    ("data_science", "Graduate Data Scientist", "pandas and scikit-learn",
     "train demand forecasts", "Trained a demand forecasting model", "Spark"),
    ("qa", "Software Test Engineer", "Java and JUnit",
     "test payment integrations", "Wrote regression tests for payment adapters", "Python"),
    ("security", "Junior Security Engineer", "Python and Linux",
     "develop audit log reports", "Automated audit log analysis", "Azure"),
    ("ai_ml", "Junior AI Engineer", "LangChain and FAISS",
     "implement document search", "Implemented semantic document retrieval", "Kubernetes"),
    ("fullstack", "Graduate Full Stack Developer", "React and Node.js",
     "develop messaging tools", "Built a chat application", "GraphQL"),
    ("data_engineering", "Data Engineer I", "dbt and Snowflake",
     "maintain reporting models", "Created reporting tables and validation checks", "Airflow"),
    ("mobile", "Junior Mobile Developer", "Flutter and SQLite",
     "build offline expense trackers", "Developed an offline budgeting app", "Swift"),
    ("backend", "Backend Engineer I", "C# and .NET",
     "integrate shipping providers", "Integrated a parcel tracking service", "Docker"),
    ("devops", "Junior Platform Engineer", "Docker and Kubernetes",
     "deploy containerized services", "Deployed containerized web applications", "Terraform"),
)


def _conditions(i, stack, extra):
    local = ("Nablus", "Ramallah", "Hebron", "Palestine")[i % 4]
    abroad = ("Berlin", "London", "Amsterdam", "Dublin")[i % 4]
    sponsor = ("Visa sponsorship available.", "We can sponsor visas for eligible candidates.",
               "Visa sponsorship provided.")[i % 3]
    exception = ("1–2 years of professional experience; recent graduates with projects are welcome.",
                 "2 years of experience or recent graduates with relevant projects may apply.",
                 "1 year of professional experience; fresh graduates are also eligible.")[i % 3]
    optional = ("Preferred qualifications", "Nice-to-have skills", "Useful experience if you have it")[i % 3]
    years = ("Minimum 3 years of professional experience required.", "Experience: 5+ years.",
             "At least two years of professional experience required.")[i % 3]
    unsupported = ("I have never used", "Our client requires", "I want to learn")[i % 3]
    # Only the final condition replaces the CV. Keep the rest of the evidence fixed.
    return (
        ("local", local, "Entry-level opportunity. Academic projects count.", True, None),
        ("minimum", local, years, False, None),
        ("world", "Remote", "Work from anywhere in the world.", True, None),
        ("restricted", "Remote", "We serve customers worldwide. You must live in Canada.", False, None),
        ("sponsor", abroad, sponsor, True, None),
        ("denied", abroad, "We cannot sponsor visas for this role.", False, None),
        ("graduate", local, exception, True, None),
        ("graduate-plus", local, f"{exception} You must know {extra}.", False, None),
        ("preferred", local, f"{optional}: Experience with {extra}.", True, None),
        ("required", local, f"Preferred qualifications: Teamwork.\nRequired skills:\nYou must know {extra}.", False, None),
        ("sponsored-project", abroad, f"{sponsor} {exception} {optional}: {extra}.", True, None),
        ("unsupported", local, "Show a completed project with the listed stack.", False,
         f"Recent graduate.\n{unsupported} {stack}.\nI edited product manuals."),
    )


def cases():
    """Yield id, posting, CV, description and independently assigned expected confirmation."""
    for index, (_, location, detail, expected) in enumerate(CASES):
        body = DUTY + " " + detail
        row = dict(company="Sample", title="Junior Backend Engineer", location=location,
                   type_fit=True, description_quality="source", job_url="https://example.org/jobs/1",
                   target_paths="Backend")
        row.update(shortlist_metadata(row, ["backend"], body))
        yield f"original-{index:02d}", row, CV, body, expected == "confirmed"

    # Every block of 24 covers all roles and conditions. Rotate role order
    # across blocks so a given role does not always land on the same account.
    for block in range(12):
        for offset in range(len(_ROLES)):
            i = (offset + block) % len(_ROLES)
            path, title, stack, task, project, extra = _ROLES[i]
            condition = (i + block) % 12
            group, location, clause, expected, override = _conditions(i, stack, extra)[condition]
            duty = f"You will {task} using {stack}."
            cv = override or f"Recent graduate.\nProjects\n{project} using {stack}."
            body = f"{duty}\n{clause}"
            number = 1 + block * len(_ROLES) + offset
            row = dict(company="Sample", title=title, location=location,
                       type_fit=True, description_quality="source", target_paths=PATH_LABELS[path],
                       job_url=f"https://example.org/postings/{number}")
            row.update(shortlist_metadata(row, [path], body))
            yield f"{group}-{i:02d}", row, cv, body, expected


def check():
    """Exercise optimistic local guardrails without consulting any provider."""
    from pipeline.core_ai import _score_posting
    fixtures = list(cases())
    assert len(fixtures) == len({x[0] for x in fixtures}) == 300
    # Two original remote cases have identical text but different hiring regions.
    assert len({(x[1]["location"], x[3]) for x in fixtures}) == 300
    assert fixtures == list(cases())
    assert Counter(x[-1] for x in fixtures) == {True: 149, False: 151}
    errors = []
    for cid, row, cv, body, expected in fixtures:
        reply = dict(is_valid=True, tech_fit=98, experience_fit=85, suspicious=False, scam=False)
        result = _score_posting(row, reply, cv, body, "entry")
        if result["is_valid"] != expected:
            errors.append((cid, result["blockers"]))
    if errors:
        raise AssertionError((len(errors), errors[:15]))
    print("300 distinct synthetic postings. 149 positive and 151 negative controls passed.")


if __name__ == "__main__":
    check()
