import pandas as pd

from multi_user_runner import _prepare_candidates
from pipeline.specialist_tasks import unrelated_task
from QA.regression.test_quality_funnel import job


def test_specialist_tasks_use_domain_evidence_before_embedding():
    titles = ["Software Engineer, " + name + " (AI Task Creation)" for name in (
        "Quantum Computing", "Aerospace", "Embedded Systems", "Physics", "Bioinformatics",
        "Robotics and Manufacturing", "Electronic Design Automation", "Weather and Climate",
        "Medical Devices", "Chemistry and Materials Science", "Navigation and Positioning")]
    titles += ["Software Engineer, Backend (AI Task Creation)", "AI Engineer, Medical Devices"]
    frame = pd.DataFrame([dict(job(i, True), title=t) for i, t in enumerate(titles)])
    user = dict(paths=["ai_ml", "backend"], cv_text="Built an LLM agent in Python.")
    assert list(_prepare_candidates(frame, user, "entry").title) == titles[-2:]
    assert not unrelated_task(titles[0], "Developed models in Qiskit.", [])
    assert not unrelated_task(titles[2], "C software developer", ["embedded"])
    assert not unrelated_task(titles[1], "", ["ai_ml"])
