"""Historical titles may inform a bounded trial but cannot supply ranking history."""
from unittest.mock import Mock, patch

import pandas as pd

from QA.regression.test_discovery import SEARCH
from QA.regression.test_search_learning import USER
from QA.benchmark_learning import Replay, encode
from pipeline.search_learning import Learning, capture, expand
from multi_user_runner import _prepare_candidates


def prior(i, **changes):
    row = dict(user_id="owner",revision="rev",run_id=i+1,company=f"Team {i}",
               title="Backend Engineer",location="Remote",job_url=f"https://example.org/jobs/{i}",
               description_excerpt="Build Python applications and API services for our users. "*4,
               worldwide=True)
    return dict(row,**changes)


def attempt(rows, *, profile=None, history=None, reactions=None, search=SEARCH):
    user = dict(USER,search_queries=[search],_learning_sources={})
    user.update(profile or {})
    capture(user,search,"indeed",pd.DataFrame([dict(job_url="https://example.org/ordinary")]))
    db = Replay(user,history or [])
    db.tables.update(feedback=encode(reactions or []),learning_seed_candidates=encode(rows))
    db.calls = db.received = db.sent = 0
    original = pd.DataFrame([dict(job_url="https://example.org/ordinary")])
    board = Mock(return_value=pd.DataFrame())
    with patch("socket.socket.connect",side_effect=AssertionError("offline")) as network:
        result, session = expand(db,user,800,original,pd.DataFrame(),Mock(),_prepare_candidates,board=board)
        assert result is original and db.sent==0
        network.assert_not_called()
    assert board.call_count<=1
    return (board.call_args.kwargs["search_term"] if board.called else None), session


def test_historical_start_cannot_manufacture_channel_confidence():
    rows = [prior(i) for i in range(3)]
    term, session = attempt(rows)
    assert term in {"backend engineer","python backend engineer"}
    assert session.history==[] and session.signals["hits"]==[] and session.moves==0
    assert not attempt(rows[:2])[0]
    assert not attempt(rows,profile={"search_learning_enabled":False})[0]
    assert not attempt(rows,profile={"learning_revision":"reset"})[0]
    assert not attempt(rows,search=dict(SEARCH,origin="manual"))[0]
    assert not attempt(rows,search=dict(SEARCH,search_term="QA Engineer"))[0]
    for invalid in (dict(user_id="other"),dict(revision="other"),dict(run_id=1),
                    dict(company="Team 0"),dict(job_url=rows[0]["job_url"]+"?utm_source=other"),
                    dict(title="Senior Backend Engineer"),dict(title="Game Developer"),
                    dict(description_excerpt="Must have ten years of Rust."),dict(worldwide=False)):
        assert not attempt([*rows[:2],prior(2,**invalid)])[0],invalid
    for profile in (dict(cv_text="Never used Python."),dict(paths=["mobile"])):
        assert not attempt(rows,profile=profile)[0]
    for action in ("not_relevant","wrong_location","block_company"):
        reaction = dict(user_id="owner",job_url=rows[0]["job_url"],title="Backend Engineer",
                        company="Team 0",feedback_type=action)
        assert not attempt(rows,reactions=[reaction])[0]


def test_related_titles_need_shared_current_skill_and_fresh_negative_outcomes_win():
    rows = [prior(0,title="Software Engineering Intern",worldwide=False,remote_country="Palestine"),
            prior(1,title="Junior / Mid-level Python Developer"),
            prior(2,title="Data Scientist")]
    profile = dict(paths=["backend","data_science"],experience_level="entry")
    query = dict(SEARCH,search_term="Data Scientist")
    assert attempt(rows,profile=profile,search=query)[0]=="python data scientist"
    assert not attempt([dict(rows[0],remote_country="Canada"),*rows[1:]],profile=profile,search=query)[0]
    assert not attempt([dict(rows[0],description_excerpt="US citizens only. "+rows[0]["description_excerpt"]),
                        *rows[1:]],profile=profile,search=query)[0]
    learner = Learning(dict(USER,search_queries=[query]))
    q = next(iter(learner.options))
    hit = ["a"*24,"b"*24,"c"*24]
    log = dict(scope=learner.scope,hits=[hit],queries={q:[10,0,0]},
               trial=dict(query=q,term="python data scientist",added=1,evaluated=1,approved=0))
    history = [dict(run_id=8,user_id="owner",revision="rev",signals=log)]
    assert not attempt(rows,profile=profile,search=query,history=history)[0]
    log.pop("trial")
    log["queries"][q] = [10,0,3]
    assert not attempt(rows,profile=profile,search=query,history=history)[0]
    log["queries"][q] = [10,0,0]
    assert not attempt(rows,profile=profile,search=query,
                       history=[dict(history[0],run_id=i) for i in range(10)])[0]


def test_every_field_and_level_can_use_its_own_historical_evidence():
    from QA.regression.test_discovery import TITLES
    technical = dict(backend="Python",frontend="React",fullstack="TypeScript",mobile="Kotlin",
                     ai_ml="OpenCV",data_science="PyTorch",data_analysis="Excel spreadsheets",
                     data_engineering="Spark",devops="Kubernetes",qa="Playwright",
                     security="SIEM",embedded="FPGA",game="Unity games")
    for path,title in TITLES.items():
        skill = technical[path]
        for level,prefix in (("entry","Junior"),("mid","Mid-Level"),("senior","Senior")):
            rows = [prior(i,title=prefix+" "+title,description_excerpt=f"Build {skill} tools for customers. "*6)
                    for i in range(3)]
            profile = dict(paths=[path],experience_level=level,cv_text=f"Built {skill} tools.")
            assert attempt(rows,profile=profile)[0],(path,level)
