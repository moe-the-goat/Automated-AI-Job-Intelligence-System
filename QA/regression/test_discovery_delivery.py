"""End-to-end offline test using real trial selection and real email rendering."""
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

from QA.benchmark_learning import Replay, encode
from QA.regression.test_worker_shortlist_reliability import run_worker_with_model_outage, VERDICT, BODY, CV
from pipeline.search_learning import Learning
from pipeline.discovery import key

URL = "https://www.indeed.com/viewjob?jk=personal"


def simulate(count, enabled, minimum=0, rejected=False):
    search = dict(id=12,origin="auto",sites=["indeed"],location="Nablus",is_remote=False,
                  search_term="Software Engineer",hours_old=72,results_wanted=30)
    owner = dict(user_id="test",cv_text=CV,search_queries=[search],learning_revision="rev",
                 learning_changed_at="now",learning_window_days=30,search_learning_enabled=enabled)
    learner = Learning(owner)
    q = next(iter(learner.options))
    history = []
    for i in range(10):
        vacancy, firm = key(learner.scope,i),key(learner.scope,i+20)
        signals = dict(scope=learner.scope,hits=[[vacancy,firm,q]],queries={q:[30,0,0]},
                       titles=[["backend engineer",vacancy,firm]])
        history.append(dict(run_id=i+10,user_id="test",revision="rev",signals=signals))
    db = Replay(owner,history)
    db.tables["feedback"] = encode([])
    db.calls = db.received = db.sent = 0
    board = Mock(return_value=pd.DataFrame([dict(site="indeed",title="Backend Engineer Personal",
        company="Another employer",location="Nablus",is_remote=False,job_url=URL,
        date_posted=pd.Timestamp.now(tz="UTC"),description=(BODY+" ")*24)]))
    def verdict(prompt, *args, **kw):
        if rejected and "Backend Engineer Personal" in prompt:
            return json.dumps(dict(VERDICT,is_valid=False,tech_fit=0,experience_fit=0))
        return json.dumps(VERDICT)
    with patch.dict("sys.modules",{"jobspy":SimpleNamespace(scrape_jobs=board)}), patch(
            "socket.socket.connect",side_effect=AssertionError("Offline only")) as connect:
        config,_,_ = run_worker_with_model_outage(verdict,count=count,learning=enabled,
            minimum=minimum,top_n=30,template=search,db=db,primary_ok=True,
            persisted=min(60,count+int(enabled and not rejected)))
        connect.assert_not_called()
    assert board.call_count == int(enabled)
    return config,db


def test_actual_trial_is_scored_saved_and_delivered_in_same_run():
    config,db = simulate(7,True)
    approved = config["_persist_job_results"].call_args.args[3]
    assert URL in approved.job_url.tolist()
    assert URL in str(config["send_email_transport"].call_args)
    assert config["_finalize_run"].call_args.kwargs["status"]=="success"
    trial = json.loads(db.response)[0]["signals"]["trial"]
    assert trial["approved"]==trial["digest"]==trial["evaluated"]==1
    high,db = simulate(7,True,minimum=100)
    high["send_email_transport"].assert_not_called()
    trial = json.loads(db.response)[0]["signals"]["trial"]
    assert trial["approved"]==1 and trial["digest"]==0
    rejected,db = simulate(7,True,rejected=True)
    assert rejected["_finalize_run"].call_args.kwargs["status"]=="success"
    rejected["send_email_transport"].assert_called_once()
    assert json.loads(db.response)[0]["signals"]["trial"]["approved"]==0
    assert URL not in rejected["_persist_job_results"].call_args.args[3].job_url.tolist()
    assert URL not in str(rejected["send_email_transport"].call_args)


def test_full_shortlist_does_not_expand_review_allocation():
    for enabled in (False,True):
        config,_ = simulate(65,enabled)
        assert list(map(len,config["provider_inputs"])) == [35,25]
        assert config["_finalize_run"].call_args.kwargs["status"]=="success"
