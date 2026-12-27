"""Offline cross-repo rehearsal. Run python -X utf8 -m QA.analysis.rehearsal."""
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import Popen, PIPE
from threading import Barrier, Lock
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import pandas as pd

from pipeline import search_learning as learn
from QA.regression.test_search_learning import job


APP = Path(__file__).resolve().parents[3] / "job-alerts-app"


class Database:
    """One local PGlite process with serialized SQL transactions over stdio."""
    def __init__(self, process):
        self.process, self.lock, self.calls = process, Lock(), 0

    def sql(self, statement, *args, owner=None):
        with self.lock:
            self.calls += 1
            print(json.dumps([statement,args,owner]),file=self.process.stdin,flush=True)
            response = json.loads(self.process.stdout.readline())
        if "error" in response:
            raise RuntimeError(response["error"])
        return response["rows"]

    def table(self, name):
        return Query(self,name)


class Query:
    """Translate the worker's small query surface to SQL on synthetic tables."""
    def __init__(self, db, name):
        assert name in ("search_learning_runs","preferences","feedback","job_results","learning_seed_candidates")
        self.db, self.name = db,name
        self.args, self.conditions, self.sort, self.cap = [], [], "", ""

    def select(self, fields):
        self.fields = fields.replace("trial:signals->trial","signals->'trial' as trial")
        return self

    def where(self, field, operator, value):
        self.args.append(value)
        self.conditions.append(f"{field}{operator}${len(self.args)}")
        return self

    def eq(self, k, v):
        return self.where(k,"=",v)

    def gte(self, k, v):
        return self.where(k,">=",v)

    def order(self, field, desc):
        self.sort = " order by "+field+(" desc" if desc else "")
        return self

    def limit(self, n):
        self.cap = f" limit {int(n)}"
        return self

    def insert(self, rows):
        self.rows = rows if isinstance(rows,list) else [rows]
        return self

    def execute(self):
        if hasattr(self,"rows"):
            fields = ",".join(self.rows[0])
            result = self.db.sql(f"insert into {self.name} ({fields}) select {fields} "
                f"from jsonb_populate_recordset(null::{self.name},$1) returning *",json.dumps(self.rows))
        else:
            result = self.db.sql(f"select {self.fields} from {self.name} where "
                                 +" and ".join(self.conditions)+self.sort+self.cap,*self.args)
        return SimpleNamespace(data=result)


CASES = [
    ("backend","Backend Engineer","Python"),("mobile","Android Developer","Kotlin"),
    ("embedded","Firmware Engineer","FPGA"),("qa","QA Engineer","Playwright"),
    ("data_analysis","Data Analyst","Excel"),("ai_ml","Machine Learning Engineer","OpenCV"),
    ("frontend","Frontend Developer","React"),("devops","Cloud Engineer","Kubernetes"),
    ("game","Game Developer","Unity"),
]


def example_work(skill):
    return {"Unity":"games","Excel":"spreadsheets","FPGA":"circuits"}.get(skill,"services")


def profile(db, i):
    path,title,skill = CASES[i]
    level = ("entry","mid","senior")[i%3]
    hours = (1,24,48,168)[i%4]
    uid, email = str(uuid4()),f"owner{i}@example.invalid"
    work = example_work(skill)
    cv = f"Built and tested {skill} {work} for {title} projects."
    db.sql("insert into auth.users values($1)",uid)
    db.sql("update profiles set cv_text=$1 where user_id=$2",cv,uid,owner=uid)
    db.sql("""insert into preferences(user_id,notification_email,frequency_hours,paths,experience_level)
              values($1,$2,$3,array[$4],$5)""",uid,email,hours,path,level,owner=uid)
    db.sql("update preferences set preference_note=$1 where user_id=$2",f"Manual instruction {i}",uid,owner=uid)
    q = db.sql("""insert into search_queries(user_id,search_term,origin,is_remote,location,hours_old,sites)
                  values($1,'Software Developer','auto',false,'Ramallah',72,'["indeed"]') returning *""",
               uid,owner=uid)[0]
    prefs = db.sql("select * from preferences",owner=uid)
    assert len(prefs)==1 and prefs[0]["user_id"]==uid
    db.sql("""insert into feedback(user_id,job_url,company,title,feedback_type)
              values($1,$2,'Blocked',$3,'block_company')""",uid,f"https://example.org/{i}",title,owner=uid)
    return dict(prefs[0],cv_text=cv,search_queries=[q])


def begin(db, uid, status="success"):
    return db.sql("insert into runs(user_id,status) values($1,$2) returning id",uid,status)[0]["id"]


def turn(db, i, user, n, barrier=None):
    from multi_user_runner import _prepare_candidates
    if barrier:
        barrier.wait(timeout=30)
    path,title,skill = CASES[i]
    user = dict(user,_learning_sources={})
    uid = user["user_id"]
    run = begin(db,uid)
    search = user["search_queries"][0]
    learn.capture(user,search,"indeed",pd.DataFrame([{"job_url":f"https://example.org/no/{run}"}]))
    url = f"https://example.org/{i}/{run}"
    work = example_work(skill)
    body = f"Build and maintain {skill} {work} and engineering systems with our team in Ramallah. "*6
    baseline = pd.DataFrame([job(run,title=title,posting_key=url,job_url=url,
                                 path_matches=(path,),description=body)])
    offered = []
    def board(**opts):
        term = opts["search_term"]
        assert title.lower() in term and opts["results_wanted"]<=5
        offered.append(term)
        return pd.DataFrame([dict(title=title,company=c,description=body,site="indeed",
            job_url=f"https://www.indeed.com/viewjob?jk={run}{j}",location="Ramallah, Palestine",
            is_remote=False,date_posted=pd.Timestamp.now(tz="UTC"))
            for j,c in enumerate(["Blocked",f"New {i}"])])
    tracker = Mock()
    tracker.is_seen.return_value = tracker.is_repost.return_value = False
    merged, prior = learn.expand(db,user,run,baseline,pd.DataFrame(),tracker,_prepare_candidates,board=board)
    assert prior is not None and len(offered)<=1 and "Blocked" not in merged.company.tolist(),(i,n,offered)
    assert len(prior.history)==min(n,{1:30,24:29,48:14,168:12}[user["frequency_hours"]]),(i,n,len(prior.history))
    if n<=10:
        assert bool(offered)==(n==10),(i,n,offered)
    merged = merged.assign(posting_key=merged.job_url,verdict_received=True)
    scored = learn.limit_new(merged,prior)
    # A productive market deteriorates for user zero, then recovers.
    reject = i%2 or (i==0 and 60<=n<90)
    approved = scored.iloc[:1] if reject else scored
    ranked, session = learn.prepare(db,user,scored,approved,prior=prior)
    assert session is not None and len(session.signals["hits"])==1,(i,n)
    learn.complete(session,db,run,scored,ranked,ranked)
    trial = session.signals.get("trial",{})
    assert bool(trial)==bool(offered) and (not trial or trial["evaluated"]==1),(i,n,trial)
    return dict(n=n,**trial)


def simulate(db, users, days):
    turns = [[] for _ in users]
    import psutil
    workers = [psutil.Process(),psutil.Process(db.process.pid)]
    def memory():
        return [round(w.memory_info().rss/2**20,1) for w in workers]
    before = memory()
    batches = []
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=9) as pool:
        for day in range(days):
            if day:
                db.sql("update search_learning_runs set created_at=created_at-interval '1 day'")
            due = [i for i,u in enumerate(users) if day*24%u["frequency_hours"]==0]
            gate = Barrier(9) if len(due)==9 else None
            batch = perf_counter()
            pending = {i:pool.submit(turn,db,i,users[i],len(turns[i]),gate) for i in due}
            for i,task in pending.items():
                turns[i].append(task.result())
            if gate:
                batches.append(perf_counter()-batch)
            # Debug hourly schedules are subject to the two-per-day cap.
            for i in due:
                if users[i]["frequency_hours"]==1:
                    turns[i].append(turn(db,i,users[i],len(turns[i])))
    for i,history in enumerate(turns):
        trials = [t for t in history if "term" in t]
        print(i,len(history),len(trials),sum(t["evaluated"] for t in trials),
              sum(t["mode"]=="retained" for t in trials),flush=True)
        assert trials and trials[0]["n"]==10
        assert all(t["evaluated"]==1 for t in trials)
        if i==0:
            assert any(t["mode"]=="retained" and t["n"]<60 for t in trials)
            assert any(t["mode"]=="retained" and t["approved"] and t["n"]>90 for t in trials)
            assert all(t["approved"]==int(not 60<=t["n"]<90) for t in trials)
        elif not i%2:
            assert all(t["approved"]==1 for t in trials) and any(t["mode"]=="retained" for t in trials)
        for term in set(t["term"] for t in trials):
            attempts = [t for t in trials if t["term"]==term]
            if i==0:
                misses = [t["n"] for t in attempts if not t["approved"]]
                assert len(misses)>=2 and misses[1]-misses[0]<=3
                for miss in misses[1:]:
                    assert not any(miss<t["n"]<=miss+10 for t in attempts)
            if i%2:
                assert all(t["approved"]==0 and t["mode"]!="retained" for t in attempts)
                measured = [t["n"] for t in attempts if t["evaluated"] or not t["added"]]
                if len(measured)>=3:
                    assert measured[2]-measured[1]>10,(i,measured)
        visible = db.sql("select user_id,healthy from search_learning_runs",owner=users[i]["user_id"])
        assert visible and all(r["user_id"]==users[i]["user_id"] and r["healthy"] for r in visible)
    print("Elapsed",round(perf_counter()-start,2),"requests",db.calls)
    print("Nine-user batches",len(batches),"median/max",round(sorted(batches)[len(batches)//2],3),
          round(max(batches),3),"RSS MiB before/after",before,memory(),
          "peak",[round(getattr(w.memory_info(),"peak_wset",0)/2**20,1) for w in workers])
    return turns

def delivery(db, user, i, *, mail_ok=True, fail_write=False):
    import multi_user_runner as runner
    from QA.regression.test_worker_shortlist_reliability import run_worker_with_model_outage, VERDICT
    uid = user["user_id"]
    run = begin(db,uid,"running")
    _,title,skill = CASES[i]
    work = example_work(skill)
    body = f"Build and maintain {skill} {work} and engineering systems with our team in Ramallah. "*6
    url = f"https://www.indeed.com/viewjob?jk=owner{i}run{run}"
    listing = dict(title=title,company=f"Employer {i}",description=body,site="indeed",
                   job_url=url,location="Ramallah, Palestine",date_posted=pd.Timestamp.now(tz="UTC"),
                   is_remote=False)
    template = user["search_queries"][0]
    def collect(profile,cache):
        # The saved query returned unrelated postings. A public feed supplies the ordinary one.
        learn.capture(profile,template,"indeed",pd.DataFrame([{"job_url":f"https://example.org/no/{run}"}]))
        return pd.DataFrame([dict(listing,source="feed",company=f"Baseline {i}",site="",
            job_url=f"https://example.org/owner{i}/baseline",description_completeness="full")])

    def finish(client, rid, **kw):
        assert rid==run
        db.sql("update runs set status=$1,email_status=$2 where id=$3",
               kw["status"],kw.get("email_status"),rid)

    def persist_failure(*args):
        db.sql("select 1/0")

    board = Mock(return_value=pd.DataFrame([listing]))
    mail = Mock(return_value=(mail_ok,None if mail_ok else "simulated outage"))
    adapters = dict(_insert_run=Mock(return_value=run),_finalize_run=finish,_scrape_for_user=collect,
                    _persist_job_results=runner._persist_job_results if not fail_write else persist_failure,
                    send_email_transport=mail)
    def verdict(prompt,*args,**kwargs):
        assert user["preference_note"] in prompt
        return json.dumps(dict(VERDICT,role_evidence=f"maintain {skill} {work}",
                               cv_evidence=f"tested {skill} {work}"))
    with patch.dict("sys.modules",{"jobspy":SimpleNamespace(scrape_jobs=board)}):
        config,_,_ = run_worker_with_model_outage(verdict,db=db,template=template,
            primary_ok=True,profile=user,adapters=adapters)
    state = db.sql("select status,email_status from runs where id=$1",run,owner=uid)[0]
    saved = db.sql("select job_url from job_results where run_id=$1",run,owner=uid)
    learned = db.sql("select run_id from search_learning_runs where run_id=$1",run,owner=uid)
    if fail_write:
        assert not saved and not learned and not mail.called and state["status"]=="failed",state
        return
    assert state["status"]=="success" and mail.call_count==1,(i,state,saved)
    assert mail.call_args.args[0]==user["notification_email"]
    assert state["email_status"]==("sent" if mail_ok else "failed")
    assert bool(learned)==(mail_ok and user["search_learning_enabled"])
    assert board.call_count<=1 and (not board.called or user["search_learning_enabled"])
    if not i%2 and user["search_learning_enabled"]:
        assert board.called
    assert all(f"owner{i}" in row["job_url"] for row in saved)
    assert all(row["job_url"] in str(mail.call_args) for row in saved)
    assert any(r["job_url"]==url for r in saved)==board.called,(i,saved)
    assert saved and config["provider_inputs"][0]
    return [r["job_url"] for r in saved]

def controls(db,users):
    user = users[0]
    uid = user["user_id"]
    def change(expr):
        row = db.sql(f"update preferences set {expr} where user_id=$1 returning *",uid,owner=uid)[0]
        return dict(user,**row)

    def count(owner):
        return db.sql("select count(*) n from search_learning_runs",owner=owner)[0]["n"]

    count_before = count(uid)
    feedback = db.sql("select * from feedback",owner=uid)
    interrupted = begin(db,uid,"running")
    pending = learn.Learning(user)
    pending.observe(pd.DataFrame([job(99)]))
    pending.save(db,interrupted)
    assert count(uid)==count_before
    disabled = change("search_learning_enabled=false")
    ordinary = delivery(db,disabled,0)
    assert ordinary==["https://example.org/owner0/baseline"]
    assert count(uid)==count_before
    active = change("search_learning_enabled=true")
    db.sql("update runs set status='success' where id=$1",interrupted)
    pending.save(db,interrupted)
    assert count(uid)==count_before
    assert len(delivery(db,active,0))==2
    other = count(users[1]["user_id"])
    reset = change("learning_revision=gen_random_uuid()")
    assert reset["learning_revision"]!=user["learning_revision"] and count(uid)==0
    assert count(users[1]["user_id"])==other
    assert db.sql("select * from feedback",owner=uid)==feedback
    assert reset["preference_note"]==user["preference_note"]
    print("Switch, stale work, reset and feedback passed")

def historical_start(db):
    """Only synthetic accounts assigned the original revision may use old results."""
    user = profile(db,0)
    uid = user["user_id"]
    db.sql("""insert into learning_seed_owners(user_id,revision,cutoff)
              select user_id,learning_revision,learning_changed_at from preferences where user_id=$1""",uid)
    for i in range(3):
        run = db.sql("""insert into runs(user_id,status,ai_evaluated,started_at)
                        values($1,'success',1,now()-interval '5 days') returning id""",uid)[0]["id"]
        db.sql("""insert into job_results(user_id,run_id,title,company,job_url,ai_evaluated,is_valid,
                   match_percentage,tech_fit,experience_fit,logistics_fit,description_excerpt,location,ai_verdict)
                  values($1,$2,'Backend Engineer',$3,$4,true,true,85,90,85,100,
                         repeat('Build and maintain Python services. ',5),'Remote',
                         'The posting advertises worldwide remote work.')""",
               uid,run,f"Past {i}",f"https://example.org/past/{i}")
    assert len(delivery(db,user,0))==2
    history = db.sql("select signals from search_learning_runs where user_id=$1",uid)
    assert len(history)==1 and history[0]["signals"]["trial"]["mode"]=="historical"
    assert history[0]["signals"]["trial"]["approved"]==1
    db.sql("update preferences set learning_revision=gen_random_uuid() where user_id=$1",uid,owner=uid)
    assert not db.sql("select * from learning_seed_candidates where user_id=$1",uid)
    assert len(db.sql("select job_url from job_results",owner=uid))==5
    print("Historical trial delivered, reset isolated and previous results preserved",flush=True)


def main(db):
    historical_start(db)
    users = [profile(db,i) for i in range(9)]
    turns = simulate(db,users,90)
    print("Cycles",sum(map(len,turns)),"trials",sum("term" in t for history in turns for t in history))
    assert sum(map(len,turns))==836
    for i,user in enumerate(users):
        delivery(db,user,i)
    for i,user in enumerate(users):
        rows = db.sql("select user_id, job_url from job_results",owner=user["user_id"])
        assert rows and all(row["user_id"]==user["user_id"] and f"owner{i}" in row["job_url"] for row in rows)
    print("Delivery isolated",flush=True)
    delivery(db,users[0],0,mail_ok=False)
    with patch("multi_user_runner.logger.error") as failure:
        delivery(db,users[0],0,fail_write=True)
        assert "division by zero" in str(failure.call_args_list)
    controls(db,users)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    logging.disable(logging.INFO)
    adapter = Path(__file__).with_suffix(".mjs").read_text(encoding="utf8")
    with patch("socket.socket.connect",side_effect=AssertionError("Offline only")) as network, Popen(
            ["node","--input-type=module","-e",adapter],cwd=APP,stdin=PIPE,stdout=PIPE,
            text=True,encoding="utf8") as process:
        try:
            main(Database(process))
            network.assert_not_called()
        finally:
            process.stdin.close()
        assert process.wait(timeout=10)==0
