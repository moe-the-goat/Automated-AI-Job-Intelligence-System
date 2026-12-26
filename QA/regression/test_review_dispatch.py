"""Offline dispatch tests. No provider or database credentials."""
from datetime import timedelta
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch
import pandas as pd

from pipeline import review_dispatch as d, review_work as w
from pipeline.run_mode import preview

ENV = {"REVIEW_DISPATCH": "managed", "WORKERS_AI_FREE_BACKUP": "true",
       "REVIEW_CF_PROFILES": '{"one":2}', "CLOUDFLARE_ACCOUNT_ID_2":"a"*32,
       "CLOUDFLARE_API_TOKEN_2":"synthetic"}
ANSWER = dict(is_valid=True, suspicious=False, tech_fit=90, experience_fit=85,
              role_evidence="Python services", cv_evidence="Python intern", gap_evidence="",
              verdict="Supported by project work.")
PROMPT = "Python intern\nJOB:\nPython services"


class DB:
    def __init__(self):
        self.events = []
        self.cached = {}
        self.filters = {}
        self.limits = {}

    def rpc(self, name, body):
        self.events.append((name,body))
        result = self.limits.get(body.get("p_scope"), {"allowed":True}) if "reserve" in name else True
        return SimpleNamespace(execute=lambda:SimpleNamespace(data=result))

    def table(self, name):
        assert name == "review_decisions"
        self.filters = {}
        return self

    def select(self, *args):
        return self

    def eq(self,k,v):
        self.filters[k]=v
        return self

    gt = limit = select

    def upsert(self,row):
        self.cached[row["user_id"],row["fingerprint"]] = row
        return self

    def execute(self):
        key = self.filters.get("user_id"), self.filters.get("fingerprint")
        return SimpleNamespace(data=[self.cached[key]] if key in self.cached else [])


def reply(status=200, answer=ANSWER, finish="stop"):
    response=Mock(status_code=status, headers={})
    response.json.return_value=dict(usage=dict(prompt_tokens=300,completion_tokens=110),
        choices=[dict(finish_reason=finish,message=dict(content=json.dumps(answer)))])
    return response


def denied(call):
    try:
        call()
    except d.Deferred as exc:
        return exc
    raise AssertionError("expected a pending outcome")


def test_opt_in_preview_and_profile_isolation():
    with patch.dict("os.environ", ENV, clear=True):
        assert d.active() and d.approved_pair("one")
        assert d.approved_pair("two") is None
        token=preview.set(True)
        try:
            assert not d.active()
        finally:
            preview.reset(token)
        with patch.dict("os.environ", {"REVIEW_CF_PROFILES": '{"one":4}'}):
            assert not d.approved_pair("one")


def test_all_four_slots_and_groq_shards_share_provider_limits():
    from multi_user_runner import _discover_keys, _shard_slice
    env = dict(ENV, REVIEW_CF_PROFILES=json.dumps({str(i): i for i in range(1, 5)}),
               GROQ_API_KEY="a", MULTI_GROQ_API_KEY="b", GROQ_API_KEY_2="c", GROQ_API_KEY_3="d")
    for i in range(1, 5):
        suffix = "" if i == 1 else f"_{i}"
        env["CLOUDFLARE_ACCOUNT_ID" + suffix] = str(i)*32
        env["CLOUDFLARE_API_TOKEN" + suffix] = f"token{i}"
    with patch.dict("os.environ", env, clear=True), patch.object(d.requests, "post", return_value=reply()) as send:
        keys = _discover_keys("GROQ_API_KEY", "MULTI_GROQ_API_KEY")
        for shard, expected in enumerate(("aca", "bdb")):
            router = d.Router(DB(), "unassigned", _shard_slice(keys, shard, 2))
            for j, key in enumerate(expected):
                router.review(PROMPT, j)
                assert send.call_args.kwargs["headers"]["Authorization"] == "Bearer " + key
        for i in range(1, 5):
            router = d.Router(DB(), str(i), "")
            assert router.review(PROMPT, i).provider == "Cloudflare"
            assert str(i)*32 in send.call_args.args[0]
            assert send.call_args.kwargs["headers"]["Authorization"] == f"Bearer token{i}"
            assert router.db.events[0][1]["p_scope"] == "workers"
        send.reset_mock()
        send.return_value = reply(429)
        router = d.Router(DB(), "4", "a,b")
        denied(lambda: router.review(PROMPT, "a"))
        denied(lambda: router.review(PROMPT, "b"))
        assert send.call_count == 2


def test_automatic_assignment_is_stable_and_respects_profile_overrides():
    env = dict(ENV, REVIEW_CF_PROFILES='{"*":"auto","skip":null,"pinned":3}')
    for i in range(1, 5):
        suffix = "" if i == 1 else f"_{i}"
        env["CLOUDFLARE_ACCOUNT_ID" + suffix] = str(i)*32
        env["CLOUDFLARE_API_TOKEN" + suffix] = f"token{i}"
    with patch.dict("os.environ", env, clear=True):
        assignments = [d.approved_pair(str(i)) for i in range(100)]
        assert len(set(assignments)) == 4
        assert not d.approved_pair(None) and not d.approved_pair("skip")
        assert d.approved_pair("pinned")[1] == "token3"
        with patch.dict("os.environ", CLOUDFLARE_API_TOKEN_4=""):
            for i, pair in enumerate(assignments):
                assert d.approved_pair(str(i)) == (None if pair[1] == "token4" else pair)
        for invalid in ('{"*":1}', '[]', '', 'bad'):
            with patch.dict("os.environ", REVIEW_CF_PROFILES=invalid):
                assert not d.approved_pair("unassigned")


def test_daily_backup_requires_assignment_and_live_mode():
    with patch.dict("os.environ", dict(ENV, REVIEW_DISPATCH=""), clear=True):
        def daily(uid="one", dry=False):
            return d.daily_backup(DB(), uid, "", "primary", dry_run=dry)
        assert daily("two") is None and daily(dry=True) is None
        for override in (dict(REVIEW_SHADOW="120b"), dict(REVIEW_DISPATCH="managed"),
                         dict(WORKERS_AI_FREE_BACKUP="false"), dict(CLOUDFLARE_API_TOKEN_2="")):
            with patch.dict("os.environ", override):
                assert daily() is None
        token = preview.set(True)
        try:
            assert daily() is None
        finally:
            preview.reset(token)


def test_daily_backup_preserves_gemini_discovery_and_fails_closed():
    from pipeline.evaluation_queue import evaluate_queue
    rows = pd.DataFrame([dict(number=i, path_fit=True, _no_known_gap=True,
                              has_location_evidence=True) for i in range(60)])
    for allowed in (True, False):
        db = DB()
        db.limits["workers"] = {"allowed": allowed}
        gemini = []
        with patch.dict("os.environ", dict(ENV, REVIEW_DISPATCH=""), clear=True), \
                patch("pipeline.evaluation_queue.primary_delay", return_value=0), \
                patch("pipeline.core_llm.call_llm_with_fallback",
                      side_effect=["success"]*14 + [RuntimeError("429")]*21), \
                patch.object(d.requests, "post", return_value=reply()) as send:
            backup = d.daily_backup(db, "one", "", "primary", dry_run=False)

            def evaluate(frame, provider, **keys):
                number = frame.number.iat[0]
                failed = False
                if provider == "gemini":
                    gemini.append(number)
                else:
                    try:
                        backup.review(PROMPT + " test@example.org", number)
                    except d.Deferred:
                        failed = True
                return frame.assign(evaluation_failed=failed, verdict_received=not failed)

            result = evaluate_queue(rows[:35], rows[35:], evaluate, Mock(), secondary_limit=25,
                                    groq_key="primary", cerebras_key="", gemini_key="secondary")
            assert gemini == list(range(35, 60) if allowed else range(14, 39))
            assert len(result) == (60 if allowed else 39)
            assert send.call_count == (21 if allowed else 0)
            assert "test@example.org" not in str(send.call_args_list)


def test_daily_spacing_rechecks_reservation_without_duplicate_inference():
    with patch.dict("os.environ", dict(ENV, REVIEW_DISPATCH=""), clear=True), \
            patch.object(d.time, "sleep") as sleep, patch.object(d.requests, "post", return_value=reply()) as send:
        for reason, delay in [("daily", 1), ("minute", 6), ("cooldown", 2), ("disabled", 1)]:
            db = DB()
            db.limits["workers"] = dict(reason=reason, wait=delay)
            denied(lambda: d.daily_backup(db, "one", "", "", dry_run=False).review(PROMPT, "job"))
            assert len(db.events) == 1
        assert not sleep.called and not send.called
        backup = d.daily_backup(DB(), "one", "", "", dry_run=False)
        responses = [d.Deferred(5, "minute"), "reservation"] * 13
        with patch.object(d, "reserve", side_effect=responses) as reserve_call:
            for i in range(12):
                assert backup.review(PROMPT, i).provider == "Cloudflare"
            denied(lambda: backup.review(PROMPT, 12))
            assert reserve_call.call_count == 25
            assert sleep.call_count == send.call_count == 12
            assert sum(call.args[0] for call in sleep.call_args_list) == 60


def test_quota_fallback_exact_cache_and_no_cross_profile_reuse():
    db=DB()
    db.limits["groq"]={"wait":3600,"reason":"daily"}
    with patch.dict("os.environ",ENV,clear=True), patch.object(d.requests,"post",return_value=reply()) as send:
        r=d.Router(db,"one","dummy")
        assert r.review(PROMPT,"a").provider=="Cloudflare"
        assert r.review(PROMPT,"a").provider=="Cloudflare" and r.hits==1
        r.review(PROMPT+" changed","a")
        r.review(PROMPT,"b")
        assert send.call_count==3
        assert send.call_args.kwargs["json"]["model"]=="@cf/openai/gpt-oss-120b"
        assert send.call_args.kwargs["allow_redirects"] is False
        assert denied(lambda:d.Router(db,"two","dummy").review(PROMPT,"a")).delay==3600
        assert send.call_count==3
        assert PROMPT not in str(db.events)
        assert db.events[-2][1]["p_units"]==d.units("workers",d.LARGE,300,110)


def test_indeterminate_20b_gets_120b_review_and_conflicts_stay_large():
    with patch.dict("os.environ",dict(ENV,REVIEW_20B_VALIDATED="true"),clear=True), patch.object(
            d.requests,"post",side_effect=[reply(answer=dict(ANSWER,tech_fit=60)),reply(),reply()]) as send:
        r=d.Router(DB(),"one","")
        r.review(PROMPT,"a")
        r.review(PROMPT+" visa sponsorship","b")
        assert [c.kwargs["json"]["model"].split("-")[-1] for c in send.call_args_list]==["20b","120b","120b"]


def test_rejection_is_never_overruled_by_fallback_and_refusal_is_not_retried():
    with patch.dict("os.environ",ENV,clear=True), patch.object(d.requests,"post",
            side_effect=[reply(answer=dict(ANSWER,is_valid=False)),reply(finish="content_filter")]) as send:
        r=d.Router(DB(),"one","test")
        assert not json.loads(r.review(PROMPT,"a"))["is_valid"]
        assert denied(lambda:r.review(PROMPT,"b")).reason=="refused"
        assert send.call_count==2


def test_unknown_usage_retained_and_retry_after_honored():
    db=DB()
    res=reply(429)
    res.headers={"retry-after":"50","x-ratelimit-remaining-requests":"0","x-ratelimit-reset-requests":"1m5s"}
    with patch.dict("os.environ",{},clear=True), patch.object(d.requests,"post",return_value=res):
        r=d.Router(db,"one","dummy")
        assert denied(lambda:r.review(PROMPT,"x")).delay>=65
        assert db.events[-1][1]["p_units"] is None and db.events[-1][1]["p_outcome"]=="quota"
    with patch.dict("os.environ",{},clear=True), patch.object(d.requests,"post",return_value=reply(answer={})):
        assert denied(lambda:d.Router(db,"one","dummy").review(PROMPT,"x"))
        assert db.events[-1][1]["p_outcome"]=="invalid" and not db.cached


def test_managed_round_robin_preserves_two_full_passes_for_nine_users():
    for n in (1,2,8,9):
        clock=[0]
        order=[]
        def turn(uid):
            primary=pd.DataFrame({"id":range(35)})
            reserve=pd.DataFrame({"id":range(35,60)})
            def evaluate(frame,**kwargs):
                order.append(uid)
                return frame.assign(evaluation_failed=False)
            router=SimpleNamespace(attempts=60,hits=0)
            result=yield from w.evaluate_turns(primary,reserve,evaluate,router,Mock(),lambda:None,Mock())
            assert list(result.id)==list(range(60))
        for _ in range(2):
            assert w.round_robin([turn(i) for i in range(n)],clock=lambda:clock[0])==0
        assert order==list(range(n))*120


def test_unanswered_call_pauses_without_delivery_and_lost_lease_cannot_send():
    frame=pd.DataFrame({"id":[1]})
    work=Mock()
    router=SimpleNamespace(wait=0)
    def evaluate(frame,**kw):
        router.wait=900
        return frame.assign(evaluation_failed=True)
    assert list(w.evaluate_turns(frame,frame.iloc[:0],evaluate,router,work,lambda:None,Mock()))==[]
    work.pause.assert_called_once_with(900)
    db=Mock()
    db.table.return_value.update.return_value.eq.return_value.eq.return_value.eq.return_value.eq.return_value.execute.return_value.data=[]
    job=w.Work(db,{"user_id":"a"},15)
    assert job.stale({"profile":job.profile,"captured":(d.now()-timedelta(days=2)).isoformat()})
    try:
        job.begin_delivery()
    except w.LostLease:
        assert not job.delivering
        return
    raise AssertionError("stale owner advanced delivery")


def test_live_runner_opt_in_reaches_real_scorer_only_once():
    from QA.regression.test_worker_shortlist_reliability import run_worker_with_model_outage, VERDICT
    with patch.dict("os.environ",ENV), patch.object(d.Router,"review",return_value=json.dumps(VERDICT)) as model:
        config,gemini,_=run_worker_with_model_outage(AssertionError(),count=1,persisted=1)
        assert model.call_count==1 and gemini==0
        config["_insert_run"].assert_called_once()
        config["_persist_job_results"].assert_called_once()
        config["send_email_transport"].assert_called_once()


def test_shadow_never_overrides_primary_or_becomes_a_fallback():
    env=dict(ENV,REVIEW_SHADOW="20b")
    with patch.dict("os.environ",env,clear=True), patch.object(d.requests,"post",
            side_effect=[reply(),reply(answer=dict(ANSWER,is_valid=False)),reply(429)]) as send:
        router=d.Router(DB(),"one","dummy")
        assert json.loads(router.review(PROMPT,"a"))["is_valid"]
        assert send.call_count==2 and send.call_args.kwargs["json"]["model"].endswith("20b")
        denied(lambda:router.review(PROMPT,"b"))
        assert send.call_count==3


def test_deferred_run_keeps_its_id_and_rechecks_account_state():
    import multi_user_runner as worker
    from QA.regression.test_worker_shortlist_reliability import ROW, BODY, CV, VERDICT
    uid="one"
    user=dict(user_id=uid,cv_text=CV,frequency_hours=24,notification_email="a@example.org")
    record=dict(ROW,description=BODY,description_quality="source",description_completeness="full",
                posting_key=ROW["job_url"],origin="global",path_fit=True,type_fit=True,
                _complete_source=True,cv_text="must never be stored")
    state=dict(primary=w.records(pd.DataFrame([record])),reserve=[],admitted={},
               stats=dict(scraped=1,filtered=1),captured=d.now().isoformat(),profile=w.identity(user))
    assert "cv_text" not in state["primary"][0]
    tracker=Mock()
    tracker.is_seen.return_value=False
    assert w.restore(state,tracker,{"sample"})[0].empty
    past=(d.now()-timedelta(hours=1)).isoformat()
    db=Mock()
    db.table.return_value.select.return_value.order.return_value.execute.return_value.data=[
        dict(user_id=uid,run_id=11,leased_until=past,retry_at=past,delivering=False)]
    due=w.pending_users(db,[user],lambda _: [user])
    assert len(due)==1 and due[0]["_resume_id"]==11
    config={n:Mock() for n in ("_insert_run","_runs_used_today","_set_next_run","_scrape_for_user",
                               "_finalize_run","_flush_llm_usage","create_feedback_token")}
    config.update(SupabaseJobTracker=Mock(return_value=tracker),
                  load_blocked_companies=Mock(return_value=set()),
                  _build_preferences_provider=Mock(return_value=(None,"digest")),
                  _persist_job_results=Mock(return_value=1),
                  send_email_transport=Mock(return_value=(True,None)))
    with patch.dict("os.environ",ENV), patch.multiple(worker,**config), patch.object(
            w.Work,"claim",return_value=state), patch.object(w.Work,"begin_delivery") as deliver, patch.object(
            d.Router,"review",return_value=json.dumps(VERDICT)):
        worker._run_for_user(due[0],db,worker._ApiCache(),dry_run=False)
        deliver.assert_called_once()
    for name in ("_insert_run","_runs_used_today","_set_next_run","_scrape_for_user"):
        config[name].assert_not_called()
    assert config["_persist_job_results"].call_args.args[1]==11
    config["send_email_transport"].assert_called_once()


def test_public_input_gate_and_private_embedding_guard():
    from pipeline.core_embedding import get_cv_embedding
    with patch.dict("os.environ",ENV,clear=True), patch("pipeline.core_embedding._read_cached_embedding",return_value=None):
        send=Mock()
        denied(lambda:d.public_call("public_text","gemini","public",send))
        send.assert_not_called()
        assert get_cv_embedding("synthetic profile","dummy") is None
        assert "anon@example.org" not in d.contact_free("ask anon@example.org")
