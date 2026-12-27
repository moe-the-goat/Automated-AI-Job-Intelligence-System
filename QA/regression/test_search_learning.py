"""Synthetic public-interface checks. No account reads, inference or delivery."""
from unittest.mock import MagicMock, patch

import pandas as pd
from pipeline.search_learning import Learning, prepare


def job(index, source="feed_a", **overrides):
    row = dict(company=f"Team {index}", title="Backend Python Engineer", source=source,
               posting_key=f"https://example.org/jobs/{index}", origin="global",
               description="Build Python APIs with PostgreSQL and maintain distributed services.",
               _complete_source=True, _current_window=True, path_fit=True, type_fit=True,
               has_location_evidence=True, _no_known_gap=True, hiring_route="local",
               _early=False, location="Ramallah, Palestine",
               path_matches=("backend",), job_type="fulltime",
               similarity=0.81, weighted_score=0.82)
    return {**row, **overrides}


USER = dict(user_id="owner", paths=["backend"], cv_text="Built Python APIs with PostgreSQL.",
            search_learning_enabled=True, learning_revision="rev", learning_changed_at="start")


def test_only_repeated_profile_specific_evidence_can_break_a_close_tie():
    frame = pd.DataFrame([job(101,"new"),job(102)])
    observations = []
    for n in range(10):
        learner = Learning(USER)
        ranked = learner.rank(frame, observations)
        assert ranked.equals(frame)
        learner.observe(pd.DataFrame([job(n)]))
        observations.append(learner.signals)
    learner = Learning(USER)
    ranked = learner.rank(frame, observations)
    assert ranked.posting_key.tolist() == list(reversed(frame.posting_key))
    assert ranked.sort_values("posting_key").reset_index(drop=True).equals(frame)
    assert learner.moves == 1
    assert Learning(USER).rank(frame, [observations[0]]*10).equals(frame)
    assert Learning(dict(USER, search_learning_enabled=False)).rank(frame, observations).equals(frame)
    assert Learning(dict(USER, user_id="other")).rank(frame, observations).equals(frame)


def test_worker_boundary_fallback_and_isolation():
    frame = pd.DataFrame([job(101,"new"),job(102)])
    db = MagicMock()
    for user in ({}, dict(USER, search_learning_enabled=False)):
        assert prepare(db, user, frame, frame) == (frame, None)
    db.table.assert_not_called()
    history = []
    for n in range(10):
        learner = Learning(USER)
        learner.observe(pd.DataFrame([job(n)]))
        history.append(dict(user_id="owner", revision="rev", run_id=n, signals=learner.signals))
    prefs, runs = MagicMock(), MagicMock()
    db.table.side_effect = {"preferences":prefs, "search_learning_runs":runs}.__getitem__
    prefs.select().eq().execute().data = [USER]
    result = runs.select().eq().eq().eq().gte().order().limit().execute.return_value
    result.data = history
    ordered, session = prepare(db, USER, frame, frame)
    assert ordered.company.tolist() == ["Team 102","Team 101"]
    session.save(db, 100)
    payload = runs.insert.call_args.args[0]
    assert payload["moves"] == 1 and payload["run_id"] == 100
    assert all(word not in str(payload) for word in ("Team", "Python", "https", "feed_a"))
    runs.insert.side_effect = RuntimeError("unavailable")
    session.save(db, 101)  # A write failure cannot fail delivery.
    protected = frame.assign(job_url=frame.posting_key)
    assert prepare(db, USER, protected, protected, reposts={protected.job_url.iloc[1]})[0] is protected
    for invalid in ([history[0]]*10, [*history[:-1],dict(history[-1],user_id="other")],
                    [*history[:-1],dict(history[-1],signals={})]):
        result.data = invalid
        assert prepare(db, USER, frame, frame)[0] is frame
    result.data = history
    prefs.select().eq().execute().data = [dict(USER,learning_changed_at="later")]
    assert prepare(db, USER, frame, frame)[1] is None
    prefs.select.side_effect = RuntimeError("offline")
    assert prepare(db, USER, frame, frame)[0] is frame
    with patch.dict("os.environ", DISABLE_SEARCH_LEARNING="1"):
        assert prepare(None, USER, frame, frame)[1] is None


def test_switch_does_not_invalidate_existing_managed_review_or_prompt_a_rescrape():
    from pipeline.review_work import identity
    profile = {k:v for k,v in USER.items() if k not in
               ("search_learning_enabled", "learning_revision", "learning_changed_at")}
    assert identity(profile) == identity(USER) == identity(dict(USER, search_learning_enabled=False))
    assert identity(dict(USER, cv_text="Android")) != identity(USER)
    original = dict(profile, search_queries=[{"search_term":"Android"}])
    enriched = dict(USER, search_queries=[{"search_term":"Android", "id":1, "origin":"auto"}])
    assert identity(original) == identity(enriched)


def test_moves_are_disjoint_and_cannot_cross_evidence_or_path_boundaries():
    history = []
    for n in range(10):
        session = Learning(USER)
        session.observe(pd.DataFrame([job(n)]))
        history.append(session.signals)
    for change in (dict(path_matches=("mobile",)),dict(similarity=.5),dict(weighted_score=float("nan")),
                   dict(_early=True),dict(_no_known_gap=False),dict(_current_window=False),
                   dict(has_location_evidence=False), dict(location="United States only"),
                   dict(job_type="internship"),dict(origin="local"),dict(suspicious=True)):
        frame = pd.DataFrame([job(50,"new"), job(51,**change)])
        assert Learning(USER).rank(frame,history).equals(frame)
    frame = pd.DataFrame([job(n,"new" if n%2==0 else "feed_a") for n in range(100,200)])
    actual = Learning(USER).rank(frame,history)
    assert actual.index.tolist() == [1,0,3,2,5,4,*range(6,100)]
    assert actual.sort_index().equals(frame)


def test_source_evidence_is_scoped_to_the_path_and_profile_across_disciplines():
    for path, skill, level in (("android","Kotlin","entry"),("hardware","Verilog","senior"),
                               ("ai_ml","PyTorch","mid"), ("vision","OpenCV","senior")):
        user = dict(USER, cv_text="Built products using " + skill, paths=[path], experience_level=level)
        fields = dict(description="Develop systems using " + skill, title=skill+" Engineer", path_matches=(path,))
        history = []
        for n in range(10):
            turn = Learning(user)
            turn.observe(pd.DataFrame([job(n,**fields)]))
            history.append(turn.signals)
        frame = pd.DataFrame([job(200,"new",**fields),job(201,**fields)])
        assert Learning(user).rank(frame, history).index.tolist() == [1,0]
        frame["path_matches"] = [("different",)]*2
        assert Learning(user).rank(frame, history) is frame
        unrelated = Learning(USER)
        unrelated.observe(frame)
        assert unrelated.signals["hits"] == []


def test_shared_feeds_cannot_earn_credit_for_a_saved_query_or_leak_its_terms():
    from pipeline.search_learning import capture
    user = dict(USER, _learning_sources={})
    row = job(1, source="", site="indeed", job_url="https://example.org/jobs/1")
    frame = pd.DataFrame([row])
    auto = dict(id=15, origin="auto", search_term="Private search")
    capture(user, auto, "indeed", frame)
    scoped = Learning(user)
    scoped.observe(frame)
    other = dict(USER, _learning_sources={})
    capture(other, dict(auto, origin="manual"), "indeed", frame)
    manual = Learning(other)
    manual.observe(frame)
    assert manual.signals != scoped.signals
    assert "Private" not in str(scoped.signals)
    capture(user, dict(auto, id=16), "indeed", frame)
    mixed = Learning(user)
    mixed.observe(frame)
    assert not mixed.signals["hits"]
    shared = frame.assign(source="shared")
    a, b = Learning(user), Learning(USER)
    a.observe(shared)
    b.observe(shared)
    assert a.signals == b.signals and a.signals["hits"]


def test_denials_and_appended_project_text_do_not_create_cv_evidence():
    cv = "No experience with Python.\n=== PUBLIC GITHUB PROJECTS ===\nBuilt PostgreSQL systems."
    learner = Learning(dict(USER, cv_text=cv))
    learner.observe(pd.DataFrame([job(9)]))
    assert not learner.signals["hits"]
