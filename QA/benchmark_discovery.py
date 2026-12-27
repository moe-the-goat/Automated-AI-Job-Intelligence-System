"""Time the complete adaptive path using only synthetic records and a fake board."""
import json
import logging
from pathlib import Path
import sys
from statistics import median
from time import perf_counter
import tracemalloc
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd

from QA.benchmark_learning import fixture, encode
from multi_user_runner import _prepare_candidates
from pipeline import search_learning as learning
from pipeline.core_llm_usage import get_tracker


def benchmark():
    user, db, candidates, matches = fixture(100, 30, 1800)
    search = dict(id=7, origin="auto", sites=["indeed"], search_term="Software Developer",
                  location="Ramallah", is_remote=False, hours_old=72, results_wanted=30)
    user.update(search_queries=[search],paths=["backend"],experience_level="entry")
    q = next(iter(learning.Learning(user).options))
    records = json.loads(db.tables["search_learning_runs"])
    for record in records:
        signals = record["signals"]
        signals["queries"] = {q:[30,0,0]}
        signals["titles"] = [[title,url,employer] for url,employer,_ in signals["hits"]
                             for title in ("backend engineer","python backend engineer")]
    db.tables.update(search_learning_runs=encode(records), feedback=encode([]))
    tracker = Mock()
    tracker.is_seen.return_value = tracker.is_repost.return_value = False
    baseline = pd.DataFrame([dict(job_url=f"https://example.org/original/{i}") for i in range(30)])
    response = pd.DataFrame([dict(title="Backend Engineer",site="indeed",company=f"Team {i}",
                                  job_url=f"https://www.indeed.com/viewjob?jk=abc{i}",is_remote=False,
                                  location="Ramallah, Palestine",date_posted=pd.Timestamp.now(tz="UTC"),
                                  description="Build Python services with PostgreSQL for our customers in Ramallah. "*15)
                             for i in range(5)])
    board = Mock(return_value=response)
    def trial():
        db.calls = db.sent = db.received = 0
        board.reset_mock()
        tracker.reset_mock()
        profile = dict(user,_learning_sources={})
        start = perf_counter()
        learning.capture(profile,search,"indeed",baseline)
        merged, prior = learning.expand(db,profile,100,candidates,pd.DataFrame(),tracker,
                                        _prepare_candidates,board=board)
        merged["posting_key"] = merged["job_url"]
        pool = learning.limit_new(merged,prior)
        # Simulate verdicts without invoking embedding or AI providers.
        scored = pd.concat([matches,pool.tail(3)]).assign(verdict_received=True)
        _, session = learning.prepare(db,profile,pool,matches,prior=prior)
        learning.complete(session,db,100,scored,scored,scored)
        elapsed = 1000*(perf_counter()-start)
        assert board.call_count==1 and session.signals["trial"]["approved"]==3
        assert db.calls==7
        assert len(json.dumps(session.signals).encode())<65536
        return elapsed

    for _ in range(3):
        trial()
    samples = sorted(trial() for _ in range(30))
    tracemalloc.start()
    trial()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert not get_tracker().snapshot_and_reset()
    print(dict(median_ms=round(median(samples),2),p95_ms=round(samples[28],2),
               peak_python_bytes=peak,requests=db.calls,sent=db.sent,received=db.received,
               model_calls=0,board_simulations_per_run=1))


if __name__=="__main__":
    logging.disable(logging.INFO)
    with patch("socket.socket.connect",side_effect=AssertionError("No network")) as connect:
        benchmark()
        connect.assert_not_called()
