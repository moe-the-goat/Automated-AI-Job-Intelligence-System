"""Offline learning benchmark. Run from the worker root with python QA/benchmark_learning.py."""
import gc
import json
import logging
import math
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter
import tracemalloc
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from pipeline import search_learning as learning
from pipeline.core_llm_usage import get_tracker


def encode(value):
    return json.dumps(value, separators=(",", ":")).encode()


class Replay:
    """Simulate one PostgREST response per request, including JSON decoding."""
    def __init__(self, user, history):
        self.tables = {
            "preferences": encode([{k: user[k] for k in ("user_id", *learning.FIELDS)}]),
            "search_learning_runs": encode(history),
        }

    def table(self, name):
        self.response = self.tables[name]
        return self

    def select(self, *args, **kwargs):
        if args and isinstance(args[0], str) and "trial:signals->trial" in args[0]:
            self.response = encode([dict(run_id=r["run_id"],user_id=r["user_id"],revision=r["revision"],
                                         healthy=r.get("healthy",True),trial=r["signals"].get("trial"))
                                    for r in json.loads(self.response)])
        return self

    eq = gte = order = limit = select

    def insert(self, row):
        self.response = encode([row])
        self.sent += len(encode(row))
        return self

    def execute(self):
        self.calls += 1
        self.received += len(self.response)
        return SimpleNamespace(data=json.loads(self.response))


def fixture(n, depth, length, owner=1):
    user = dict(user_id=str(UUID(int=owner)), learning_revision=str(UUID(int=owner+100)),
                search_learning_enabled=True, learning_changed_at="2026-01-01T00:00:00Z",
                learning_window_days=30, cv_text="Built Python APIs with PostgreSQL.\n"*20,
                _learning_sources={})
    body = "Develop Python and PostgreSQL services. " + "Maintain reliable systems for customers. "*160
    rows = []
    for i in range(n):
        url = f"https://example.org/jobs/{i}"
        rows.append(dict(job_url=url, posting_key=url, title="Backend Engineer",
                         company=f"Employer {i%21}", location="Ramallah, Palestine",
                         description=body[:length], origin="global", source="known" if i%2 else "new",
                         path_matches=("backend",), job_type="fulltime", hiring_route="local",
                         match_percentage=85, weighted_score=.88, similarity=.87, _early=False,
                         **dict.fromkeys(learning._FLAGS, True)))
    frame = pd.DataFrame(rows)
    session = learning.Learning(user)
    channel = session._channel(rows[1])
    history = []
    for turn in range(depth):
        hits = [[learning._hash(f"{turn}-{j}"),learning._hash(str(j%21)),channel]
                for j in range(min(n,100))]
        history.append(dict(run_id=turn+1, user_id=user["user_id"], revision=user["learning_revision"],
                            signals=dict(scope=session.scope, hits=hits)))
    return user, Replay(user,history), frame, frame.head(20)


def trial(fixture):
    user, db, candidates, matches = fixture
    user["_learning_sources"] = {}
    db.sent = db.received = db.calls = 0
    start = perf_counter()
    learning.capture(user, dict(id=1,origin="manual"),"indeed",candidates)
    ordered, session = learning.prepare(db,user,candidates,matches)
    assert session is not None
    session.save(db,100)
    elapsed = (perf_counter()-start)*1000
    assert db.calls == 3 and len(ordered) == len(matches)
    return elapsed, session.moves


def benchmark():
    print(platform.python_version(), platform.machine(), "pandas",pd.__version__)
    for n, depth, length in [(20,0,600),(100,10,1800),(500,30,5000)]:
        data = fixture(n,depth,length)
        for _ in range(3):
            trial(data)
        samples = [trial(data) for _ in range(30)]
        assert all(moves == (3 if depth>=10 else 0) for _,moves in samples)
        times = sorted(ms for ms,_ in samples)
        gc.collect()
        tracemalloc.start()
        trial(data)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        db = data[1]
        print(dict(rows=n,chars=length,history=depth,median_ms=round(median(times),2),
                   p95_ms=round(times[math.ceil(.95*len(times))-1],2), peak_python_bytes=peak,
                   requests=db.calls, sent=db.sent, received=db.received, swaps=samples[0][1]))
    batch = [fixture(100,30,1800,i) for i in range(1,10)]
    times = [sum(trial(data)[0] for data in batch) for _ in range(10)]
    print("9 sequential owners median ms",round(median(times),2))
    print("9 owners response bytes",sum(data[1].received for data in batch))
    sparse = fixture(500,30,1800)
    sparse[2].loc[20:, "description"] = "Maintain reliable systems for customers. "*44
    for _ in range(2):
        trial(sparse)
    times = sorted(trial(sparse)[0] for _ in range(30))
    print("500 rows, 20 eligible overlaps median/p95 ms",round(median(times),2),round(times[28],2))
    assert not get_tracker().snapshot_and_reset()
    print("No model or embedding usage recorded.")


if __name__ == "__main__":
    logging.disable(logging.INFO)
    with patch("socket.socket.connect",side_effect=AssertionError("Offline benchmark")) as connect:
        benchmark()
        connect.assert_not_called()
