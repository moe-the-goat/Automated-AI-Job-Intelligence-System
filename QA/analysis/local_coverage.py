"""Audit missing workbook addresses offline or explicitly recheck public boards.

Run python -m QA.analysis.local_coverage [--check-boards] in the worker root.
Reports only employer names and aggregate counts. No profiles, model calls,
writes to project caches, credentials or delivery.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

import pandas as pd

from pipeline.core_ats import get_jobs_for_company
from pipeline.core_jobsps import employer_profiles
from pipeline.core_local_sources import LOCAL_COMPANY_FILES, load_local_companies
from pipeline.core_match import text
from pipeline.local_registry import BOARDS, DISCOVERY, HOSTED, WATCH
from pipeline.palestine_employers import DIRECT, MONITORS


def inventory():
    missing = {}
    for path in LOCAL_COMPANY_FILES:
        frame = pd.read_excel(path, usecols=lambda name: name.strip().lower() in {"company name", "jobs website"})
        frame.columns = frame.columns.str.lower().str.strip()
        for row in frame.to_dict("records"):
            name = text(row["company name"])
            if name and not text(row["jobs website"]):
                missing[name] = ("destination" if name in BOARDS else "hosted" if name in HOSTED
                                 else "discovery" if name in DISCOVERY
                                 else "unresolved")
    return missing


def check(spec):
    url, company = spec
    health = {}
    try:
        get_jobs_for_company(company, url, health=health)
    except Exception as exc:
        health.update(status="failed", error=type(exc).__name__)
    return {"company": company, **health}


def profile_rotation(companies):
    """Measure scheduled opportunities only. A slow board can still prevent a fetch."""
    reachable = set()
    first = set()
    days = 0
    for day in range(len(companies)):
        batch = employer_profiles(companies, day)
        if not batch:
            break
        first.add(next(iter(batch)))
        if set(batch) - reachable:
            days = day + 1
            reachable.update(batch)
    return {"scheduled": len(reachable), "first_slot": len(first), "days_to_cover": days}


def report(live=False):
    missing = inventory()
    result = {"missing_in_workbooks": len(missing), "routes": dict(Counter(missing.values())),
              "unresolved": sorted(n for n, status in missing.items() if status == "unresolved")}
    result["unresolved_on_watch"] = [n for n in result["unresolved"] if n in WATCH]
    companies = load_local_companies().to_dict("records")
    result["jobsps_rotation"] = profile_rotation(companies)
    if live:
        sites = {}
        for row in companies:
            url = text(row.get("jobs website"))
            if url in DIRECT or url in MONITORS:
                sites.setdefault(url, text(row["company name"]))
        with ThreadPoolExecutor(max_workers=3) as pool:
            checks = list(pool.map(check, sites.items()))
        result.update(checks=checks, outcomes=dict(Counter(r["status"] for r in checks)),
                      full_descriptions=sum(r.get("full", 0) for r in checks))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-boards", action="store_true", help="Read registered public boards over HTTPS")
    print(json.dumps(report(parser.parse_args().check_boards), ensure_ascii=False, indent=2))
