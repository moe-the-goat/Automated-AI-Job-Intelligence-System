"""Private per-owner query trials. No model, embeddings, saved-query edits or shared state."""
from collections import Counter, defaultdict
from hashlib import sha256
import re

from pipeline.core_match import posting_key, text
from pipeline.cv_evidence import skills

WARMUP = 10

# Only combinations of public occupational vocabulary may leave the worker.
# Neither free-form title substrings nor feedback, CV text or notes are sent.
_WORDS = set("""software developer development engineer engineering programmer analyst scientist
research researcher assistant specialist architect tester consultant administrator designer
backend frontend full stack mobile android ios app application applications web platform
data database analytics business intelligence bi power visualization applied machine learning
artificial deep natural language processing computer vision perception robotics nlp ai ml
generative system systems scientific algorithm algorithms automation quality assurance test qa
sdet testing reliability site infrastructure cloud devops sre security cyber cybersecurity
information network penetration operations embedded firmware hardware digital verification
iot fpga validation electronics design device kernel linux game gameplay graphics unity unreal
python java javascript typescript react native kotlin swift flutter angular node sql etl
distributed services api server client ui ux product integration support intern internship trainee
junior graduate senior lead staff principal associate entry level mid engineer go rust
performance tools simulation controls chip semiconductor blockchain database middleware
database warehouse pipelines observability model modeling training deployment mlops""".split())
_SPECIALTIES = set("""excel siem soc fpga unity unreal engine godot rtos vhdl microcontroller
    autocad solidworks android terraform kotlin llm linux embedded firmware verilog
    opencv pytorch tensorflow keras pandas spark kubernetes playwright selenium javascript
    typescript python react angular swift java docker sql azure aws kafka""".split())
_WORDS.update(_SPECIALTIES)
_EXTRA = re.compile(r"\b(?:"+"|".join(sorted(_SPECIALTIES))+r")\b",re.I)
_ROLES = set("""developer engineer programmer analyst scientist researcher assistant specialist
architect tester consultant administrator designer intern internship trainee sdet sre""".split())
_HIGH = {"senior","lead","principal","staff"}
_LOW = {"junior","intern","internship","trainee","graduate","entry"}


def competencies(value):
    return skills(value) | set(_EXTRA.findall(value.casefold()))


def variants(row, level):
    """Public title plus a recurring public job requirement, never a CV fragment."""
    title = phrase(row["title"], level)
    if not title:
        return
    yield title
    for skill in _EXTRA.findall(text(row.get("description"))[:3000].lower()):
        if skill not in title.split():
            alternative = phrase(skill+" "+title,level)
            if alternative and alternative != title:
                yield alternative
                break


def phrase(title, level):
    """Extract an occupational phrase. Unknown words bound it instead of becoming query text."""
    words = re.findall("[a-z]+", text(title).casefold()[:160])
    if (level != "senior" and _HIGH.intersection(words)
            or level != "entry" and _LOW.intersection(words)
            or level != "mid" and "mid" in words):
        return ""
    span = []
    for word in words:
        if word not in _WORDS:
            span.clear()
            continue
        span.append(word)
        if word in _ROLES and len(span) >= 2 and set(span[:-1]) - _HIGH - _LOW - {"mid","level"}:
            return " ".join(span[-6:])
    return ""


def key(scope, value):
    return sha256(f"{scope}:{value}".encode()).hexdigest()[:24]


def summarize(queries, capture, eligible):
    """Unique returns, overlaps with another search, exclusive eligible vacancies."""
    counts = Counter(url for urls in capture.values() for url in urls)
    return {q: [len(urls), sum(counts[u] > 1 for u in urls),
                sum(counts[u] == 1 and u in eligible for u in urls)]
            for q, urls in capture.items() if q in queries}


def preferences(rows, owner, level):
    weights, denied, seen = Counter(), set(), set()
    for row in rows:  # newest reaction per URL wins
        if row["user_id"] != owner:
            raise ValueError("Feedback scope mismatch")
        url = posting_key(row["job_url"])
        if not url or url in seen:
            continue
        seen.add(url)
        reaction = row["feedback_type"]
        if reaction in {"wrong_location","not_relevant","block_company"}:
            denied.add(url)
        term = phrase(row["title"], level)
        if term:
            weights[term] += {"applied":3,"bookmarked":1,"not_relevant":-2}.get(reaction,0)
    return weights, denied


def _market(option):
    search, site = option
    return (site,search.get("location"),search.get("is_remote"),search.get("job_type"),
            search.get("country_indeed"),search.get("hours_old"))


def term_paths(term):
    from pipeline.region_weighting import PATH_LABELS, matches_career_path
    return {path for path in PATH_LABELS if matches_career_path(term, [path])}


def available_template(search, site, q, available):
    return (search.get("origin")=="auto" and site in {"indeed","linkedin"}
            and (available is None or bool(available.get(q))))


def plan(history, options, weights, level, *, available=None, outcomes=None, seed_terms=()):
    """Most recent first. Rotate trials and keep a winner only while it adds new leads."""
    early = len(history) < WARMUP
    if early and not seed_terms:
        return None
    existing = {" ".join(s["search_term"].casefold().split()) for s,_ in options.values()}
    employers, vacancies = defaultdict(set), defaultdict(set)
    trials = defaultdict(list)
    for row in history:
        for term, vacancy, employer in row.get("titles", []):
            employers[term].add(employer)
            vacancies[term].add(vacancy)
    qualifying = 0
    for row in history if outcomes is None else outcomes:
        age = qualifying
        qualifying += int(row.get("healthy", True))
        trial = row.get("trial")
        if trial and trial["query"] in options:
            market = _market(options[trial["query"]])
            # A missing verdict (e.g. retry budget exhausted) is not a rejection.
            if trial.get("evaluated") or not trial["added"]:
                trials[market,trial["term"]].append((age,trial.get("approved",0)))
    choices = []
    for q, (search,site) in options.items():
        if not available_template(search,site,q,available):
            continue
        stats = [r["queries"][q] for r in history if q in r.get("queries",{})]
        healthy = [s for s in stats if s[0]]
        if not early and len(healthy) < 3:
            continue
        yield_rate = sum(s[2] for s in healthy)/sum(s[0] for s in healthy) if healthy else 0
        if yield_rate >= .1:
            continue
        paths = term_paths(search["search_term"])
        for term in seed_terms if early else employers:
            if paths and paths.isdisjoint(term_paths(term)):
                continue
            if ((not early and (len(employers[term])<2 or len(vacancies[term])<3)) or term in existing
                    or phrase(term,level)!=term or weights.get(term,0)<0):
                continue
            base = term.partition(" ")[2] if term.split()[0] in _SPECIALTIES else ""
            feedback = weights.get(term,0) + weights.get(base,0)
            if feedback < 0:
                continue
            tests = trials[_market(options[q]),term]
            if early:
                # Limited exploration only. Never treat missing query data as poor yield.
                if tests and tests[0][1]==0:
                    continue
                priority = (feedback, not tests, -len(term))
                choices.append((priority,q,term,"historical"))
                continue
            recent = [hits for _,hits in tests[:3]]
            if len(recent)>=2 and not any(recent[:2]) and tests[0][0]<10:
                continue
            budget = min(5,int(search.get("results_wanted") or 30))
            retained = sum(h>0 for h in recent)>=2 and sum(recent)/len(recent)>yield_rate*budget
            # After two consecutive uses of a winner, give a different phrase a turn.
            explore = retained and len(tests)>=2 and tests[1][0]==1
            priority = (not explore, retained, feedback, -yield_rate,
                        tests[0][0] if tests else 31, len(vacancies[term]),-len(term))
            choices.append((priority,q,term,"retained" if retained else "trial"))
    return max(choices)[1:] if choices else None


def explore(learner, user, template, site, term, tracker, blocked, prepare_candidates, board, *, excluded):
    """One side query. Only accept exact board links with complete, dated text."""
    import pandas as pd
    from pipeline.core_filter import apply_pipeline_filters
    from pipeline.core_match import experience_gap
    from pipeline.funnel import before_ranking, Funnel
    from pipeline.search_learning import _eligible, active
    from pipeline.learning_cost import measure

    level = user.get("experience_level","entry")
    if (not active(user) or not learner.enabled or learner.uid != user["user_id"]
            or learner.revision != user["learning_revision"]
            or template.get("origin")!="auto" or site not in template["sites"]
            or site not in ("indeed","linkedin") or not term or term != phrase(term,level)):
        return None
    hours = min(72, int(template.get("hours_old") or 24), int(user.get("api_hours_old") or 72))
    limit = min(5,int(template.get("results_wanted") or 30))
    if hours<=0 or limit<=0:
        return None
    with measure("experiment"):
        jobs = board(site_name=[site], search_term=term, location=template["location"],
                     distance=template.get("distance",50), job_type=template.get("job_type"),
                     is_remote=bool(template.get("is_remote",True)), results_wanted=limit,
                     hours_old=hours, country_indeed=template.get("country_indeed") or "USA",
                     linkedin_fetch_description=site=="linkedin")
        if jobs.empty:
            return None  # JobSpy may also return an empty frame for a rate limit.
        now = pd.Timestamp.now(tz="UTC")
        pattern = (r"https://(?:www\.)?indeed\.com/viewjob\?jk=([a-zA-Z0-9_-]+)(?:&.*)?" if site=="indeed"
                   else r"https://(?:www\.)?linkedin\.com/jobs/view/(?:[^/?#]+-)?(\d+)/?(?:\?.*)?")
        records = []
        recognized = False
        aliases = set()
        for row in jobs.head(limit).to_dict("records"):
            match = re.fullmatch(pattern,text(row.get("job_url")))
            if not match or row.get("site")!=site:
                continue
            stamp = pd.to_datetime(row.get("date_posted"),utc=True,errors="coerce")
            if pd.isna(stamp):
                continue
            recognized = True
            if not now-pd.Timedelta(hours=hours)<=stamp<=now:
                continue
            url = ("https://www.indeed.com/viewjob?jk=" if site=="indeed"
                   else "https://www.linkedin.com/jobs/view/")+match[1]
            direct = text(row.get("job_url_direct"))
            keys = {posting_key(url), posting_key(direct)} - {""}
            if (not keys.isdisjoint(excluded) or not keys.isdisjoint(aliases)
                    or url in excluded or (direct and direct in excluded)
                    or (direct and tracker is not None and tracker.is_seen(direct))):
                continue
            if template.get("is_remote",True) and row.get("is_remote") is not True:
                continue
            # Each canonical URL must map back to exactly one screened record.
            aliases.update(keys)
            row.update(job_url=url,job_url_direct=direct,origin="global",description_completeness="full",
                       expires=(stamp+pd.Timedelta(hours=hours)).isoformat())
            records.append(row)
        if not records:
            return [] if recognized else None
        # Only the ordinary pipeline may probe alternate links under its shared budget.
        screening = pd.DataFrame(records).assign(job_url_direct="")
        frame = apply_pipeline_filters(screening, tracker=tracker, experience_level=level,
                                       preserve_postings=True)
        frame = prepare_candidates(frame,dict(user,search_queries=[template]),level,blocked_companies=blocked)
        if frame.empty:
            return []
        # A side query may never initiate a separate posting probe or an AI call.
        complete = frame[frame["_complete_source"].eq(True)]
        if complete.empty:
            return None
        ready = before_ranking(complete,user.get("paths",[]),user["cv_text"],level,{},Funnel(),
                               limit=0,seconds=0,tracker=tracker)
        candidates = []
        seen = set()
        for row in ready.to_dict("records"):
            identity = (text(row["title"]).casefold(),text(row["company"]).casefold())
            if (not _eligible(row) or not learner._overlap(row)
                    or identity in seen or not phrase(row["title"],level)
                    or experience_gap(row["description"],level,user["cv_text"])
                    or template.get("is_remote",True) and row["hiring_route"]!="remote"):
                continue
            seen.add(identity)
            # Return the original board record. The shared pipeline owns all
            # ranking, description checks, scoring, persistence and delivery.
            candidates.append(next(item for item in records if item["job_url"]==row["job_url"]))
        return candidates[:3]
