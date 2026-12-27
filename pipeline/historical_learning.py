"""Short-lived title suggestions from pre-learning results. No source or ranking credit."""
from collections import defaultdict
import re

from pipeline import discovery
from pipeline.core_match import classify_posting_location, experience_gap, posting_key, text
from pipeline.cv_evidence import skills
from pipeline.learning_cost import execute


def candidates(client, session):
    return execute(client.table("learning_seed_candidates")
                   .select("user_id,revision,run_id,company,title,location,worldwide,remote_country,description_excerpt,job_url")
                   .eq("user_id",session.uid).eq("revision",session.revision)
                   .order("id",desc=True).limit(120))


def _title(title, level):
    # An explicitly advertised junior/mid opening supports the requested level.
    if level in {"entry","mid"}:
        title = re.sub(r"\bjunior\s*/\s*mid[- ]level\b","junior" if level=="entry" else "mid",
                       title,flags=re.I)
    if re.fullmatch(r"software engineering intern(?:ship)?",title,re.I):
        title = "intern software engineer"
    if re.search(r"\b(?:sr|jr)\b",title,re.I):
        return ""
    return discovery.phrase(title,level)


def suggestions(rows, session, user, denied, blocked):
    """Require three vacancies across three searches and employers for a skill.
    Every proposed role must independently fit a currently selected path.
    """
    paths = set(user.get("paths") or ())
    evidence = defaultdict(list)
    seen, identities = set(), set()
    for row in rows:
        if row["user_id"]!=session.uid or row["revision"]!=session.revision:
            raise ValueError("Historical scope mismatch")
        url = posting_key(row["job_url"])
        firm = " ".join(text(row["company"]).casefold().split())
        title = text(row["title"])
        term = _title(title,session.level)
        identity = firm,term
        if (not url or not firm or not term or url in seen or identity in identities
                or url in denied or firm in blocked or not row["run_id"]):
            continue
        if paths and paths.isdisjoint(discovery._paths(term)):
            continue
        body = text(row["description_excerpt"])
        if len(body)<100 or experience_gap(body,session.level,user["cv_text"]):
            continue
        location = text(row["location"])
        home = user.get("home_country") or "Palestine"
        state,note,route = classify_posting_location(dict(row,description=body),home_country=home)
        # A truncated excerpt may omit the explicit scope. Only accept the
        # original deterministic routing statement when evidence is missing.
        if state!="eligible" or route not in {"remote","local"}:
            covered = row["worldwide"] is True or text(row.get("remote_country")).casefold()==home.casefold()
            if not (state=="unknown" and note=="The posting does not establish where this applicant can work."
                    and covered and location.casefold()=="remote"):
                continue
        common = skills(title+" "+body) & session.terms
        if not common:
            continue
        seen.add(url)
        identities.add(identity)
        session.excluded.add(url)
        for skill in common:
            evidence[skill].append((row["run_id"],firm,term))
    terms = set()
    for skill,hits in evidence.items():
        if len({h[0] for h in hits})<3 or len({h[1] for h in hits})<3:
            continue
        for _,_,term in hits:
            terms.add(term)
            # Use only the board vocabulary, never interpolate private CV text.
            if skill in discovery._SPECIALTIES and skill not in term.split():
                alternative = skill+" "+term
                if discovery.phrase(alternative,session.level)==alternative:
                    terms.add(alternative)
    return terms
