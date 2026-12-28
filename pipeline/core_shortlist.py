"""Bounded posting enrichment and shortlist allocation for the worker."""
import re

import pandas as pd

from pipeline.core_filter import _is_english_description
from pipeline.core_match import classify_posting_location, employer_slug, mandatory_mismatch, text
from pipeline.core_posting import posting_context, resolve_posting_description, source_description
from pipeline.region_weighting import PATH_LABELS, matches_career_path


PREFETCH_LIMIT = 8


def company_blocked(row, blocked):
    """Apply the same manual exclusions to fresh and deferred candidates."""
    if not blocked:
        return False
    channel = text(row.get("source"))
    company = " ".join(text(row.get("company")).casefold().split())
    if channel == "ats_discovery_clera" or company in blocked:
        return True
    if channel not in {"followed_board", "ats_discovery_public"}:
        return False

    key = employer_slug(company)
    return any(employer_slug(name) == key for name in blocked)


_ROUTES = ("local", "remote", "international")
_GENERAL_ROLE = re.compile(
    r"^(?:(?:junior|graduate|entry[- ]level|associate) )?"
    r"(?:software (?:engineer|developer|engineering)|forward deployed engineer|engineer|developer|software|research)"
    r"(?: (?:intern(?:ship)?|i|graduate))?$", re.I,
)
_DUTY = re.compile(
    r"^(?:you(?:'ll| will) (?:help )?(?:to )?)?(?:build|design|develop|implement|train|deploy|"
    r"ship|maintain|test|work on|research|evaluate|contribute to)\b", re.I,
)
_TOOLING_INTERN = re.compile(
    r"^(?:(?:junior|graduate) )?software (?:engineering|engineer|developer) intern(?:ship)?"
    r"(?:\s*[-–—,:]\s*developer (?:tools|tooling))?$", re.I,
)
_DEVELOPMENT_INTERN = re.compile(
    r"^software (?:development|engineering|engineer|developer) intern(?:ship)?"
    r"(?:\s*[-–—,:]?\s*(?:summer|winter|spring|fall|autumn)\s+20\d{2})?$", re.I,
)
_TOOLING_WORK = re.compile(
    r"^(?:you(?:['’]ll| will) )?(?:build|develop|ship|maintain|implement) "
    r"(?:(?:useful|internal|new|open[- ]source) )?developer (?:tools|tooling)\b", re.I,
)
_SDK_WORK = re.compile(
    r"\b(?:build(?:ing)?|implement(?:ing)?|maintain(?:ing)?|ship(?:ping)?|develop(?:ing)?) "
    r"[^.!?;]{0,105}\b(?:python|typescript|java|go|ruby|rust) SDKs?\b", re.I,
)
_CODE_CHANGE = re.compile(
    r"^(?:(?:you(?:['’]ll| will)|help) )?(?:make (?:small )?changes to (?:existing )?code|"
    r"(?:write|modify|update|maintain) (?:existing |application |production )?code)\b", re.I,
)
_LEARN_STACK = re.compile(
    r"^(?:(?:you(?:['’]ll| will) )?(?:learn|practice|work on) (?:both )?)?"
    r"(?:front[- ]?end and back[- ]?end|back[- ]?end and front[- ]?end) development\b", re.I,
)


def candidate_path_matches(title, body, paths):
    """Use named duties to disambiguate generic titles when the body is verified."""
    title = text(title)
    duties = []
    # IT controls assurance is relevant to security governance. Generic
    # financial audit and quality assurance titles do not establish this.
    if (body and re.search(r"\bIT audit\b", title, re.I)
            and re.search(r"\btesting and evaluating records, systems, and controls\b", body, re.I)
            and re.search(r"\brisk assessment\b", body, re.I)):
        duties.append("information security analyst")
    if (body and re.search(r"\brobotics\b", title, re.I)
            and re.search(r"\brobotics software and hardware\b", body, re.I)
            and re.search(r"\b(?:Arduino|Raspberry Pi|microcontrollers?)\b", body, re.I)):
        duties.append("embedded")
    ai_evaluation = False
    if body and title.casefold() == "agent trust and identity intern":
        ai_evaluation = bool(re.search(r"\bbuild and test multi-agent systems\b", body, re.I))
    if body and (_GENERAL_ROLE.fullmatch(title) or _TOOLING_INTERN.fullmatch(title)
                 or _DEVELOPMENT_INTERN.fullmatch(title)):
        lines = [line.strip(" -*•") for line in re.split(r"\n|(?<=[.!?])\s+", body)]
        duties = [line for line in lines if _DUTY.match(line)]
        if _DEVELOPMENT_INTERN.fullmatch(title) and any(
                re.match(r"fix (?:\w+ )*(?:customer-reported )?bugs\b", line, re.I)
                and re.search(r"\bfront[- ]?end,\s*back[- ]?end,\s*database\b", line, re.I)
                for line in lines):
            duties.append("frontend and backend full-stack development")
        if _DEVELOPMENT_INTERN.fullmatch(title) and any(
                re.search(r"\bfront[- ]?end\b", line, re.I) and re.search(r"\bback[- ]?end\b", line, re.I)
                and not re.search(r"\b(?:not|never|without|instead|only|no)\b", line, re.I)
                for line in duties):
            duties.append("full-stack development")
        # An intern can be building SDKs without a backend title. Require
        # implementation work, not a reference to tools the team uses.
        if (_TOOLING_INTERN.fullmatch(title) and any(_TOOLING_WORK.match(line) for line in lines)
                and any(_SDK_WORK.search(line) for line in lines
                        if not re.search(r"\b(?:no|not|never|without|don't|won't)\b", line, re.I))):
            duties.append("backend")
        # Training in both halves of the stack counts only alongside a real
        # coding duty. A tutorial or a list of optional skills isn't enough.
        if (re.search(r"\bintern(?:ship)?\b", title, re.I)
                and any(_CODE_CHANGE.match(line) for line in lines)
                and any(_LEARN_STACK.match(line) for line in lines)):
            duties.append("frontend and backend full-stack development")
        for line in lines:
            if re.match(r"assist with front[- ]?end and back[- ]?end development\b", line, re.I):
                duties.extend((line, "full-stack"))
            elif re.match(r"connect APIs\b.{0,110}\bbuild\b.{0,50}\bback[- ]?end functionality\b", line, re.I):
                duties.append(line)
            elif re.match(r"build (?:customer-specific |custom )?integrations\b.{0,60}\bin Python\b", line, re.I):
                duties.append("backend")
        # A generic engineering title can describe AI evaluation work.
        # Require the actual task, not a company blurb or use of coding tools.
        ai_evaluation = any(re.match(
            r"^(?:you(?:'ll| will) )?(?:build|develop|implement) "
            r"(?:tools|harnesses|systems) (?:that (?:run tests against|evaluate)|to (?:test|evaluate)) "
            r"(?:AI systems|language models|LLMs)\b", line, re.I) for line in duties)
    if body and re.fullmatch(r"مبرمج(?:/ة|ة)?", title):
        # A generic programmer title needs actual server/data duties.
        if re.search(r"كتابة الشيفرة|تطوير البرمجيات", body) and re.search(r"قواعد (?:البيانات|المعلومات)|واجهات برمجة", body):
            duties.append("backend")
    if body and re.search(r"\bintegration (?:trainee|intern|developer)\b", title, re.I):
        if re.search(r"\bAPI integration\b", body, re.I) and re.search(r"\b(?:SQL|Python)\b", body, re.I):
            duties.append("API integration")
    content = "\n".join((title, *duties))
    return tuple(path for path in paths if (path == "ai_ml" and ai_evaluation)
                 or matches_career_path(content, (path,)))


def shortlist_metadata(row, paths, body):
    _, _, route = classify_posting_location(row, body, text(row.get("home_country")) or "Palestine")
    matches = candidate_path_matches(row.get("title"), body, paths)
    return {
        "hiring_route": route,
        "has_location_evidence": route in _ROUTES,
        "selected_paths": tuple(paths),
        "path_matches": matches,
        "path_fit": not paths or bool(matches),
    }


def choose_coverage(pool, paths, budget, *, ready=None):
    """Reserve one result per route and path from a bounded share of slots."""
    chosen = []
    covered_paths = set()
    for route in _ROUTES:
        if len(chosen) >= budget:
            return chosen
        candidates = [(index, paths) for index, hiring_route, paths in pool if hiring_route == route]
        if candidates:
            index, matches = max(candidates, key=lambda item: (
                ready[item[0]] if ready is not None else False,
                len(set(item[1]) - covered_paths),
            ))
            chosen.append(index)
            covered_paths.update(matches)
    for path in paths:
        if len(chosen) >= budget:
            break
        if path not in covered_paths:
            for index, _, matches in pool:
                if path in matches:
                    chosen.append(index)
                    covered_paths.update(matches)
                    break
    return chosen


def enrich_shortlist_candidates(frame, paths, cv_text, cache, *, limit=PREFETCH_LIMIT):
    """Resolve a few promising roles before an incomplete snippet affects ranking."""
    rows = frame.to_dict("records")
    prospects = []
    for index, row in enumerate(rows):
        promising = row["path_fit"] or row["hiring_route"] or _GENERAL_ROLE.fullmatch(row["title"])
        has_linkedin_url = row["posting_key"].startswith("https://www.linkedin.com/jobs/view/")
        if promising and row.get("source") != "careers_page" and (not row["_complete_source"] or has_linkedin_url):
            # Unknown routes and generic titles can gain evidence here.
            prospects.append((index, row["hiring_route"], row["path_matches"]))
    prospects.sort(key=lambda item: rows[item[0]]["_complete_source"])

    chosen = choose_coverage(prospects, paths, max(0, limit // 2))
    # Use the remaining fetches on candidates with a plausible route to
    # discovery, including generic roles with an employer link.
    priority = sorted(
        prospects, key=lambda item: (
            not rows[item[0]]["_complete_source"],
            bool(text(rows[item[0]].get("job_url_direct"))),
            rows[item[0]]["path_fit"],
            item[1] == "regional",
        ), reverse=True,
    )
    for index, _, _ in priority:
        if len(chosen) >= limit:
            break
        if index not in chosen:
            chosen.append(index)

    for index in chosen:
        posting = resolve_posting_description(rows[index], cache, find_employer=True)
        if posting.quality == "missing":
            # The shared cache would return this same miss during evaluation.
            rows[index]["_missing_body"] = True
        elif posting.quality == "closed":
            rows[index] = None
        elif posting.quality == "verified":
            row = posting_context(rows[index], posting)
            state, _, _ = classify_posting_location(row, posting.body, row["home_country"])
            if state == "excluded" or mandatory_mismatch(row, posting.body, cv_text):
                rows[index] = None
                continue
            row["description"] = posting.body
            row["_complete_source"] = True
            row.update(shortlist_metadata(row, paths, posting.body))
            rows[index] = row
    rows = [row for row in rows if row is not None]
    return pd.DataFrame(rows) if rows else frame.iloc[0:0]


def evaluable_candidates(frame):
    """Screen complete global bodies before embeddings, keeping unresolved roles."""
    if "_missing_body" in frame:
        frame = frame.loc[~frame["_missing_body"].eq(True)]
    if {"origin", "_complete_source", "description"} <= set(frame.columns):
        known = frame["origin"].eq("global") & frame["_complete_source"].eq(True)
        if "job_url_direct" in frame:
            # An employer page may supersede an aggregator's translation.
            known &= ~frame["job_url_direct"].map(text).astype(bool)
        if known.any():
            keep = ~known
            keep.loc[known] = frame.loc[known, "description"].map(_is_english_description)
            frame = frame.loc[keep]
    return frame.reset_index(drop=True)


def prepare_reserve(frame, paths, cv, cache, *, limit=12):
    """Resolve missing bodies before truncation, so the next candidate can compete.

    Spend the existing refill probe budget on ranked rows even when there is
    no overflow yet. Resolution uses the same cache as both evaluators.
    """
    if frame.empty or cache is None or not limit:
        return frame
    missing = [i for i, row in enumerate(frame.to_dict("records"))
               if not row.get("_complete_source") and source_description(row).quality == "missing"]
    if not missing:
        return frame
    # Prefer rows with an employer link. Stable ties follow hybrid rank.
    subset = frame.iloc[missing].copy()
    subset["_reserve_pos"] = missing
    if "job_url_direct" in subset:
        subset = subset.sort_values("job_url_direct", key=lambda s: s.map(lambda x: bool(text(x))),
                                    ascending=False, kind="stable")
    batch = subset.head(limit)
    checked = enrich_shortlist_candidates(batch, paths, cv, cache, limit=limit)
    checked = evaluable_candidates(checked)
    replacements = {int(row.pop("_reserve_pos")): row for row in checked.to_dict("records")}
    probed = set(batch["_reserve_pos"])
    rows = [replacements.get(i, row) for i, row in enumerate(frame.to_dict("records"))
            if i not in probed or i in replacements]
    return pd.DataFrame(rows) if rows else frame.iloc[0:0]


def refill_missing(selected, remaining, cache, limit=12, *, screen=None):
    """Try exact listing and employer first. Replace misses only with full bodies.

    Reuse the same resolver cache in scoring. Unfilled slots stay visible as
    skips. Never spend a second model call or expand the selected set.
    """
    if remaining.empty or selected.empty or cache is None or "_complete_source" not in remaining:
        return selected, remaining
    ready = remaining.loc[remaining["_complete_source"].eq(True)]
    if ready.empty:
        return selected, remaining
    swaps = {}
    probes = 0
    screened = {}
    spare_checks = 0

    def usable(row):
        key = row["posting_key"]
        if key not in screened:
            screened[key] = screen(row)
        return screened[key]

    for pos, row in enumerate(selected.to_dict("records")):
        if ready.empty or spare_checks >= limit:
            break
        missing = source_description(row).quality == "missing"
        if not missing and (not screen or not row.get("_complete_source")):
            continue
        if missing and probes >= limit:
            continue
        # Do not displace an explicit route with an unverified remote job.
        eligible = ready
        if row.get("path_fit"):
            eligible = eligible.loc[eligible["path_fit"].eq(True)]
        if row.get("has_location_evidence"):
            eligible = eligible.loc[eligible["hiring_route"].eq(row["hiring_route"])]
        if eligible.empty:
            continue
        if missing:
            probes += 1
            posting = resolve_posting_description(row, cache, find_employer=True)
            if posting.quality not in {"missing", "closed"} and (not screen or usable(row)):
                continue
        elif usable(row):
            continue
        for idx, spare in eligible.iterrows():
            if spare_checks >= limit:
                break
            spare_checks += 1
            ready = ready.drop(idx)
            if not screen or usable(spare.to_dict()):
                swaps[pos] = idx
                break
    if not swaps:
        return selected, remaining
    filled = selected.copy()
    for pos, idx in swaps.items():
        filled.iloc[pos] = remaining.loc[idx, filled.columns]
    return filled, remaining.drop(list(swaps.values()))


def split_shortlist(frame, top_n, wildcard_count, paths):
    """Fill the primary budget with covered routes/paths, then normal ranked choices."""
    # Within equally relevant paths and routes, prioritize roles we can
    # substantiate. Preserve the embedding order within each evidence tier.
    # Regional hiring is a useful lead for both evaluation passes, never
    # country evidence. Keep the guaranteed route slots for verified routes.
    frame = frame.assign(_regional=frame["hiring_route"].eq("regional"))
    order = ["path_fit"]
    if "_no_known_gap" in frame:
        order.append("_no_known_gap")
    order.extend(["has_location_evidence", "_regional"])
    order.extend(key for key in ("type_fit", "_complete_source", "_current_window", "_early") if key in frame)
    frame = frame.sort_values(order, ascending=False, kind="stable").drop(columns="_regional").reset_index(drop=True)
    if len(frame) <= top_n:
        return frame, frame.iloc[0:0]

    # Repeated unlocated postings from one employer often fill both the
    # ranked and exploratory slots. Give other employers a first look within
    # the same path tier. Keep all alternatives available for coverage.
    repeated = set()
    if "company" in frame:
        company = frame["company"].map(text).str.casefold()
        unknown = ~frame["has_location_evidence"].eq(True) & ~frame["hiring_route"].eq("regional")
        indexed = frame.loc[unknown & company.ne("")]
        repeats = indexed.groupby([company, "path_fit"]).cumcount().gt(0)
        if repeats.any():
            frame = frame.assign(_repeat=frame.index.isin(repeats.index[repeats]))
            frame = frame.sort_values(["path_fit", "_repeat"], ascending=[False, True],
                                      kind="stable").reset_index(drop=True)
            repeated = set(frame.index[frame.pop("_repeat")])

    pool = [
        (index, row.hiring_route, row.path_matches)
        for index, row in enumerate(frame.itertuples(index=False))
        if row.path_fit
    ]
    paths = tuple(dict.fromkeys(path for path in paths if path in PATH_LABELS))
    # Leave the majority of the primary budget to overall ranking. Very small
    # budgets still have space to cover the routes represented in the pool.
    reserve_budget = min(top_n, max(min(top_n, len(_ROUTES)), top_n // 3))
    # Covering multiple paths is only a tie-breaker within an evidence tier.
    # A teaser cannot be approved until verified, even if its title fits twice.
    ready = frame["_complete_source"].eq(True).tolist() if "_complete_source" in frame else None
    reserved = choose_coverage(pool, paths, reserve_budget, ready=ready)
    reserved_set = set(reserved)
    primary = reserved + [index for index in frame.index if index not in reserved_set][:top_n - len(reserved)]
    primary.sort()
    rest = frame.drop(primary)
    # Preserve the original sample's number of location-backed opportunities.
    # Prefer on-path alternatives within each stratum (or a stronger route).
    wildcards = rest.sample(frac=1, random_state=42)
    if repeated:
        wildcards = wildcards.loc[sorted(wildcards.index, key=repeated.__contains__)]
    protected = int(wildcards.head(wildcard_count)["has_location_evidence"].eq(True).sum())
    tiers = [k for k in ("path_fit", "type_fit", "_complete_source", "_no_known_gap") if k in rest]
    wildcards = (wildcards.assign(_new_employer=~wildcards.index.isin(repeated))
                 .sort_values([*tiers, "_new_employer"], ascending=False, kind="stable")
                 .drop(columns="_new_employer"))
    located = wildcards[wildcards["has_location_evidence"].eq(True)].head(protected)
    wildcards = pd.concat([located, wildcards.drop(located.index).head(wildcard_count - len(located))])
    return pd.concat([frame.loc[primary], wildcards], ignore_index=True), rest.drop(wildcards.index)
