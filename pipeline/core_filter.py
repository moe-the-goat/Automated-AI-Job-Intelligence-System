import pandas as pd
from pipeline.region_weighting import matches_career_path
from pipeline.core_match import EARLY_CAREER, listing_key
import re
import json
import os

from pipeline.logging_setup import get_logger

logger = get_logger(__name__)

# --- Reputation modifier rules (A1) ---
# Loaded once at import time. A blacklisted company name (or post URL handle)
# tags the row so downstream rendering shows a 🚫 badge and core_ai.py caps
# match_percentage at 55. trust_boost is tagged but currently informational only.
REPUTATION_FILE = "data/reputation.json"

def _load_reputation():
    try:
        if os.path.exists(REPUTATION_FILE):
            with open(REPUTATION_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {
                "blacklist_name":   [p.lower() for p in data.get("blacklist_name_patterns", [])],
                "blacklist_handle": [p.lower() for p in data.get("blacklist_handle_patterns", [])],
                "trust_boost":      [p.lower() for p in data.get("trust_boost", [])],
            }
    except Exception as e:
        logger.warning("Reputation file load failed (using empty): %s", e)
    return {"blacklist_name": [], "blacklist_handle": [], "trust_boost": []}

_REPUTATION = _load_reputation()

def _pre_flag_reputation(df):
    """Tag rows whose company name or post URL matches the reputation lists.

    Adds two boolean columns: pre_flagged_low_quality, pre_flagged_trusted.
    Does NOT drop rows (flag-and-pass is friendlier to auditing).
    """
    if df.empty:
        return df
    df = df.copy()
    name_lower = df.get("company", pd.Series(dtype=str)).astype(str).str.lower()
    url_lower = df.get("job_url", pd.Series(dtype=str)).astype(str).str.lower()

    low_q = pd.Series(False, index=df.index)
    for pat in _REPUTATION["blacklist_name"]:
        low_q |= name_lower.str.contains(pat, na=False, regex=False)
    for pat in _REPUTATION["blacklist_handle"]:
        low_q |= url_lower.str.contains(pat, na=False, regex=False)

    trusted = pd.Series(False, index=df.index)
    for pat in _REPUTATION["trust_boost"]:
        trusted |= name_lower.str.contains(pat, na=False, regex=False)

    df["pre_flagged_low_quality"] = low_q
    df["pre_flagged_trusted"] = trusted
    flagged = int(low_q.sum())
    if flagged:
        logger.info("Reputation filter: flagged %d row(s) as low-quality.", flagged)
    return df

# langdetect catches non-English titles (Italian "Posizioni", German "Entwickler", etc.)
# that the CJK Unicode pre-filter misses. Optional dependency — if missing, we
# silently keep every title.
try:
    from threading import Lock
    from langdetect import detect as _detect, DetectorFactory, LangDetectException
    from langdetect.detector_factory import init_factory
    DetectorFactory.seed = 0
    _language_init = Lock()

    def detect(value):
        # langdetect publishes its singleton before loading all profiles.
        # Serialize initialization only. Each classification has its own detector.
        with _language_init:
            init_factory()
        return _detect(value)

    _HAS_LANGDETECT = True
except ImportError:
    _HAS_LANGDETECT = False

def _is_english_title(title):
    """Returns False only when langdetect is confident the title is non-English.

    langdetect's accuracy collapses on short strings — its own docs say it needs
    ~50 chars to be reliable. Tech titles are also loaded with proper nouns
    (PyTorch, FastAPI, RAG, etc.) that confuse it into reporting Italian / Welsh
    on titles like "AI Engineer". 30 chars is a calibrated trade-off: keeps real
    tech titles, still catches obviously non-English long-form postings like
    "Sviluppatore Senior PHP per fintech italiana". The CJK regex filter (step 3)
    catches truly non-English short titles in Asian languages.
    """
    if not _HAS_LANGDETECT or not isinstance(title, str) or len(title.strip()) < 30:
        return True
    try:
        return detect(title) == 'en'
    except LangDetectException:
        return True


# Description-text langdetect threshold. Lowered 400 -> 300 (2026-05-17),
# then 300 -> 100 (2026-05-22) after a Spanish-description job slipped
# through. 100 chars gives langdetect enough signal for confident detection
# of major languages while still avoiding false positives on very short
# English boilerplate snippets.
_DESCRIPTION_LANGDETECT_MIN_CHARS = 100

# Strip HTML so descriptions like "<p>Wir suchen einen Entwickler...</p>" don't
# get the tags confusing langdetect into "English" because of `<p>` / `<div>`.
_HTML_TAG_RE_FOR_LANGDETECT = re.compile(r"<[^>]+>")

# ř and ů are exclusive to Czech/Slovak; ő is uniquely Hungarian.
# None of these appear in English, German, French, Spanish, or Italian.
# ≥3 occurrences in the first 500 chars is a reliable non-English signal that
# doesn't depend on langdetect's accuracy on tech-keyword-heavy text.
_CZECH_SLOVAK_CHARS_RE = re.compile(r'[řůőŘŮŐ]')
_ENGLISH_SECTION = re.compile(
    r"\b(?:what you(?: will|['’]ll) do|your responsibilities|job requirements|"
    r"requirements:|what we(?: are|['’]re) looking for|you will (?:build|develop|design))", re.I
)


def _is_english_description(description):
    """Returns False only when langdetect is confident the description is non-English.

    Conservative by design — we only drop on a high-confidence non-English read
    of substantial text. False positives here delete real jobs from the daily
    email, so below the minimum sample length we keep the row
    and let the AI handle whatever language confusion remains.

    Also strips HTML tags first; raw HTML can fool langdetect into "English"
    purely on tag names regardless of the actual body text language.
    """
    if not _HAS_LANGDETECT or not isinstance(description, str):
        return True
    cleaned = _HTML_TAG_RE_FOR_LANGDETECT.sub(" ", description).strip()
    # Heavy whitespace collapse to make length check meaningful.
    cleaned = re.sub(r"\s+", " ", cleaned)
    if len(cleaned) < _DESCRIPTION_LANGDETECT_MIN_CHARS:
        return True
    # Fast path: Czech/Slovak/Hungarian characters that never appear in English.
    # Langdetect can be fooled when Czech prose is mixed with English tech keywords,
    # but ř/ů/ő are unambiguous regardless of surrounding keyword noise.
    # Cap the text we feed to langdetect; it doesn't need the whole essay,
    # and a sampled 2KB chunk runs ~10x faster than 20KB descriptions.
    sample = cleaned[:2000]
    try:
        if len(_CZECH_SLOVAK_CHARS_RE.findall(cleaned[:500])) < 3 and detect(sample) == 'en':
            return True
        # A bilingual posting may put an English translation after a long
        # introduction. Inspect one bounded section of duties, never a footer.
        section = _ENGLISH_SECTION.search(cleaned)
        if not section:
            return False
        duties = cleaned[section.start():section.start() + 1200]
        return len(duties) >= 250 and detect(duties) == 'en'
    except LangDetectException:
        return True

"""
CORE FILTER MODULE
------------------
This module is the deterministic "bouncer" of the pipeline. It kicks out jobs 
that are obviously bad (non-tech roles, foreign languages, explicit non-remote 
locations) BEFORE we spend time and API quota sending them to the AI.
It also tracks which jobs we've already seen to prevent duplicate evaluations across daily runs.
"""

class JobTracker:
    """Tracks jobs we've already evaluated so we don't waste API calls on them tomorrow."""
    def __init__(self, filepath="seen_jobs.json"):
        self.filepath = filepath
        self.seen_urls = set()
        self.load()

    def load(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r") as f:
                    data = json.load(f)
                    self.seen_urls = set(data.get("urls", []))
            except Exception as e:
                logger.warning("Error loading seen jobs: %s", e)

    def save(self):
        try:
            with open(self.filepath, "w") as f:
                json.dump({"urls": list(self.seen_urls)}, f)
        except Exception as e:
            logger.warning("Error saving seen jobs: %s", e)

    def is_seen(self, url):
        return url in self.seen_urls

    def mark_seen(self, url):
        if url:
            self.seen_urls.add(url)

def technical_roles(df):
    """The shared inventory and per-user API windows accept the same titles."""
    if df.empty:
        return df
    
    # Very loose filter here, just making sure it's in the realm of tech.
    role_keywords = ['software', 'developer', 'engineer', 'ai', 'data', 'machine learning', 'backend',
                     'frontend', 'fullstack', 'python', 'java', 'member of technical staff',
                     'research internship, (?:robotics|open ecosystem)', '^agent trust and identity intern$']
    
    title_lower = df["title"].fillna("").astype(str).str.lower()
    has_role = title_lower.str.contains('|'.join(role_keywords), na=False) | title_lower.fillna("").map(matches_career_path)
    return df[has_role].copy()


def filter_api_jobs(df, hours_old):
    """Initial light filter for API jobs to ensure they are somewhat relevant and fresh."""
    df = technical_roles(df)
    if df.empty:
        return df
    
    if "date_posted" not in df.columns:
        return df

    # Feed timestamps may be epoch seconds, epoch milliseconds, or date strings.
    raw_dates = df["date_posted"].astype(str)
    numeric = pd.to_numeric(raw_dates, errors="coerce")
    milliseconds = numeric.abs() >= 100_000_000_000
    posted_at = pd.to_datetime(raw_dates.where(numeric.isna()), format="mixed", utc=True, errors="coerce")
    # Pass only valid epochs to pandas. Masked nulls in the numeric converter
    # can overflow, even with errors="coerce".
    for unit, unit_mask, ns_per_unit in (
        ("s", ~milliseconds, 1_000_000_000),
        ("ms", milliseconds, 1_000_000),
    ):
        in_range = numeric.between(pd.Timestamp.min.value / ns_per_unit, pd.Timestamp.max.value / ns_per_unit)
        valid = unit_mask & in_range
        if valid.any():
            epochs = pd.to_datetime(numeric.loc[valid], unit=unit, utc=True, errors="coerce")
            posted_at.loc[valid] = epochs.array
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours_old)
    return df[posted_at.isna() | posted_at.ge(cutoff)]

def _wants_senior_roles(experience_level):
    """True when the user targets mid/senior roles, so the entry-level seniority
    drop is RELAXED and senior postings reach the AI (which judges fit against
    the CV + stated level). Anything else — incl. the default 'entry' — keeps the
    aggressive junior-focused filter, so behavior is unchanged until a user opts up."""
    return str(experience_level or "").strip().lower() in ("mid", "senior")


def apply_pipeline_filters(combined_jobs, tracker=None, local=False, experience_level="entry", *, preserve_postings=False):
    """
    The main gauntlet. Runs all the Tier 2 and Tier 3 deterministic filters
    to protect the AI from evaluating garbage data.

    If a JobTracker is passed in, previously-evaluated URLs are dropped first
    so we don't burn API quota re-evaluating them.

    `experience_level` ('entry' | 'mid' | 'senior', default 'entry') gates the
    seniority filter: an entry-level user keeps the aggressive senior-role drop;
    a mid/senior user lets senior postings through for the AI to judge.

    `local=True` switches to the lighter filter set used by local_companies.py.
    The global firehose needs aggressive role/seniority/location filtering to
    survive ~440 unvetted jobs/day. The local pipeline is different: every job
    comes from a hand-curated list of Palestinian tech companies, so the company
    is already pre-vetted. The aggressive global filters (role-keyword match on
    title, seniority codes, non-Palestine location lock) wrongly nuked ~all local
    jobs — e.g. the role-keyword step requires a tech keyword IN THE TITLE, which
    dropped legitimate posts whose title didn't happen to contain one. In local
    mode we keep only the universally-safe steps (seen-tracker, dedup, CJK +
    non-English language, reputation flag) and let the AI verdict judge relevance.
    """
    if combined_jobs.empty:
        return combined_jobs

    # 0. Drop URLs we've already evaluated on prior runs (cheapest filter -> runs first)
    if tracker is not None and "job_url" in combined_jobs.columns:
        before = len(combined_jobs)
        keys = combined_jobs["job_url"].astype(str)
        if "source" in combined_jobs:
            shared = combined_jobs["source"].eq("careers_page")
            if shared.any():
                keys = keys.copy()
                keys.loc[shared] = combined_jobs.loc[shared].apply(listing_key, axis=1)
        combined_jobs = combined_jobs[~keys.apply(tracker.is_seen)]
        logger.info("Seen-jobs filter: dropped %d previously-evaluated jobs.", before - len(combined_jobs))

    # 0b. Tag rows against the reputation list (flag, don't drop).
    combined_jobs = _pre_flag_reputation(combined_jobs)

    # 1. URL Deduplication
    if not preserve_postings and "job_url" in combined_jobs.columns:
        combined_jobs = combined_jobs.drop_duplicates(subset=["job_url"])
        
    # 2. Smarter deduplication: Drop duplicates by normalized Title + Company
    if not preserve_postings and "title" in combined_jobs.columns and "company" in combined_jobs.columns:
        combined_jobs['norm_title'] = combined_jobs['title'].astype(str).str.replace(r'\s*\(.*?\)', '', regex=True).str.strip().str.lower()
        combined_jobs['norm_company'] = combined_jobs['company'].astype(str).str.strip().str.lower()
        combined_jobs = combined_jobs.drop_duplicates(subset=["norm_title", "norm_company"])
        combined_jobs = combined_jobs.drop(columns=['norm_title', 'norm_company'])
        
    # 3. Language Pre-filter: Reject Chinese/Korean/Japanese titles to save AI calls
    if "title" in combined_jobs.columns:
        combined_jobs = combined_jobs[~combined_jobs['title'].astype(str).str.contains(r'[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]', na=False)]

    # 3b. Catch non-English titles that aren't CJK (e.g. Italian "Posizioni", German
    # "Entwickler"). SKIPPED for local jobs: the Palestinian market posts in Arabic,
    # which is the TARGET here, not noise — langdetect would wrongly drop those.
    if "title" in combined_jobs.columns and _HAS_LANGDETECT and not local:
        before = len(combined_jobs)
        keep = combined_jobs['title'].apply(_is_english_title)
        if preserve_postings and "description" in combined_jobs and "description_completeness" in combined_jobs:
            # Framework names can overwhelm the few English words in a job title.
            # Prefer a full English body to a conflicting title classification.
            rescue = ~keep & combined_jobs["description_completeness"].eq("full")
            if rescue.any():
                keep.loc[rescue] = combined_jobs.loc[rescue, "description"].map(
                    lambda body: isinstance(body, str)
                    and len(_HTML_TAG_RE_FOR_LANGDETECT.sub(" ", body).strip()) >= 250
                    and _is_english_description(body)
                )
        combined_jobs = combined_jobs.loc[keep]
        dropped = before - len(combined_jobs)
        if dropped:
            logger.info("Language filter (title): dropped %d non-English titles.", dropped)

    # 3c. Catch non-English DESCRIPTIONS even when the title looks English.
    # Real failure mode: a job titled "Software Engineer (m/w/d)" passes the
    # title filter, but its body is entirely in German — the AI then evaluates
    # partial information and can score it spuriously high. We catch this only
    # for descriptions long enough to be confident in the language detection.
    # Also skipped for local jobs (Arabic descriptions are expected and wanted).
    if "description" in combined_jobs.columns and _HAS_LANGDETECT and not local and not preserve_postings:
        before = len(combined_jobs)
        combined_jobs = combined_jobs[combined_jobs['description'].apply(_is_english_description)]
        dropped = before - len(combined_jobs)
        if dropped:
            logger.info("Language filter (description): dropped %d non-English descriptions.", dropped)

    # Steps 4-7 are the AGGRESSIVE relevance filters. They protect the global
    # firehose but wrongly gut the local pipeline (pre-vetted companies), so they
    # are skipped entirely in local mode — the AI verdict handles relevance there.
    if local:
        return combined_jobs

    # 4. Location Pre-filter: Drop clearly location-locked jobs that don't say remote
    if not preserve_postings and "location" in combined_jobs.columns:
        explicit_non_remote = ['shanghai', 'beijing', 'mumbai', 'bangalore', 'moscow', 'tx', 'ca', 'ny', 'california', 'texas', 'new york', 'india', 'china', 'russia']
        pattern = '|'.join([rf'\b{loc}\b' for loc in explicit_non_remote])
        remote_in_loc = combined_jobs['location'].astype(str).str.lower().str.contains('remote')
        remote_in_title = combined_jobs['title'].astype(str).str.lower().str.contains('remote')
        bad_loc = combined_jobs['location'].astype(str).str.lower().str.contains(pattern, na=False)
        combined_jobs = combined_jobs[~(bad_loc & ~remote_in_loc & ~remote_in_title)]

    # 5. Filter out senior/lead roles by title — covers ordinary seniority words
    # AND company-internal level codes used by FAANG-style ladders.
    # Examples we want to catch:
    #   "Software Engineer (L5)" — Netflix/Google
    #   "Senior Engineer, IC6"   — Meta
    #   "Software Engineer E5"   — Stripe
    #   "Sr Engineer II"         — explicit Roman suffix on a senior role
    # The level-code patterns require digits in the senior range to avoid
    # false positives on titles that happen to contain "L1" or "E2" tokens.
    exclude_words = ['senior', 'sr', 'sr.', 'lead', 'principal', 'manager', 'director',
                     'staff', 'head', 'vp', 'president', 'architect']
    exclude_level_codes = [
        r'\bl[4-9]\b', r'\bl1[0-2]\b',           # L4-L12 (Google, Netflix)
        r'\bic[4-9]\b', r'\bic1[0-2]\b',         # IC4-IC12 (Meta)
        r'\be[4-9]\b',                            # E4-E9 (Stripe, some banks)
        r'\bg[7-9]\b', r'\bg1[0-2]\b',           # G7-G12 (Amazon)
        r'\bsde\s*[2-9]\b', r'\bsde-?[2-9]\b',   # SDE II / SDE-3 (Amazon)
        r'\bswe\s*[2-9]\b', r'\bswe-?[2-9]\b',   # SWE II / SWE-3
    ]
    # Skipped when the user targets mid/senior roles — then senior titles are
    # exactly what they want, and the AI judges experience fit against their CV.
    if "title" in combined_jobs.columns and not _wants_senior_roles(experience_level):
        word_pattern = '|'.join([rf'\b{w}\b' for w in exclude_words])
        level_pattern = '|'.join(exclude_level_codes)
        combined_pattern = f'{word_pattern}|{level_pattern}'
        # "Member of Technical Staff" can be the employer's job family
        # even for a new graduate. Keep every other level and title check.
        titles = combined_jobs["title"].fillna("").astype(str).str.lower()
        graduate = titles.str.contains(EARLY_CAREER) & ~titles.str.contains(r"\bassociate\b")
        levels = titles.mask(graduate, titles.str.replace(r"\bmember of technical staff\b", "", regex=True))
        combined_jobs = combined_jobs[~levels.str.contains(combined_pattern)]
        
    # 6. Role keyword filter — must contain at least one signal that it's a tech role.
    # Wide enough to catch every legitimate target role; narrow enough that sales /
    # marketing / HR / data-entry / customer-success cannot sneak through (those are
    # blocked by the non-tech title signals earlier and by the seniority filter).
    # The embedding ranker and AI handle final relevance — this layer just drops
    # obviously irrelevant stuff before it burns any quota.
    role_keywords = [
        # Core software / web roles
        'software engineer', 'software developer', 'backend', 'frontend', 'fullstack',
        'full-stack', 'full stack', 'web developer', 'web engineer', 'programmer',
        # Languages and frameworks (specific enough to avoid "Java project manager" etc.)
        'python', 'java developer', 'java engineer', 'javascript', 'typescript',
        'c\\+\\+', 'c#', 'golang', 'rust', 'kotlin', 'swift',
        'react', 'node.js', 'django', 'fastapi', 'flask',
        # ML / AI / Data
        'ml engineer', 'ai engineer', 'machine learning', 'deep learning',
        'data scientist', 'data engineer', 'data analyst',
        'artificial intelligence', 'neural', 'nlp', 'natural language',
        'computer vision', 'llm', 'large language model', 'generative ai',
        'research engineer', 'research scientist', 'forward deployed engineer',
        # Platform / Infrastructure
        'devops', 'site reliability', 'sre', 'platform engineer',
        'cloud engineer', 'cloud developer', 'infrastructure engineer',
        'systems engineer', 'embedded',
        # Distinguished IC titles
        'member of technical staff',
        # Entry-level catch-all
        r'\bintern(?:ship)?s?\b',
    ]
    if "title" in combined_jobs.columns:
        pattern = '|'.join([rf'{w}' for w in role_keywords])
        titles = combined_jobs['title'].fillna("").astype(str)
        is_tech = titles.str.lower().str.contains(pattern, na=False) | titles.map(matches_career_path)
        # Generic developer titles need actual duties from a complete employer posting.
        if preserve_postings and "source" in combined_jobs:
            candidates = (titles.str.fullmatch(r"(?:Junior|Graduate) Developer", case=False)
                          & combined_jobs["source"].astype(str).str.startswith("ats_"))
            if candidates.any():
                from pipeline.core_posting import source_description
                from pipeline.core_shortlist import candidate_path_matches
                for pos in candidates.to_numpy().nonzero()[0]:
                    row = combined_jobs.iloc[pos]
                    posting = source_description(row)
                    if posting.quality == "source" and candidate_path_matches(
                            row["title"], posting.body, ("backend", "frontend", "fullstack")):
                        is_tech.iloc[pos] = True
        combined_jobs = combined_jobs[is_tech]

    # 7. Non-tech intern blockers. The "intern" catch-all in step 6 is broad —
    # too broad on its own. Real failures observed on 2026-05-17:
    #   - "Graduate Research Intern, Biology"     (pure science, not SWE)
    #   - "Business Analyst Intern (Entry Level)" (business analytics, not data)
    # Strategy: if "intern" is in the title AND any of these non-tech signals
    # ALSO appears, drop the row. Tech-keyword positives in step 6 alone aren't
    # enough — the title has to be a tech role on its own merits.
    nontech_intern_blockers = [
        'biology', 'biomed', 'biotech', 'biochem', 'pharma', 'medical', 'nursing',
        'business analyst', 'business analytics',
        'social media', 'communications intern', 'pr intern', 'public relations',
        'hr intern', 'human resources', 'recruiting intern',
        'accounting', 'finance intern', 'tax intern', 'audit intern',
        'legal intern', 'law intern',
        'marketing analyst intern', 'brand intern',
    ]
    if "title" in combined_jobs.columns:
        title_lower = combined_jobs['title'].astype(str).str.lower()
        has_intern = title_lower.str.contains(r'\bintern\b', na=False, regex=True)
        blocker_pattern = '|'.join(nontech_intern_blockers)
        has_blocker = title_lower.str.contains(blocker_pattern, na=False)
        before = len(combined_jobs)
        combined_jobs = combined_jobs[~(has_intern & has_blocker)]
        dropped = before - len(combined_jobs)
        if dropped:
            logger.info("Non-tech intern filter: dropped %d title(s) (biology / business / etc.).", dropped)

    return combined_jobs
