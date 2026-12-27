import smtplib
import os
import re
import requests
import pandas as pd
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from pipeline.logging_setup import get_logger

logger = get_logger(__name__)


def _normalize_repo(repo):
    """Coerce a repo value into `owner/name` form.

    Accepts: `owner/name`, `https://github.com/owner/name`,
    `https://github.com/owner/name/`, `github.com/owner/name`,
    with or without `.git` suffix. Returns None if the input is empty
    or unrecognizable.
    """
    if not repo:
        return None
    s = str(repo).strip().rstrip("/")
    s = re.sub(r"^https?://", "", s)
    s = re.sub(r"^(www\.)?github\.com/", "", s)
    if s.endswith(".git"):
        s = s[:-4]
    return s or None

# Title prefixes the bot creates. cleanup_old_github_issues matches any of these.
MANAGED_ISSUE_TITLE_PREFIXES = (
    "Automated AI Job Alerts",
    "Automated Job Alerts",
    "Local Companies Job Alerts",
    "Local Companies Scan",
)

"""
CORE NOTIFY MODULE
------------------
Handles the final presentation of our results. It formats the data into 
clean HTML for emails and Markdown for GitHub issues, sorts them intelligently 
by match percentage, and handles the actual dispatching via SMTP or GitHub API.
"""

def sort_by_match_percentage(df):
    """Sort by Match % descending, with tech_fit as the tiebreaker so equally-rated
    jobs surface the one with the stronger tech alignment first."""
    if df.empty or "match_percentage" not in df.columns:
        return df

    df = df.copy()
    df['_sort_pct'] = pd.to_numeric(df['match_percentage'].replace('N/A', -1), errors='coerce').fillna(-1)
    df['_sort_tech'] = pd.to_numeric(df.get('tech_fit', 0), errors='coerce').fillna(0)

    df = df.sort_values(by=['_sort_pct', '_sort_tech'], ascending=[False, False])
    df = df.drop(columns=['_sort_pct', '_sort_tech'])
    return df


# Top-section display floor: jobs the AI scored below this are dropped from the
# main email tables. They cleared validation (is_valid=True) but are weak fits —
# showing them just pads the email with noise. Overridable via the
# MATCH_DISPLAY_THRESHOLD env var. The "Also Found" lower-ranked section is
# unaffected; it has its own purpose (sub-AI-cutoff jobs).
MATCH_DISPLAY_THRESHOLD = int(os.environ.get("MATCH_DISPLAY_THRESHOLD", "55"))


def filter_by_match_threshold(df, threshold=MATCH_DISPLAY_THRESHOLD):
    """Drop rows whose match_percentage is below `threshold`.

    Rows with a non-numeric / 'N/A' match are KEPT (we don't silently hide a job
    just because the AI couldn't put a number on it). Empty frames pass through.
    """
    if df is None or df.empty or "match_percentage" not in df.columns:
        return df
    pct = pd.to_numeric(df['match_percentage'].replace('N/A', -1), errors='coerce')
    # Keep: at/above threshold, OR unscored (-1/NaN -> treat as keep, not hide).
    keep = pct.isna() | (pct < 0) | (pct >= threshold)
    return df[keep].reset_index(drop=True)

def _match_pct_badge_html(pct):
    """Color-coded inline pill badge for an integer match percentage.

    Thresholds tuned for the rich-schema AI verdicts:
      >= 85  -> green   (#22c55e)  strong match — worth scanning first
      70-84  -> amber   (#eab308)  decent match — read carefully
      <  70  -> red     (#ef4444)  long shot or significant gap
      N/A    -> grey    (#9ca3af)  AI couldn't score (e.g. pre-screen skip)
    """
    try:
        n = int(pct) if str(pct).upper() != "N/A" else -1
    except (ValueError, TypeError):
        n = -1
    if n >= 85:
        color = "#22c55e"
    elif n >= 70:
        color = "#eab308"
    elif n >= 0:
        color = "#ef4444"
    else:
        color = "#9ca3af"
    label = f"{n}%" if n >= 0 else "N/A"
    return (
        f'<span style="background:{color};color:#fff;padding:3px 9px;'
        f'border-radius:6px;font-weight:bold;display:inline-block;'
        f'font-size:13px;">{label}</span>'
    )

def _fmt_match_cell_html(row):
    """Build the rich Match cell for HTML email: badge + sub-score breakdown."""
    pct = row.get("match_percentage", "N/A")
    badge = _match_pct_badge_html(pct)
    tech = row.get("tech_fit", "")
    exp = row.get("experience_fit", "")
    log = row.get("logistics_fit", "")
    if tech != "" and exp != "" and log != "":
        return f"{badge}<br><small>T:{tech} E:{exp} L:{log}</small>"
    return badge

def _fmt_match_cell_md(row):
    """Build the Match cell for Markdown (single line)."""
    pct = row.get("match_percentage", "N/A")
    pct_str = f"{pct}%" if str(pct).upper() != "N/A" else "N/A"
    tech = row.get("tech_fit", "")
    exp = row.get("experience_fit", "")
    log = row.get("logistics_fit", "")
    if tech != "" and exp != "" and log != "":
        return f"**{pct_str}** (T:{tech} E:{exp} L:{log})"
    return f"**{pct_str}**"

# Anchored markers the AI prompt instructs the model to use in its verdict.
# Bolding them in the rendered output makes the structure scannable at a glance.
_VERDICT_KEYWORD_RE = re.compile(
    r"\b(MATCH:|REMOTE:|GAP:|CLOSING[\s\-]REASON:|CLOSING:|REASON:)",
    re.IGNORECASE,
)

def _bolden_verdict_html(verdict):
    """Wrap MATCH:/GAP:/CLOSING-REASON: markers in <strong> for HTML output."""
    if not verdict:
        return ""
    return _VERDICT_KEYWORD_RE.sub(r"<strong>\1</strong>", str(verdict))

def _bolden_verdict_md(verdict):
    """Same but with markdown bold syntax. Caller still escapes pipes for tables."""
    if not verdict:
        return ""
    return _VERDICT_KEYWORD_RE.sub(r"**\1**", str(verdict))

def _suspicious_title(title, is_suspicious, is_blacklisted=False, is_scam=False):
    """Prepend a visible warning to titles. Severity order (most severe first):

    🚨 = web-confirmed scam (India + suspicious + Reddit/review mentions of fraud).
    🚫 = pre-flagged low-quality via the reputation list (A1 / data/reputation.json).
    ⚠️  = AI-flagged suspicious posting (the model's own judgement).
    """
    if is_scam:
        return f"🚨 {title}"
    if is_blacklisted:
        return f"🚫 {title}"
    if is_suspicious:
        return f"⚠️ {title}"
    return title

def _render_html_table(df):
    """Render one section's table with the rich schema."""
    out = "<table border='1' style='border-collapse: collapse; width: 100%;'>"
    out += (
        "<tr>"
        "<th>Title</th><th>Company</th><th>Location</th>"
        "<th>Match</th><th>Pay</th><th>Effort</th>"
        "<th>AI Verdict</th><th>Link</th>"
        "</tr>"
    )
    for _, row in df.iterrows():
        title = _suspicious_title(
            row.get("title", "N/A"),
            bool(row.get("suspicious", False)),
            bool(row.get("pre_flagged_low_quality", False)),
            bool(row.get("scam", False)),
        )
        company = row.get("company", "N/A")
        location = row.get("location", "Remote/Unspecified")
        match_cell = _fmt_match_cell_html(row)
        comp = row.get("compensation", "Not stated")
        effort = row.get("effort", "unknown")
        verdict = _bolden_verdict_html(row.get("ai_verdict", ""))
        job_url = row.get("job_url", "#")
        out += (
            f"<tr><td>{title}</td><td>{company}</td><td>{location}</td>"
            f"<td>{match_cell}</td><td>{comp}</td><td>{effort}</td>"
            f"<td>{verdict}</td><td><a href='{job_url}'>Apply</a></td></tr>"
        )
    out += "</table>"
    return out

# Lower-ranked section ("Also Found") — now gets a cheap Gemini Flash Lite AI
# verdict (since geo-check was removed and Gemini quota freed up). Rendered with
# the same Match badge + AI Verdict layout as the top section, just slimmer
# columns (no Pay/Effort) to keep the email scannable.
LOWER_RANKED_LIMIT = 15


def _has_ai_verdict(df):
    """True if the dataframe carries AI-eval columns (match_percentage, ai_verdict)."""
    return df is not None and "match_percentage" in df.columns and "ai_verdict" in df.columns


def _prepare_lower_ranked(df, limit=LOWER_RANKED_LIMIT):
    """Filter, sort, and cap the lower-ranked frame for clean rendering.

    Drops:
      - pre_flagged_low_quality rows (reputation blacklist matches)
      - suspicious / scam rows (defensive — scraper.py already filters is_valid=False)

    Sort order:
      - When AI-evaluated: match_percentage DESC, weighted_score DESC as tiebreaker
      - Otherwise: weighted_score DESC, falling back to similarity
    Caps to `limit` rows.
    """
    if df is None or df.empty:
        return df

    out = df.copy()

    # Drop already-flagged spam — no value re-showing reputation hits.
    if "pre_flagged_low_quality" in out.columns:
        out = out[~out["pre_flagged_low_quality"].fillna(False).astype(bool)]
    if "suspicious" in out.columns:
        out = out[~out["suspicious"].fillna(False).astype(bool)]
    if "scam" in out.columns:
        out = out[~out["scam"].fillna(False).astype(bool)]

    if "match_percentage" in out.columns:
        out['_sort_pct'] = pd.to_numeric(out['match_percentage'].replace('N/A', -1), errors='coerce').fillna(-1)
        if "weighted_score" in out.columns:
            out['_sort_w'] = pd.to_numeric(out['weighted_score'], errors='coerce').fillna(0)
            out = out.sort_values(by=['_sort_pct', '_sort_w'], ascending=[False, False])
            out = out.drop(columns=['_sort_pct', '_sort_w'])
        else:
            out = out.sort_values('_sort_pct', ascending=False).drop(columns=['_sort_pct'])
    elif "weighted_score" in out.columns:
        out = out.sort_values("weighted_score", ascending=False)
    elif "similarity" in out.columns:
        out = out.sort_values("similarity", ascending=False)

    return out.head(limit)


def _format_score_pct(row):
    """Render the row's weighted_score as a percentage string (e.g. '72%').

    Used only for legacy frames that lack AI eval columns. Falls back to raw
    similarity * 100 if weighted_score is missing.
    """
    score = row.get("weighted_score")
    if score is None or (isinstance(score, float) and score != score):  # NaN
        score = row.get("similarity")
    if score is None or (isinstance(score, float) and score != score):
        return "—"
    try:
        return f"{int(round(float(score) * 100))}%"
    except (TypeError, ValueError):
        return "—"


def _render_lower_ranked_html(df, limit=LOWER_RANKED_LIMIT):
    """Compact, filtered table for the 'Also Found' email section."""
    df = _prepare_lower_ranked(df, limit=limit)
    if df is None or df.empty:
        return ""
    has_ai = _has_ai_verdict(df)
    out = "<table border='1' style='border-collapse: collapse; width: 100%;'>"
    if has_ai:
        out += "<tr><th>Title</th><th>Company</th><th>Location</th><th>Match</th><th>AI Verdict</th><th>Link</th></tr>"
    else:
        out += "<tr><th>Title</th><th>Company</th><th>Location</th><th>Score</th><th>Link</th></tr>"
    for _, row in df.iterrows():
        title = _suspicious_title(
            row.get("title", "N/A"),
            bool(row.get("suspicious", False)),
            bool(row.get("pre_flagged_low_quality", False)),
            bool(row.get("scam", False)),
        )
        company = row.get("company", "N/A")
        location = row.get("location", "Remote/Unspecified")
        job_url = row.get("job_url", "#")
        if has_ai:
            match_cell = _fmt_match_cell_html(row)
            verdict = _bolden_verdict_html(row.get("ai_verdict", ""))
            out += (
                f"<tr><td>{title}</td><td>{company}</td><td>{location}</td>"
                f"<td>{match_cell}</td><td>{verdict}</td><td><a href='{job_url}'>View</a></td></tr>"
            )
        else:
            score = _format_score_pct(row)
            out += (
                f"<tr><td>{title}</td><td>{company}</td><td>{location}</td>"
                f"<td>{score}</td><td><a href='{job_url}'>View</a></td></tr>"
            )
    out += "</table>"
    return out


def _render_lower_ranked_md(df, limit=LOWER_RANKED_LIMIT):
    df = _prepare_lower_ranked(df, limit=limit)
    if df is None or df.empty:
        return ""
    has_ai = _has_ai_verdict(df)
    if has_ai:
        out = "| Title | Company | Location | Match | AI Verdict | Link |\n"
        out += "|---|---|---|---|---|---|\n"
    else:
        out = "| Title | Company | Location | Score | Link |\n"
        out += "|---|---|---|---|---|\n"
    for _, row in df.iterrows():
        title = _suspicious_title(
            row.get("title", "N/A"),
            bool(row.get("suspicious", False)),
            bool(row.get("pre_flagged_low_quality", False)),
            bool(row.get("scam", False)),
        )
        company = row.get("company", "N/A")
        location = row.get("location", "Remote/Unspecified")
        job_url = row.get("job_url", "#")
        if has_ai:
            match_cell = _fmt_match_cell_md(row)
            verdict = _bolden_verdict_md(row.get("ai_verdict", ""))
            verdict = str(verdict).replace("|", "\\|")
            out += f"| {title} | {company} | {location} | {match_cell} | {verdict} | [View]({job_url}) |\n"
        else:
            score = _format_score_pct(row)
            out += f"| {title} | {company} | {location} | {score} | [View]({job_url}) |\n"
    return out


def _feedback_link_html():
    """Return the email's feedback-page link block, or empty string when unset.

    Reads FEEDBACK_PAGE_URL from the environment so each workflow can point
    at its own page (`feedback_global.html`, `feedback_local.html`) without
    leaking the URL into module code.
    """
    url = os.environ.get("FEEDBACK_PAGE_URL", "").strip()
    if not url:
        return ""
    return (
        f'<p style="margin: 6px 0 14px;">'
        f'<a href="{url}" style="color: #2563eb; font-weight: 600; text-decoration: none;">'
        f"Give feedback on today's jobs &rarr;</a> "
        f'<span style="color: #6b7280; font-size: 13px;">'
        f'(steers tomorrow\'s scoring)</span></p>'
    )


def _feedback_cta_html(url):
    """Tokenized per-run feedback CTA for the multi-user email (task W2).

    Unlike `_feedback_link_html` (legacy, env-driven, one shared page), this
    takes an explicit per-(user,run) URL minted by the runner. Table-based
    button so it renders in every email client. Returns '' when no URL.
    """
    if not url:
        return ""
    return (
        '<table role="presentation" cellpadding="0" cellspacing="0" '
        'style="margin: 10px 0 6px;"><tr><td '
        'style="background:#16a34a;border-radius:8px;">'
        f'<a href="{url}" style="display:inline-block;padding:10px 18px;'
        'color:#ffffff;font-weight:600;text-decoration:none;font-size:14px;">'
        "Rate today&rsquo;s matches &rarr;</a></td></tr></table>"
        '<div style="color:#6b7280;font-size:12px;margin:0 0 14px;">'
        "One tap per job &mdash; Applied / Not for me / Block &mdash; trains "
        "tomorrow&rsquo;s scoring. Private link, no sign-in, expires in 30 days.</div>"
    )


def _feedback_link_md():
    """Markdown equivalent of `_feedback_link_html` for the GitHub Issue body."""
    url = os.environ.get("FEEDBACK_PAGE_URL", "").strip()
    if not url:
        return ""
    return f"[Give feedback on today's jobs]({url}) — steers tomorrow's scoring.\n\n"


def format_email_html(internships_df, jobs_df, stats, lower_ranked_df=None,
                      feedback_url=None, min_match=0):
    """Generates the final HTML payload for the daily email.

    `lower_ranked_df` (A3) is an optional dataframe of jobs that survived
    filtering but didn't make the AI top-N — rendered as a compact summary
    so the long tail is visible without burning AI quota.

    `feedback_url` (W2, multi-user) is the tokenized per-(user,run) feedback
    page minted by multi_user_runner; when set it replaces the legacy
    env-driven `_feedback_link_html` block and adds a footer repeat.

    `min_match` is the user's chosen minimum-match preference (0 = unset). When
    set it BECOMES the display floor for the main tables, so a user who picks a
    threshold below the default 55 (e.g. 50) actually sees those 50-54% jobs
    instead of having them silently hidden by the hardcoded floor. Unset falls
    back to MATCH_DISPLAY_THRESHOLD (55) — the curated default for users who
    haven't expressed a preference.
    """
    internships_df = sort_by_match_percentage(internships_df.copy() if not internships_df.empty else pd.DataFrame())
    jobs_df = sort_by_match_percentage(jobs_df.copy() if not jobs_df.empty else pd.DataFrame())
    # Drop weak fits below the display floor — keeps the email focused on jobs
    # actually worth scanning. The user's own min-match preference, when set,
    # governs this floor so it can't be silently overridden by the 55 default.
    display_floor = min_match if (min_match and min_match > 0) else MATCH_DISPLAY_THRESHOLD
    internships_df = filter_by_match_threshold(internships_df, display_floor)
    jobs_df = filter_by_match_threshold(jobs_df, display_floor)

    # "AI Approved" must match the jobs actually listed below it, not the raw
    # pre-threshold total: a job that cleared validation but scored under the
    # display floor is hidden from the tables, so counting it here would make
    # the stat claim "3" while the reader sees 2. Count the displayed rows.
    shown_approved = len(internships_df) + len(jobs_df)

    html = "<h2>Automated AI Job Alerts</h2>"
    html += _feedback_cta_html(feedback_url) if feedback_url else _feedback_link_html()
    html += f"<div><b>Pipeline Stats:</b> Scraped: {stats['scraped']} &rarr; Filtered to: {stats['filtered']} &rarr; AI Approved: {shown_approved}</div>"
    html += (
        "<div style='color: #666; font-size: 12px; margin-top:4px;'>"
        "Match cell shows composite % (color-coded: "
        "<span style='background:#22c55e;color:#fff;padding:1px 6px;border-radius:4px;'>&ge;85</span> "
        "<span style='background:#eab308;color:#fff;padding:1px 6px;border-radius:4px;'>70-84</span> "
        "<span style='background:#ef4444;color:#fff;padding:1px 6px;border-radius:4px;'>&lt;70</span>) "
        "with sub-scores Tech / Experience / Logistics. "
        "🚨 = web-confirmed scam · 🚫 = blacklisted company · ⚠️ = AI-flagged suspicious.</div><hr>"
    )

    html += "<h3>🎓 Internships (AI & SWE)</h3>"
    if internships_df.empty:
        html += "<p>No relevant internships found today.</p>"
    else:
        html += _render_html_table(internships_df) + "<br>"

    html += "<h3>💼 Junior & Entry-Level Jobs (CV-Matched)</h3>"
    if jobs_df.empty:
        html += "<p>No relevant full-time jobs found today.</p>"
    else:
        html += _render_html_table(jobs_df)

    if lower_ranked_df is not None and not lower_ranked_df.empty:
        # _prepare_lower_ranked filters out blacklisted/suspicious rows AND caps
        # to 15, so the count we show is the count we actually render — not the
        # raw pre-filter total. Skip the section entirely when nothing survives
        # filtering (e.g. all lower-ranked rows were blacklisted spam).
        prepared = _prepare_lower_ranked(lower_ranked_df)
        if prepared is not None and not prepared.empty:
            has_ai = _has_ai_verdict(prepared)
            tag = "Gemini-evaluated" if has_ai else "no AI verdict"
            html += f"<br><h3>📋 Also Found ({len(prepared)} jobs — {tag})</h3>"
            if has_ai:
                html += "<div style='color: #666; font-size: 12px;'>Ranked below the Cerebras/Groq cutoff so screened by Gemini Flash Lite instead. Spam/suspicious companies are hidden here.</div>"
            else:
                html += "<div style='color: #666; font-size: 12px;'>Survived deterministic filters but ranked below the AI cutoff. Score = similarity weighted by region, trust, and role tier. Spam/suspicious companies are hidden here.</div>"
            html += _render_lower_ranked_html(lower_ranked_df)

    if feedback_url:
        # Footer repeat — after scrolling a long digest the reader shouldn't
        # have to hunt back to the top to give feedback.
        html += (
            f'<br><p style="margin: 12px 0;"><a href="{feedback_url}" '
            'style="color: #2563eb; font-weight: 600; text-decoration: none;">'
            "Rate today&rsquo;s matches &rarr;</a> "
            '<span style="color: #6b7280; font-size: 13px;">'
            "(one tap per job &mdash; steers tomorrow&rsquo;s scoring)</span></p>"
        )

    return _wrap_email_document(html, shown_approved)


# --- Deliverability helpers -------------------------------------------------
# Mail filters treat a bare HTML fragment (no doctype/head/body) as a spam
# signal, and an HTML-only message even more so. So every digest ships as a
# well-formed document AND as a plain-text alternative (see format_email_text).

def _wrap_email_document(body_html, shown_approved=0, preview=None):
    """Wrap the digest body in a valid, mobile-friendly HTML document.

    Includes a hidden preheader — the grey preview line mail clients show next
    to the subject. Without one they scrape the first visible text, which here
    was the pipeline-stats line (noise).
    """
    preheader = preview or (
        f"{shown_approved} match{'' if shown_approved == 1 else 'es'} scored against your CV today."
        if shown_approved
        else "Today's scan found no strong matches."
    )
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head>'
        '<meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<meta name="color-scheme" content="light dark">'
        "<title>Your job matches</title>"
        "</head>"
        '<body style="margin:0;padding:16px;background:#f6f7f9;'
        'font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif;'
        'color:#131c2a;line-height:1.5;">'
        '<div style="display:none;max-height:0;overflow:hidden;opacity:0;">'
        f"{preheader}</div>"
        f'<div style="max-width:900px;margin:0 auto;">{body_html}</div>'
        "</body></html>"
    )


def count_displayed_matches(internships_df, jobs_df, min_match=0):
    """How many jobs the digest will actually list, using the same floor the
    renderers use — so the subject line can never over-promise."""
    floor = min_match if (min_match and min_match > 0) else MATCH_DISPLAY_THRESHOLD
    total = 0
    for df in (internships_df, jobs_df):
        if df is not None and not df.empty:
            total += len(filter_by_match_threshold(df.copy(), floor))
    return total


def build_email_subject(match_count, today=None):
    """Subject for the daily digest.

    Deliberately varies by day and by count. The old subject was the literal
    string "Your Daily Job Alerts" on every single send — an identical
    subject repeating daily to the same recipient is a textbook bulk-mail
    pattern, and it also tells the reader nothing about whether it's worth
    opening.
    """
    stamp = (today or datetime.now(ZoneInfo("Asia/Jerusalem")).date()).strftime("%b %d")
    if match_count <= 0:
        return f"No strong matches today ({stamp})"
    if match_count == 1:
        return f"1 job matches your CV ({stamp})"
    return f"{match_count} jobs match your CV ({stamp})"


def _plain_match(row):
    """Match figure for the text digest: the AI composite when the row was
    AI-evaluated, otherwise the weighted similarity used by 'Also Found'."""
    pct = row.get("match_percentage")
    if pct is not None and str(pct).strip() not in ("", "N/A", "nan"):
        try:
            return f"{int(round(float(pct)))}%"
        except (TypeError, ValueError):
            pass
    return _format_score_pct(row)


def _plain_rows(df):
    """One readable text block per job — no markdown pipes, no HTML."""
    out = ""
    for _, row in df.iterrows():
        title = _suspicious_title(
            row.get("title", "N/A"),
            bool(row.get("suspicious", False)),
            bool(row.get("pre_flagged_low_quality", False)),
            bool(row.get("scam", False)),
        )
        company = row.get("company", "N/A")
        location = row.get("location", "Remote/Unspecified")
        pct = _plain_match(row)
        comp = row.get("compensation", "Not stated")
        verdict = str(row.get("ai_verdict", "") or "").strip()
        url = row.get("job_url", "")
        out += f"* {title} — {company} ({location})\n"
        out += f"  Match {pct} · Pay: {comp}\n"
        if verdict:
            out += f"  {verdict}\n"
        if url:
            out += f"  {url}\n"
        out += "\n"
    return out


def format_email_text(internships_df, jobs_df, stats, lower_ranked_df=None,
                      feedback_url=None, min_match=0):
    """Plain-text twin of format_email_html.

    Every multipart message should carry a text/plain alternative: HTML-only
    mail is a well-known spam signal, and this is what plain-text clients,
    screen readers, and watches actually render.
    """
    internships_df = sort_by_match_percentage(
        internships_df.copy() if not internships_df.empty else pd.DataFrame())
    jobs_df = sort_by_match_percentage(
        jobs_df.copy() if not jobs_df.empty else pd.DataFrame())
    display_floor = min_match if (min_match and min_match > 0) else MATCH_DISPLAY_THRESHOLD
    internships_df = filter_by_match_threshold(internships_df, display_floor)
    jobs_df = filter_by_match_threshold(jobs_df, display_floor)
    shown_approved = len(internships_df) + len(jobs_df)

    text = "AUTOMATED AI JOB ALERTS\n=======================\n\n"
    text += (f"Scraped {stats['scraped']}, filtered to {stats['filtered']}, "
             f"{shown_approved} match{'' if shown_approved == 1 else 'es'} for you.\n\n")
    if feedback_url:
        text += f"Rate today's matches (steers tomorrow's scoring):\n{feedback_url}\n\n"

    text += "INTERNSHIPS (AI & SWE)\n----------------------\n"
    text += _plain_rows(internships_df) if not internships_df.empty else "No relevant internships found today.\n\n"

    text += "JUNIOR & ENTRY-LEVEL JOBS (CV-MATCHED)\n--------------------------------------\n"
    text += _plain_rows(jobs_df) if not jobs_df.empty else "No relevant full-time jobs found today.\n\n"

    if lower_ranked_df is not None and not lower_ranked_df.empty:
        prepared = _prepare_lower_ranked(lower_ranked_df)
        if prepared is not None and not prepared.empty:
            text += f"ALSO FOUND ({len(prepared)} jobs)\n----------\n"
            text += _plain_rows(prepared)

    text += "--\nYou receive this because you signed up for Job Alerts.\n"
    text += "Manage delivery or pause these emails in your preferences.\n"
    return text

def _role_excerpt(row):
    """Quote a short responsibility from complete posting text, never from a search preview."""
    from pipeline.core_posting import clean_description
    if row.get("description_quality") not in {"source", "verified"}:
        return ""
    body = clean_description(row.get("description"))
    candidates = []
    for line in re.split(r"\n+|(?<=[.!?])\s+", body[:12000]):
        line = " ".join(line.strip(" •-*#\t").split())
        if len(line) < 28 or re.search(
            r"https?://|@|equal opportunity|reasonable accommodation|privacy policy|apply now|"
            r"cookie policy|all qualified applicants|about (our company|us)\b", line, re.I
        ):
            continue
        duty = bool(re.search(
            r"\byou(?:'ll|’ll| will| would)|\bresponsible for\b|"
            r"^(?:build|develop|create|design|maintain|implement|support|collaborate|"
            r"manage|deliver|test|analy[sz]e|work with|lead|write|assist|monitor|research)\b", line, re.I
        ))
        candidates.append((duty, line))
        if duty:
            break
    if not candidates:
        return ""
    excerpt = max(candidates, key=lambda c: c[0])[1]
    return excerpt if len(excerpt) <= 220 else excerpt[:220].rsplit(" ", 1)[0] + "…"


def _fit_badge(row):
    def percent(key):
        try:
            value = float(row.get(key))
        except (TypeError, ValueError):
            return ""
        return f"{round(value)}%" if 0 <= value <= 100 else ""

    score = percent("match_percentage")
    if not score:
        return "CV fit unavailable"
    label = "CV fit" if row.get("has_cv_evidence") else "Estimated CV fit"
    parts = [f"{label} {score}"]
    for key, name in (("tech_fit", "Tech"), ("experience_fit", "Experience")):
        if value := percent(key):
            parts.append(f"{name} {value}")
    return " · ".join(parts)


def _location_groups(jobs):
    """Group only first-party variants within one digest section.

    Each requisition keeps its own eligibility, score and link. A duplicate
    city is ambiguous, so keep the original order and separate cards then.
    """
    from urllib.parse import urlsplit
    from pipeline.core_match import posting_key, text

    keys, groups = [], {}
    for index, row in enumerate(jobs):
        key = index
        title = text(row.get("title")) or "Job opening"
        company = text(row.get("company"))
        location = text(row.get("location"))
        source = text(row.get("source"))
        link = posting_key(row.get("job_url"))
        if source.startswith("ats_") and text(row.get("title")) and company and location and urlsplit(link).path:
            city = location.split(",")[0].strip()
            title = re.sub(rf"\s+(?:[-–—|]\s*{re.escape(city)}|\({re.escape(city)}\))$",
                           "", title, flags=re.I)
            site = urlsplit(link)
            key = (source, site.netloc, site.path.split("/")[1], company.casefold(), title.casefold(),
                   text(row.get("job_type")), text(row.get("hiring_route")), text(row.get("logistics_fit")))
        keys.append((key, title))
        groups.setdefault(key, []).append(row)
    ambiguous = {key for key, group in groups.items()
                 if len({text(r.get("location")).casefold() for r in group}) < len(group)}
    for (key, title), row in zip(keys, jobs):
        group = groups[key]
        if len(group) == 1 or key in ambiguous:
            yield text(row.get("title")) or "Job opening", [row]
        elif group[0] is row:
            yield title, group


def format_match_digest(matches, leads, feedback_url=None, today=None, *, saved_count=None, min_match=0):
    """Render the same evidence and URLs in mobile-friendly HTML and plain text."""
    from html import escape
    from pipeline.core_match import is_internship, posting_key, text

    # Preserve ranking within each group. Review leads never become matches
    # solely because their listed workplace is compatible.
    from pipeline.retrieval import still_hiring_label
    fresh = [r for r in matches if not still_hiring_label(r)]
    open_matches = [r for r in matches if still_hiring_label(r)]
    open_leads = [r for r in leads if still_hiring_label(r)]
    located, uncertain = [], []
    for lead in leads:
        if still_hiring_label(lead):
            continue
        bucket = located if lead.get("logistics_fit") in (75, 100) else uncertain
        bucket.append(lead)
    sections = (
        ("Internships", [r for r in fresh if is_internship(r)]),
        ("Jobs", [r for r in fresh if not is_internship(r)]),
        ("Still hiring · Matches", open_matches),
        ("Worth checking · Workplace identified", located),
        ("Still hiring · Worth checking", open_leads),
        ("Worth checking · Verify hiring location", uncertain),
    )
    count = len(matches)
    stamp = (today or datetime.now(ZoneInfo("Asia/Jerusalem")).date()).strftime("%b %d")
    subject = (
        f"{count} job match{'es' if count != 1 else ''} · {stamp}" if count
        else f"{len(leads)} job lead{'s' if len(leads) != 1 else ''} to check · {stamp}"
    )
    introduction = (
        f"{count} posting{'s' if count != 1 else ''} with location evidence and CV overlap."
        if count else "Today's scan found leads that need a closer look."
    )
    if count and leads:
        subject = subject.replace(" · ", f" + {len(leads)} review lead{'s' if len(leads) != 1 else ''} · ", 1)
    shown = count + len(leads)
    if saved_count and saved_count > shown:
        introduction += f" Showing {shown} of {saved_count} saved jobs at your {min_match}% email minimum. Other leads remain on your dashboard."
    introduction += " CV fit estimates skills and experience. Check eligibility separately."
    plain = ["JOB ALERTS", introduction]
    body = [f'<h1 style="font-size:25px;margin:0 0 6px;color:#142438">Job Alerts</h1>'
            f'<p style="margin:0 0 20px;color:#435569">{escape(introduction)}</p>']
    for heading, jobs in sections:
        if not jobs:
            continue
        body.append(f'<h2 style="margin:23px 0 10px;font-size:19px;color:#142438">{heading}</h2>')
        plain.append(f"\n{heading.upper()}")
        for title, variants in _location_groups(jobs):
            plain.append(f"\n{title}")
            body.append(
                '<div style="background:#ffffff;border:1px solid #dbe4ee;border-radius:12px;'
                'padding:16px;margin:0 0 10px;color:#142438;">'
                f'<h3 style="font-size:17px;margin:0 0 4px">{escape(title)}</h3>'
            )
            for row in variants:
                line = " · ".join(filter(None, (text(row.get("company")), text(row.get("location")))))
                excerpt = _role_excerpt(row)
                note = text(row.get("match_note"))
                if note == "The CV fit needs a closer look.":
                    note = "No direct CV overlap verified."
                details = [
                    still_hiring_label(row),
                    text(row.get("eligibility_note")),
                    f"From the posting · {excerpt}" if excerpt else "",
                    text(row.get("gap_note")),
                    note,
                    text(row.get("compensation")) if row.get("compensation") != "Not stated" else "",
                ]
                details = list(filter(None, details))
                url = text(row.get("verified_posting_url")) or text(row.get("job_url"))
                if url.startswith("https://remotefirstjobs.com/"):
                    details.append("Source: Remote First Jobs")
                actionable = bool(posting_key(url))
                badge = _fit_badge(row)
                if jobs is uncertain:
                    badge = "Location unconfirmed · " + badge
                elif jobs is located or jobs is open_leads:
                    badge = "Review requirements · " + badge
                action = "Employer careers page" if row.get("source") == "careers_page" else "View posting"
                plain.extend((line, badge, *details))
                if actionable:
                    plain.append(url)
                body.append(
                    f'<p style="font-size:12px;font-weight:bold;color:#116051;margin:12px 0 4px">{badge}</p>'
                    f'<p style="font-size:13px;color:#435569;margin:0 0 9px">{escape(line)}</p>'
                    + "".join(f'<p style="font-size:14px;margin:4px 0">{escape(item)}</p>' for item in details)
                    + (f'<p style="margin:10px 0 0"><a style="color:#15447c;font-weight:bold" '
                       f'href="{escape(url, quote=True)}">{action}</a></p>' if actionable else "")
                )
            body.append("</div>")
    if feedback_url and posting_key(feedback_url):
        feedback_label = "Rate your matches" if count else "Rate these leads"
        body.append(f'<p><a href="{escape(feedback_url, quote=True)}">{feedback_label}</a></p>')
        plain.extend((f"\n{feedback_label}", feedback_url))
    footer = "You can pause these emails in your preferences."
    body.append(f'<p style="font-size:12px;color:#435569;margin-top:20px">{footer}</p>')
    plain.extend(("\n" + footer, ""))
    return _wrap_email_document("".join(body), count, preview=introduction), "\n".join(plain), subject


def send_email(subject, html_content, email_settings):
    """Dispatches the HTML email via Gmail SMTP."""
    sender_email = os.environ.get("SENDER_EMAIL")
    app_password = os.environ.get("EMAIL_APP_PASSWORD")
    
    if not sender_email or not app_password:
        logger.error("SENDER_EMAIL or EMAIL_APP_PASSWORD environment variables are not set.")
        return

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = sender_email
    msg["To"] = ", ".join(email_settings["receiver_emails"])

    msg.attach(MIMEText(html_content, "html"))

    try:
        with smtplib.SMTP_SSL(email_settings["smtp_server"], email_settings["smtp_port"]) as server:
            server.login(sender_email, app_password)
            server.send_message(msg)
        logger.info("Email sent successfully.")
    except Exception as e:
        logger.error("Failed to send email: %s", e)

def _render_md_table(df):
    """Render one section's table in Markdown with the rich schema."""
    out = "| Title | Company | Location | Match | Pay | Effort | AI Verdict | Link |\n"
    out += "|---|---|---|---|---|---|---|---|\n"
    for _, row in df.iterrows():
        title = _suspicious_title(
            row.get("title", "N/A"),
            bool(row.get("suspicious", False)),
            bool(row.get("pre_flagged_low_quality", False)),
            bool(row.get("scam", False)),
        )
        company = row.get("company", "N/A")
        location = row.get("location", "Remote/Unspecified")
        match_cell = _fmt_match_cell_md(row)
        comp = row.get("compensation", "Not stated")
        effort = row.get("effort", "unknown")
        verdict = _bolden_verdict_md(row.get("ai_verdict", ""))
        job_url = row.get("job_url", "#")
        # Escape pipes inside cells so the markdown table doesn't break.
        verdict = str(verdict).replace("|", "\\|")
        out += f"| {title} | {company} | {location} | {match_cell} | {comp} | {effort} | {verdict} | [Apply]({job_url}) |\n"
    return out

def format_github_markdown(internships_df, jobs_df, stats, lower_ranked_df=None):
    """Generates Markdown formatting for a GitHub Issue payload."""
    internships_df = sort_by_match_percentage(internships_df.copy() if not internships_df.empty else pd.DataFrame())
    jobs_df = sort_by_match_percentage(jobs_df.copy() if not jobs_df.empty else pd.DataFrame())
    # Same display floor as the email — keep both outputs consistent.
    internships_df = filter_by_match_threshold(internships_df)
    jobs_df = filter_by_match_threshold(jobs_df)

    # Count the rows actually shown, not the raw pre-threshold total, so the
    # "AI Approved" stat matches the tables below it (see format_email_html).
    shown_approved = len(internships_df) + len(jobs_df)

    md = "## Automated AI Job Alerts\n\n"
    md += _feedback_link_md()
    md += f"**Pipeline Stats:** Scraped: {stats['scraped']} &rarr; Filtered to: {stats['filtered']} &rarr; AI Approved: {shown_approved}\n\n"
    md += "_Match shows composite % with sub-scores Tech / Experience / Logistics. 🚨 = web-confirmed scam · 🚫 = blacklisted · ⚠️ = AI-suspicious._\n\n---\n\n"

    md += "### 🎓 Internships (AI & SWE)\n\n"
    if internships_df.empty:
        md += "No relevant internships found today.\n\n"
    else:
        md += _render_md_table(internships_df) + "\n"

    md += "### 💼 Junior & Entry-Level Jobs (CV-Matched)\n\n"
    if jobs_df.empty:
        md += "No relevant full-time jobs found today.\n\n"
    else:
        md += _render_md_table(jobs_df)

    if lower_ranked_df is not None and not lower_ranked_df.empty:
        prepared = _prepare_lower_ranked(lower_ranked_df)
        if prepared is not None and not prepared.empty:
            has_ai = _has_ai_verdict(prepared)
            tag = "Gemini-evaluated" if has_ai else "no AI verdict"
            md += f"\n\n### 📋 Also Found ({len(prepared)} jobs — {tag})\n\n"
            if has_ai:
                md += "_Ranked below the Cerebras/Groq cutoff so screened by Gemini Flash Lite instead. Spam/suspicious companies are hidden here._\n\n"
            else:
                md += "_Survived deterministic filters but ranked below the AI cutoff. Score = similarity weighted by region, trust, and role tier. Spam/suspicious companies are hidden here._\n\n"
            md += _render_lower_ranked_md(lower_ranked_df)

    return md

def create_github_issue(title, body, repo=None, token=None):
    """Posts a new GitHub Issue with the collected jobs.

    `repo` (in `owner/name` form) and `token` (a PAT or GitHub Actions token)
    can be passed explicitly to route the issue to a different repository
    (e.g. the private logs repo). When omitted they fall back to the
    `GITHUB_REPOSITORY` and `GITHUB_TOKEN` environment variables that
    GitHub Actions sets automatically.
    """
    token = token or os.environ.get("GITHUB_TOKEN")
    repo = _normalize_repo(repo or os.environ.get("GITHUB_REPOSITORY"))

    if not token or not repo:
        logger.error("No GitHub token/repo available for issue creation.")
        return

    url = f"https://api.github.com/repos/{repo}/issues"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github.v3+json"
    }
    data = {"title": title, "body": body}

    try:
        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status()
        logger.info("GitHub Issue created in %s: %s", repo, response.json().get('html_url'))
    except Exception as e:
        logger.error("Failed to create GitHub Issue in %s: %s", repo, e)

def cleanup_old_github_issues(days_old=5, repo=None, token=None):
    """Closes managed bot-issues older than `days_old` calendar days.

    `repo` and `token` follow the same override pattern as `create_github_issue`:
    explicit args win; otherwise fall back to GITHUB_REPOSITORY / GITHUB_TOKEN.
    Lets the caller sweep the private logs repo AND the legacy public repo
    by calling this function twice with different `(repo, token)` pairs.
    """
    token = token or os.environ.get("GITHUB_TOKEN")
    repo = _normalize_repo(repo or os.environ.get("GITHUB_REPOSITORY"))

    if not token or not repo:
        return

    url = f"https://api.github.com/repos/{repo}/issues?state=open&per_page=100"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github.v3+json"
    }
    
    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        issues = response.json()

        now = datetime.now(timezone.utc)
        closed_count = 0
        for issue in issues:
            title = issue.get("title", "")
            if not any(title.startswith(prefix) for prefix in MANAGED_ISSUE_TITLE_PREFIXES):
                continue
            created_at_str = issue.get("created_at")
            if not created_at_str:
                continue
            created_at = datetime.strptime(created_at_str, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            # Compare CALENDAR days, not 24-hour periods. An issue from May 8 should
            # count as 5 days old on May 13 regardless of clock time.
            age_days = (now.date() - created_at.date()).days
            if age_days >= days_old:
                issue_num = issue.get("number")
                logger.info("Closing old issue #%s '%s' in %s (Age: %d days)", issue_num, title, repo, age_days)
                patch_url = f"https://api.github.com/repos/{repo}/issues/{issue_num}"
                requests.patch(patch_url, headers=headers, json={"state": "closed"})
                closed_count += 1
        logger.info("GitHub cleanup done in %s. Closed %d stale issue(s).", repo, closed_count)

    except Exception as e:
        logger.error("Failed to cleanup old GitHub issues: %s", e)
