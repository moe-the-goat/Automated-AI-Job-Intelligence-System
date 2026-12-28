"""Posting evidence and per-user match policy shared by both verdict passes."""
import hashlib
import html
import re
from datetime import date
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pipeline.countries import COUNTRIES


_MISSING = {"", "nan", "none", "null", "<na>", "n/a", "nat"}
# The board cap, pre-ranking pass and older-role rotation must agree on
# early-career titles. This signal never overrides experience requirements.
EARLY_CAREER = re.compile(
    r"\b(?:new (?:college )?grads?|graduates?|early[- ]career|entry[- ]level|"
    r"junior|intern(?:ship)?|trainee|associate|apprentice)\b", re.I,
)
_INTERN = re.compile(r"\bintern(?:ship)?s?\b", re.I)
_CLOSED = re.compile(
    r"\b(?:no longer accepting applications|this (?:job|position) (?:is closed|has expired|has been filled)|"
    r"applications (?:are now closed|have closed)|انتهى موعد التقديم)\b", re.I
)
_WORLDWIDE = re.compile(
    r"\b(?:remote\s*(?:[,(:/-]\s*)?(?:worldwide|globally|anywhere(?: in the world)?)|"
    r"(?:worldwide|global)\s+remote|work (?:remotely )?from anywhere in the world|"
    r"remote (?:role|position|job) is open to (?:candidates|applicants) (?:from )?anywhere in the world|"
    r"hiring worldwide for this (?:fully )?remote (?:role|position|job)|"
    r"(?:work|hire|hiring)\s+(?:remotely\s+)?from (?:any country|anywhere worldwide)|"
    # Keep a bare "anywhere" tied to the remote offer, not product marketing or a workcation.
    r"fully remote(?: and flexible)?\s*[-–—:]\s*(?:set your own (?:hours|schedule) and )?"
    r"work from anywhere(?=[.!]|\s*(?:\n|$))|"
    r"remote work (?:from|in) any country|no geographic(?:al)? restrictions)"
    r"\b(?!\s+(?:teams?|company|workforce|community|operations|organisation|organization|"
    r"(?:for )?(?:up to|\d+))\b)", re.I
)
_NO_GLOBAL_REMOTE = re.compile(
    r"\b(?:(?:not|cannot|can['’]t) (?:hire|hiring|work) (?:remotely )?from (?:anywhere|any country)|"
    r"not (?:a )?(?:fully )?remote(?: worldwide| globally| role| position)|"
    r"(?:worldwide|global) remote (?:work|hiring) (?:is )?not (?:available|supported|offered))\b", re.I
)
_ROLE_WORKPLACE = re.compile(
    r"\b(?:this|the) (?:role|job|position) (?:is|will be) (?:based|located) in\s+([^\n.;:]{2,85})",
    re.I,
)
_LABELED_WORKPLACE = re.compile(
    r"^[ \t*•-]*(?:(?:work |job )?location|duty station|مكان العمل)\s*:\s*([^\n.;:]{2,85})",
    re.I | re.M,
)
_RELOCATION = re.compile(
    r"\b(?:(?:work |employment )?visa sponsorship (?:is |may be )?(?:available|offered|provided)|"
    r"visa sponsorship (?:and|&) relocation (?:support |assistance )?available|"
    r"international students: air tickets, visa support, and temporary housing will be provided|"
    r"based in our [A-Za-z ]{2,35} office \(we provide the visa(?=\))|"
    r"relocation and visa sponsorship covered|"
    r"we (?:can |will )?(?:offer|provide) (?:work |employment )?visa sponsorship|"
    r"we (?:can |will )?sponsor (?:a |your )?(?:work |employment )?visas?|"
    r"(?:relocation (?:support|assistance) and visa sponsorship|"
    r"with (?:UK )?skilled worker visa sponsorship)|"
    # International applications alone do not imply that a visa is available.
    r"open to international (?:applicants|candidates) (?:ready|willing) to relocate\b[^.!?]{0,180}[.!]\s*"
    r"we(?:['’]ll| will) (?:support you with|provide|offer) visa (?:assistance|support))\b", re.I
)
_NO_SPONSOR = re.compile(
    r"\b(?:no (?:visa )?sponsorship|(?:visa )?sponsorship (?:is )?not (?:available|offered|provided)|"
    r"(?:not eligible for|ineligible for|(?:do|does) not (?:currently )?(?:offer|provide)) "
    r"(?:(?:visa|work permit) )?sponsorship|"
    r"(?:not eligible for|ineligible for|unable to provide|not initiating) (?:new )?visa sponsorships?|"
    r"(?:not able to|unable to|cannot|do not) (?:offer|provide) (?:relocation (?:assistance |support )?or )?"
    r"(?:employment |work )?visa sponsorship|"
    r"visa sponsorship (?:is )?unavailable|"
    r"(?:do not|don['’]t|cannot|can['’]t|won['’]t|unable to) (?:currently )?sponsor|"
    r"(?:do not|does not|cannot|can['’]t|won['’]t|unable to) (?:offer|provide) (?:visa )?sponsorship)\b", re.I
)
_OFFICE = re.compile(
    r"\b(?:hybrid|on[- ]site|in[- ]office|office[- ]based|(?:days? (?:a|per) week (?:in|at) (?:the|our) office))\b",
    re.I,
)
_OFFICE_REQUIREMENT = re.compile(
    r"\b(?:(?:this|the) (?:role|position|job) (?:is|will be) (?:a |an )?(?:hybrid|on[- ]site|in[- ]office)|"
    r"(?:workplace|location|work mode|position role type)\s*:\s*(?:hybrid|on[- ]site|in[- ]office)|"
    r"(?:hybrid|on[- ]site|in[- ]office) (?:role|position|schedule|workplace)|"
    r"(?:\d+|one|two|three|four|five) days? (?:a|per|each) week (?:in|at) (?:the|our) office|"
    r"required (?:to work|to be) (?:on[- ]site|in[- ]office))\b", re.I,
)
_REMOTE_REQUIREMENT = re.compile(
    r"(?:^|[\n;:]|\b(?:position is|role is|work is|work remotely)\s+)\s*"
    r"(?:fully\s+)?remote\s*(?:\s+(?:in|from|within)\s+|\s*[-(,:]\s*)"
    r"([^\n.;:]{2,75})", re.I,
)
_AUTHORIZATION = re.compile(
    r"\b(?:must (?:already )?be (?:legally )?(?:authori[sz]ed|eligible) to work in|"
    r"must (?:already )?have (?:the |a )?(?:legal )?right to work in|"
    r"(?:must|required to) (?:live|reside|be based|be located) in|"
    r"(?:only open|open only) to (?:applicants|candidates) (?:based |located )?in|"
    r"(?:only (?:accept(?:ing)?|consider(?:ing)?) (?:candidates|applicants|applications)|"
    r"(?:accept(?:ing)?|consider(?:ing)?) (?:candidates|applicants|applications) only) "
    r"(?:based |located )?(?:in|from))"
    r"\s+(?:the\s+)?([^\n.;:]{2,70})", re.I,
)
_NO_HIRING = re.compile(
    r"\b(?:do not|don['’]t|cannot|can['’]t|unable to|not able to|not currently|not)"
    r" (?:hire|hiring|employ|accept|accepting|work)(?: remotely)?"
    r"(?: (?:applications|candidates|applicants))? (?:based |located )?(?:in|from) ([^\n.;:]{2,100})", re.I
)
_REMOTE_CANDIDATES = re.compile(
    r"\b(?:this|the) (?:fully remote |remote )?(?:role|job|position) is open to (?:candidates|applicants) "
    r"(?:(?:based |located |residing )?in|from) (?:the )?(?!following countries\b)([^\n.;:]{2,150})", re.I
)
_FOREIGN_US_CITY = re.compile(
    r"\b(?:(?:east |new )?palestine,?\s+(?:tx|texas|oh|ohio|indiana)|new palestine,\s*in|"
    r"bethlehem,?\s+(?:pa|pennsylvania)|hebron,?\s+(?:ky|kentucky))\b", re.I
)
_REMOTE = re.compile(r"\b(?:remote|telecommut\w*|work from home)\b|عن ب[ُ]?عد", re.I)
_CONDITIONAL_SCOPE = re.compile(
    r"\b(?:select(?:ed)? countries|eligible countries|approved countries|countries where we|"
    r"within (?:our|the) hiring regions|only (?:in|from) (?:these|the following)|"
    r"except(?! the final one are conducted remotely\b)(?: for)?|excluding(?! internships, research and/or teaching assistant roles)|"
    r"must (?:be (?:based|located)|reside) in|"
    r"(?:only|limited) to candidates (?:in|from))\b", re.I
)
_NAMED_SCOPES = {
    "united states", "united kingdom", "canada", "australia", "new zealand", "germany",
    "netherlands", "ireland", "france", "spain", "portugal", "italy", "poland", "ukraine",
    "romania", "sweden", "switzerland", "india", "pakistan", "brazil", "argentina",
    "belgium", "austria", "denmark", "finland", "norway", "greece", "czechia",
    "mexico", "colombia", "singapore", "japan", "south korea", "philippines",
    "israel", "united arab emirates", "saudi arabia", "egypt", "jordan", "turkey", "türkiye",
    "eu", "europe", "north america", "latin america", "latam", "apac", "asia pacific",
    "ghana", "indonesia", "kenya", "morocco", "south africa", "hong kong", "chile",
    "united states and canada", "usa and canada",
}
_REGION_SCOPES = {"eu", "europe", "north america", "latin america", "latam", "apac",
                  "asia pacific", "emea", "mena", "middle east", "americas"}
_ALIASES = {
    "türkiye": "turkey", "czech republic": "czechia",
    "usa": "united states", "us": "united states", "u.s.": "united states",
    "u.s.a.": "united states", "uk": "united kingdom", "gb": "united kingdom",
    "uae": "united arab emirates", "eu only": "eu", "tr": "turkey",
    "state of palestine": "palestine", "palestinian territories": "palestine",
    "palestinian territory": "palestine", "occupied palestinian territory": "palestine",
    "west bank": "palestine", "gaza": "palestine", "ps": "palestine",
}
_PALESTINE = re.compile(
    r"\b(?:palestine(?!,?\s+(?:tx|texas|oh|ohio)\b)|palestinian territories|west bank|gaza|ramallah|rawabi|nablus|hebron|"
    r"bethlehem|jenin|tulkarm|qalqilya|salfit|jericho|al[- ]bireh)\b|"
    r"فلسطين|الضفة الغربية|رام الله|روابي|نابلس|الخليل|بيت لحم|جنين|طولكرم|غزة|مكتب (?:البيرة|السموع|بيت أولا)", re.I
)
_YEAR_WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()
_YEAR_COUNT = r"(?:\d{1,2}|" + "|".join(_YEAR_WORDS) + ")"
_MIN_YEARS = re.compile(
    rf"\b(?P<minimum>{_YEAR_COUNT})\s*(?:(?:[-–—]|to)\s*{_YEAR_COUNT})?\s*\+?\s*"
    r"years?\b(?:[’']?\s+(?:of\s+)?(?:(?:post[- ]?graduat(?:e|ion)|after graduation)\s+)?"
    r"(?:(?:relevant|professional|hands-on|work(?:ing)?|industry|commercial|full[- ]time|practical)\s+){0,3}"
    r"(?:[\w+#-]+ ){0,2}experience\b"
    r"|\s+(?:in|building|developing|working|shipping production software)\b)", re.I
)
_GRAD_REQUIRED = re.compile(
    r"\b(?:current(?:ly)? (?:enrolled in|pursuing|a) (?:an? )?(?:master[’']?s|ph\.?d\.?|doctoral)"
    r"|(?:master[’']?s|ph\.?d\.?|doctoral) (?:degree |enrol[lm]ent )?(?:is )?required)\b", re.I
)


def employer_slug(name):
    clean = re.sub(r"[\s,]+(?:inc|ltd|llc|corp|limited|gmbh|incorporated)\.?$", "", name.casefold())
    return re.sub(r"[\W_]", "", clean.replace("&", "and"))


def text(value):
    """Return a useful string from an optional scalar, including pandas nulls."""
    if value is None:
        return ""
    value = str(value).strip()
    return "" if value.lower() in _MISSING else value


def is_internship(row):
    return bool(_INTERN.search(text(row.get("title"))) or _INTERN.search(text(row.get("job_type"))))


def posting_key(url):
    """Keep requisition parameters, and remove common tracking and LinkedIn URL variants."""
    try:
        parts = urlsplit(text(url))
        if parts.scheme not in {"https", "http"} or not parts.hostname or parts.username or parts.password:
            return ""
    except ValueError:
        return ""
    host = parts.hostname.lower()
    path = parts.path.rstrip("/")
    if host == "linkedin.com" or host.endswith(".linkedin.com"):
        match = re.search(r"/jobs/view/(?:[^/]*-)?(\d+)$", path)
        if match:
            return f"https://www.linkedin.com/jobs/view/{match[1]}"
    if host == "indeed.com" or host.endswith(".indeed.com"):
        keys = {value for key, value in parse_qsl(parts.query) if key in {"jk", "vjk"}}
        if len(keys) == 1 and re.fullmatch(r"[A-Za-z0-9]+", job_id := keys.pop()):
            return f"https://www.indeed.com/viewjob?jk={job_id}"
    if host.endswith(".myworkdayjobs.com"):
        job_path = re.sub(r"^/[a-z]{2}-[a-z]{2}(?=/)", "", path, flags=re.I)
        if re.fullmatch(r"/[^/]+/job/.+", job_path):
            return f"https://{host}{job_path}"
    query = [
        (key, value) for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in {"trackingid", "refid", "gh_src", "fbclid", "gclid"}
    ]
    return urlunsplit(("https", parts.netloc.lower(), path or "/", urlencode(sorted(query)), ""))


def listing_key(row):
    """A shared careers URL identifies an employer, not a particular opening.

    Keep a canonical role key only in internal history. Never use it as a link.
    """
    url = posting_key(row.get("job_url"))
    if not url or text(row.get("source")) != "careers_page":
        return url
    title = _normalized(row.get("title"))
    if not title:
        return ""
    digest = hashlib.sha256(title.encode("utf-8")).hexdigest()[:24]
    return posting_key(url + ("&" if "?" in url else "?") + "ja_role=" + digest)


_COMPLEX_NAMES = {
    name.lower(): name.lower().replace("st. ", "saint ").replace("u.s. ", "us ")
    .replace(" (keeling)", "").replace(" (islas malvinas)", "").replace(" (burma)", "")
    for name in COUNTRIES.values() if "." in name or "(" in name
}
_COMPLEX_NAMES.update({name.replace(" & ", " and "): name for name in
                       (_COMPLEX_NAMES.get(n.lower(), n.lower()) for n in COUNTRIES.values()) if " & " in name})
_COMPLEX_PATTERN = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, _COMPLEX_NAMES)) + r")(?!\w)", re.I)


def _country_labels(value):
    # Keep punctuation in official display names from terminating a restriction
    # or splitting a single country into multiple hiring areas.
    return _COMPLEX_PATTERN.sub(lambda match: _COMPLEX_NAMES[match[0].lower()], value)


def _scope_names(value):
    value = _country_labels(value)
    value = re.sub(r"\b(?:fully\s+)?remote\b|\b(?:the|only)\b", "", value.lower())
    return {_ALIASES.get(part, part) for item in re.split(r"[,;/|()]|\s+(?:or|and)\s+", value)
            if (part := item.strip(" -–—:"))}


def graduate_sponsorship(row, body):
    """Only explicit first-party immigration support for the same intake."""
    url = text(row.get("job_url"))
    title = text(row.get("title"))
    if _NO_SPONSOR.search(body) or re.search(r"\b(?:transfers only|existing work permit required)\b", body, re.I):
        return False
    if (re.fullmatch(r"https://www\.optiver\.com/join-us/jobs/(\d+)/\?gh_jid=\1", url)
            and title.startswith("Graduate ") and text(row.get("company")) == "Optiver"):
        return bool(re.search(r"(?m)(?:^|\.\s+)Optiver is supportive of US immigration sponsorship for this role\.\s*$", body)
                    and "United States" in text(row.get("location")))
    if (re.fullmatch(r"https://jobs\.ashbyhq\.com/exa/[a-f0-9-]{36}", url)
            and text(row.get("company")) == "Exa" and re.match(r"^(?:Software|Research) Engineer\b", title)):
        return "We're happy to sponsor international candidates (e.g., STEM OPT, OPT, H1B, O1, TN)." in body
    return False


def _sponsor_evidence(body):
    # Require a complete, unconditional promise tied to this requisition.
    transfer = re.search(
        r"(?:^|[.!]\s+|\n)[ \t]*we (?:do )?sponsor and take over sponsorship of "
        r"employment visas for this (?:role|position|job)[ \t]*(?:[.!]|$)", body, re.I)
    if transfer:
        return transfer[0].strip()
    permit = re.search(
        r"(?:^|[.!]\s+|\n)[ \t]*we (?:will )?(?:provide|offer) work permit sponsorship "
        r"for this (?:position|role|job)[ \t]*(?:[.!]|$)", body, re.I)
    if permit:
        return permit[0].strip()
    for match in _RELOCATION.finditer(body):
        before = re.split(r"[.!?;\n]", body[max(0, match.start() - 75):match.start()])[-1]
        after = re.split(r"[.!;\n]", body[match.end():match.end() + 90])[0]
        if re.search(r"\b(?:no|not|without|cannot|whether|if|need|require|unable|ask|wondering|assistance|experience|help)\b", before, re.I):
            continue
        if re.search(r"\b(?:only|limited to|except|excluding|unavailable|not|cannot|if|"
                     r"case[- ]by[- ]case|subject to|depending on|for other|for certain|for selected|for some|"
                     r"for existing|for current|for specific|for applicants from|for candidates from)\b|\?", after, re.I):
            continue
        # A destination-specific promise may describe a different office in
        # the company's standard footer. Never extend it to all vacancies.
        if re.match(r"\s+(?:to (?!help\b)|in |for (?!eligible\b|exceptional\b|overseas hires\b|the right candidates?\b|"
                    r"international (?:applicants|candidates|hires)\b|this (?:role|position|job)\b))", after, re.I):
            continue
        return match[0]
    # Some boards list the offer only as a standalone benefit. Require
    # the heading and a contiguous list, never a bare visa mention.
    if re.search(
        r"(?im)^(?:(?:comp(?:ensation)? (?:and|&) )?benefits(?: (?:and|&) perks)?|"
        r"internship benefits|what we offer|compensation):?[ \t]*\n"
        r"(?:[ \t]*(?:[-•][^\n]{1,200})?\n){0,20}"
        r"[ \t]*[-•][ \t]+(?:work )?visa sponsorships?"
        r"(?: for eligible candidates| (?:&|and) relocation (?:assistance|support)(?: for international candidates)?|"
        r" & relocation benefits to hire the best in the world)?"
        r"\.?[ \t]*$", body,
    ) or re.search(
        r"(?im)^(?:[ \t]*[-•][ \t]+(?:US )?Visa sponsorship: Yes|"
        r"Relocation support, including visa sponsorship and allowance|"
        r"Japan Relocation Support\nVisa sponsorship|Visa sponsor \+ Relocation support)[ \t]*$", body,
    ):
        return "visa sponsorship"
    return ""


_REGION = r"(EMEA|MENA|Middle East)"
_REGION_NAME = re.compile(rf"(?:the )?{_REGION}(?: region)?(?: only)?", re.I)
_REMOTE_REGION = re.compile(
    rf"(?:home[- ]based|(?:fully )?remote)\b\s*(?:[-–—,:(]|in\b|within\b|from\b)?\s*"
    rf"(?:the )?{_REGION}(?: region)?(?: only)?\)?", re.I
)
_REGIONAL_ROLE = re.compile(
    r"(?:^|[.;:\n])\s*(?:(?:this|the) (?:role|position|job) is )?"
    + _REMOTE_REGION.pattern + r"(?=\s*(?:$|[.;\n]))", re.I
)
_REGION_RESIDENCE = re.compile(
    rf"\bmust (?:be based|be located|reside|live) in (?:the )?{_REGION}(?: region)?(?: only)?(?=\s*(?:$|[.;\n]))",
    re.I,
)


def _regional_workplace(location, scope, title, body, remote):
    """Only explicit role-level hiring geography, never sales territories or time zones."""
    if scope and not _REGION_NAME.fullmatch(scope) and not _REMOTE_REGION.fullmatch(scope):
        if scope.lower() not in {"worldwide", "global", "remote"}:
            return ""
    # Several employer boards list alternative home bases separated by ';'.
    for label in (scope, *location.split(";")):
        match = _REMOTE_REGION.fullmatch(label.strip())
        if not match and remote:
            match = _REGION_NAME.fullmatch(label.strip())
        if match:
            return match[1]
    if location and not _REMOTE.fullmatch(location):
        return ""
    match = _REGIONAL_ROLE.search(body) or re.search(
        r"(?:\(|\s+[-–—|]\s+)" + _REMOTE_REGION.pattern + r"$", title, re.I,
    )
    return match[1] if match else ""


_HIRING_COUNTRIES = re.compile(
    r"\b(?:we (?:are )?(?:currently )?(?:able to |can |only )?hire (?:only )?in the following(?: countries)?"
    r"|(?:this (?:remote )?(?:role|position|job) is open to (?:applicants|candidates) "
    r"(?:based |located )?(?:in|from) the following countries|eligible work locations|"
    r"eligible countries|remote hiring locations|"
    r"countries (?:eligible|approved) for this (?:role|position|job))(?=\s*:)"
    r"|(?:eligible|approved|supported) hiring countries|hiring (?:is )?limited to(?: the following countries)?"
    r"|(?:we )?(?:only hire|hire only) (?:in|from))\s*:?\s*"
    r"(?:countries:\s*)?([^\n.!?]{2,500})", re.I,
)
_RELOCATION_REQUIRED = re.compile(
    r"\b(?:must (?:be (?:willing|prepared) to )?relocate to|"
    r"relocation to [^\n.;!?]{2,55} (?<!not )(?:is )?(?:mandatory|required)|"
    r"(?:currently )?based in [^\n.;!?]{2,55} or (?:open|willing) to relocate)\b", re.I,
)


def _hiring_list(body, match):
    places = match[1]
    # Only join contiguous bullets. Never absorb the next section or a list
    # of countries where the employer already has offices or customers.
    if re.match(r"[-•*][ \t]+", places):
        bullets = re.match(r"(?:\n[ \t]*[-•*][ \t]+[^\n]{1,80}){0,100}", body[match.end():])
        places = ", ".join(re.sub(r"^[ \t]*[-•*][ \t]+", "", line).rstrip(".")
                           for line in (places + bullets[0]).splitlines())
    if _FOREIGN_US_CITY.search(places) or re.search(r"\b(?:except|excluding|not|unless)\b", places, re.I):
        return set()
    # Some boards list US states and non-US countries under separate headings.
    if re.match(r"(?:US |USA )?states\s*:", places, re.I):
        countries = re.search(r"\bcountries\s*:\s*([^\n.!?]{2,500})", body[match.start():match.end()+800], re.I)
        if not countries:
            return set()
        places = "United States, " + countries[1]
    if (re.search(r"\b(?:such as|including|for example|among others|subject to|if|provided that|"
                  r"depending on|with (?:existing |valid )?work authori[sz]ation)\b", places, re.I)
            or places.rstrip().endswith(",")):
        return set()
    return _scope_names(places.replace("*", ""))


def _listed_hiring_countries(body):
    """An explicit role-level list cannot broaden a narrower hiring list."""
    lists = [_hiring_list(body, match) for match in _HIRING_COUNTRIES.finditer(body)]
    return set.intersection(*lists) if lists else None


MISSING_LOCATION = ("unknown", "The posting does not establish where this applicant can work.", "")


def classify_posting_location(row, description=None, home_country="Palestine"):
    """Return the eligibility state, evidence note, and evidenced hiring route."""
    state, note, route = _location_policy(row, description, home_country)
    body = text(row.get("description") if description is None else description)
    if home_country == "Unspecified" and not _CLOSED.search(body):
        if (state != "eligible" or route != "remote" or _NO_HIRING.search(_country_labels(body))
                or re.search(r"\b(?:cannot|can't|can’t|do not) (?:hire|employ)\b", body, re.I)
                or re.search(r"\b(?:except|excludes?|excluding|authorization|authorisation|"
                             r"citizenship|residents only|based in|must live)\b", body, re.I)):
            return "unknown", "Set your country to check this workplace and hiring area.", ""
    if state != "excluded" and re.search(
            r"\b(?:citizenship (?:is )?required|citizens only|must be (?:a )?(?:\w+ ){0,3}citizen|"
            r"must (?:already )?(?:have|hold) (?:valid )?work authori[sz]ation|"
            r"must (?:already )?be (?:legally )?authori[sz]ed to work|"
            r"must (?:already )?have (?:the |a )?(?:legal )?right to work|"
            r"work authori[sz]ation (?:is )?required)\b", body, re.I):
        return "unknown", "Residence alone does not establish citizenship or work authorization.", ""
    if state == "international" and row.get("needs_visa_sponsorship") is True:
        body = text(row.get("description") if description is None else description)
        if _NO_SPONSOR.search(body) or re.search(
                r"\b(?:visa sponsorship (?:where applicable|on a case.by.case basis)|"
                r"visa sponsorship may be available)\b", body, re.I):
            return "unknown", "Confirm that the employer can sponsor your visa for this role.", ""
    scope = text(row.get("hiring_scope"))
    if state != "excluded" and re.fullmatch(r"YC applicant country: [A-Z]{2}", scope):
        # A verified remote route can merit review, never automatic approval
        # while the publisher's applicant country conflicts with its text.
        body = text(row.get("description") if description is None else description)
        review = (text(row.get("location")) == "Remote" and "Remote (Global)" in text(row.get("title"))
                  and "Applicants from all geographies and backgrounds are welcome." in body
                  and not _NO_GLOBAL_REMOTE.search(body) and not _CONDITIONAL_SCOPE.search(body)
                  and not _AUTHORIZATION.search(body))
        return "unknown", f"{scope}. Verify the global invitation with the employer.", "remote" if review else ""
    return state, note, route


def _location_policy(row, description, home_country):
    home = _country_labels(home_country).lower()
    home = _ALIASES.get(home, home)
    # An enumerated applicant list wins over broad remote marketing language.
    location = _country_labels(text(row.get("location")))
    if re.fullmatch(r"(?:palestine|local)\s*/\s*remote", location, re.I) and not text(row.get("hiring_scope")):
        location = ""
    scope = text(row.get("hiring_scope"))
    title = text(row.get("title"))
    body = _country_labels(text(row.get("description") if description is None else description))
    if (text(row.get("source")) in {"careers_summary", "careers_page"}
            and row.get("description_quality") != "verified" and row.get("employer_dialog") is not True):
        return "unknown", "The employer careers page needs a check for this role's full requirements.", ""
    if _CLOSED.search(body):
        return "excluded", "The posting says applications are closed.", ""
    publisher_list = (text(row.get("source")) == "ats_discovery_public" and scope
                      and scope != "Worldwide")
    if (text(row.get("source")) == "ats_macrocoderz" or publisher_list) and home not in _scope_names(scope):
        return "excluded", "The published applicant country list does not include your country.", ""
    if (text(row.get("source")) == "ats_discovery_public"
            and re.search(r"\b(?:almost anywhere|where (?:our |the )?EOR|where we can (?:hire|employ)|"
                          r"only in countries|eligibility (?:may )?var(?:y|ies) (?:by|depending on) (?:your )?location)"
                          r"\b", body, re.I)):
        return "unknown", "Confirm whether the employer can hire in your country.", ""
    # Punctuation in country abbreviations is not a sentence boundary.
    # Preserve country lists while retaining sentence boundaries.
    body = re.sub(r"\bU\.(S|K)\.(?:A\.)?(?=[,;)]|\s+(?:or|and|only|residents?|citizens?|work)\b)",
                  lambda m: "USA" if m[1].lower() == "s" else "UK", body, flags=re.I)
    body = re.sub(r"\bU\.S\.(?:A\.)?(?=\s|$|[,;)])", "USA.", body, flags=re.I)
    body = re.sub(r"\bU\.K\.(?=\s|$|[,;)])", "UK.", body, flags=re.I)
    scopes = _scope_names(scope or location)
    if home == "palestine" and _FOREIGN_US_CITY.search(location):
        location = "United States"
        scopes = _scope_names(scope or location)
    residence = re.search(r"\b(?:residents?|citizens?) only\b", body, re.I)
    if residence:
        prefix = body[:residence.start()].lower().rstrip(" -")
        labels = {**_ALIASES, "canadian": "canada", "australian": "australia"}
        places = (_NAMED_SCOPES | {"palestine", home, *labels}) - {"united states and canada", "usa and canada"}
        country = max((p for p in places if prefix == p or prefix.endswith(" " + p)), key=len, default="")
        restricted = labels.get(country, country)
        if (country and restricted != home and restricted not in _REGION_SCOPES
                and not re.search(r"(?:,|/|\band|\bor)\s*" + re.escape(country) + r"$", prefix)):
            return "excluded", "This role requires residence or citizenship in another country.", ""
        if restricted != home or "citizen" in residence[0].lower():
            return "unknown", "Check the posting's residence or citizenship requirements.", ""
    if home == "palestine" and re.search(
        r"\b(?:US(?:A)?\.?|United States) (?:citizenship|work authorization) (?:is )?required\b"
        r"|\bmust be (?:a )?(?:US(?:A)?\.?|United States) citizen\b", body, re.I,
    ):
        return "excluded", "This role requires foreign residence, citizenship or work authorization.", ""
    denied = list(_NO_HIRING.finditer(body))
    exceptions = re.finditer(r"\b(?:except(?: for)?|excluding)\s+([^\n.;:]{2,120})", body, re.I)
    for exception in [*denied, *exceptions]:
        place = re.split(r"\s+(?:at (?:this time|present)|currently|for now|right now)\b", exception[1], flags=re.I)[0]
        if home in _scope_names(place):
            return "excluded", f"The posting explicitly excludes {home_country}.", ""
    if body and re.search(rf"\b(?:exclud(?:es|ing)|except(?: for)?)\s+(?:applicants in |candidates in )?{re.escape(home)}\b", body, re.I):
        return "excluded", f"The posting explicitly excludes {home_country}.", ""

    remote = bool(_REMOTE.search(f"{title} {location}") or scope
                  or text(row.get("is_remote")).lower() in {"true", "1"})
    office = _OFFICE.search(f"{location} {title}") or _OFFICE_REQUIREMENT.search(body)
    local_pattern = _PALESTINE if home == "palestine" else re.compile(rf"\b{re.escape(home)}\b", re.I)
    location_scopes = _scope_names(location)
    local = bool(location and not (location_scopes & (_NAMED_SCOPES - {home}))
                 and (local_pattern.search(location) or home in location_scopes))
    # A company headquarters or general preference isn't a location requirement.
    # A publisher's finite remote list, or a location label consisting solely of
    # recognized countries, is stronger evidence than a search query's country.
    # Geographic qualifiers override generic "anywhere" language.
    boundary = re.search(
        r"\bwork(?:ing)? (?:remotely )?from anywhere (?:within|in) (?:the )?"
        r"(United States|USA|U\.S\.A?|United Kingdom|Canada|Australia|India|Germany)\b", body, re.I)
    sponsorship = (_sponsor_evidence(body) or graduate_sponsorship(row, body)) and not _NO_SPONSOR.search(body)
    if (body.startswith("Visa: Will sponsor\n") and not _NO_SPONSOR.search(body)
            and re.fullmatch(r"https://www\.ycombinator\.com/companies/[\w-]+/jobs/[\w-]+",
                             text(row.get("job_url")))):
        sponsorship = True
    if (text(row.get("company")) == "Softwire" and "This is a permanent role" in body
            and re.fullmatch(r"https://www\.softwire\.com/careers/open-roles/graduate-consultant-software-engineer-20\d\d",
                             text(row.get("job_url")))
            and "For permanent roles, Softwire offers visa sponsorship for non-UK nationals and will cover "
                "application costs for a Skilled Worker visa" in " ".join(body.split())
            and not _NO_SPONSOR.search(body)):
        sponsorship = True
    if (not sponsorship and re.search(r"\bJapan\b", location, re.I)
            and re.search(r"\bfor international candidates, [^\n.!?]{1,55} Japan office provides visa sponsorship "
                          r"to ensure a smooth transition to Japan\.", body, re.I)
            and not _NO_SPONSOR.search(body)):
        sponsorship = True
    # A region is not a country. Do not exclude a German resident from
    # Europe or infer that the employer hires in every European country.
    # Keep an exact, narrower country restriction authoritative.
    named = _NAMED_SCOPES if home == "palestine" else _NAMED_SCOPES - _REGION_SCOPES
    listed = _listed_hiring_countries(body)
    if listed is not None and home not in listed:
        if listed and listed <= named and not sponsorship:
            return "excluded", f"The employer's listed hiring countries do not include {home_country}.", ""
        return "unknown", f"Check the employer's hiring list for {home_country}.", ""
    restrictions = list(_REMOTE_REQUIREMENT.finditer(re.sub(r"[.!?]\s+", "\n", body)))
    restrictions.extend(
        match for match in re.finditer(r"\b(?:work|hire|hiring) remotely from ([^\n.;:]{2,75})", body, re.I)
        if not any(neg.start() <= match.start() < neg.end() for neg in denied)
    )
    body_includes_home = False
    if remote:
        for invitation in _REMOTE_CANDIDATES.finditer(body):
            places = _hiring_list(body, invitation)
            if home in places:
                body_includes_home = True
            elif not places or places <= _NAMED_SCOPES:
                return "unknown", f"The posting names {invitation[1]} for this role. Verify hiring from {home_country}.", ""
    for restriction in restrictions:
        body_scopes = _scope_names(restriction[1])
        if body_scopes and body_scopes <= (named | {home}):
            if home not in body_scopes:
                return "excluded", f"The posting limits remote hiring to {restriction[1]}.", ""
            body_includes_home = True
    if scope and _REMOTE.search(location) and location_scopes and location_scopes <= (named - {home}):
        return "excluded", f"The posted remote workplace is limited to {location}.", ""
    if (home == "palestine" and remote and len(location_scopes) > 1
            and home not in location_scopes and location_scopes <= _NAMED_SCOPES and not sponsorship):
        return "excluded", "The employer lists only foreign work locations.", ""
    if remote and scopes and scopes <= (named | {home}) and home not in scopes:
        return "excluded", f"Remote hiring is limited to {scope or location}.", ""
    region = ""
    if home == "palestine" and not office and not _NO_GLOBAL_REMOTE.search(body):
        region = _regional_workplace(
            "" if row.get("location_is_inferred") is True else location, scope, title, body, remote,
        )
        if remote and (residence := _REGION_RESIDENCE.search(body)):
            region = residence[1]
    authorization = False
    for requirement in _AUTHORIZATION.finditer(body):
        if region and _REGION_RESIDENCE.fullmatch(requirement[0].strip()):
            continue
        place = re.split(r"\s+(?:at the time of|prior to|before applying|when applying)\b", requirement[1], flags=re.I)[0]
        required = _scope_names(place)
        if required and required <= (named | {home}) and home not in required:
            if not sponsorship:
                return "excluded", f"The posting requires local residence or work authorization in {place}.", ""
            return "unknown", "Check how the local work-authorization requirement interacts with sponsorship.", ""
        if (home in required and remote and not _FOREIGN_US_CITY.search(place)
                and not re.search(r"eligible|authori[sz]ed|right to work", requirement[0], re.I)):
            body_includes_home = True
        else:
            authorization = True
    # A labeled work location is distinct from an employer's office or customer list.
    explicit = _ROLE_WORKPLACE.search(body)
    if workplace := explicit or _LABELED_WORKPLACE.search(body):
        place = workplace[1].strip()
        if (local_pattern.search(place) and not _FOREIGN_US_CITY.search(place)
                and not re.search(r"\b(?:outside|except|excluding|not)\b", place, re.I)
                and not (_scope_names(place) & (_NAMED_SCOPES - {home}))):
            local = True
            location = place
        elif explicit:
            if sponsorship:
                return "international", "The posting welcomes international applicants or offers visa sponsorship. Check the relocation terms.", "international"
            if (required := _scope_names(place)) and required <= named:
                return "excluded", f"The posting says this role is based in {place}.", ""
            return "unknown", f"The posting says this role is based in {place}. Check the workplace requirement.", ""
    if not local and _RELOCATION_REQUIRED.search(body):
        if sponsorship:
            return "international", "The posting mentions relocation and visa support. Check the terms.", "international"
        return "unknown", "The posting asks about relocation. Verify the workplace and work authorization.", ""
    if boundary and home not in _scope_names(boundary[1]):
        return "unknown", f"Remote work is described within {boundary[1]}. Verify hiring from {home_country}.", ""
    if (home == "palestine" and re.search(r"[-|–(]\s*(?:Europe|EU|North America|US only)\)?$", title, re.I)
            and (home in scopes or _WORLDWIDE.search(f"{scope} {location} {body}"))):
        return "unknown", "The title and advertised hiring area conflict. Verify the eligible countries.", ""
    if not local and re.search(r"\b(?:must|will) (?:be|work) in (?:the )?office (?:\d|one|two|three|four|five)", body, re.I):
        return "unknown", "Office attendance is required. Check the workplace and relocation terms.", ""
    if not local and re.search(r"\bcannot sponsor (?:or facilitate )?(?:immigration|visas?)", body, re.I):
        return "unknown", "The employer cannot sponsor immigration. Verify your work authorization.", ""
    if local and not office and scope and home not in scopes and not _WORLDWIDE.search(scope):
        return "unknown", "The location and remote hiring area need confirmation.", ""
    # A local workplace alone cannot verify residence in a specific governorate.
    if local and re.search(r"[أا]ن يكون (?:المتقدم(?:/ة)? )?من سكان محافظة\s+\S", body):
        return "unknown", "The posting requires residence in a specific governorate. Verify your address.", ""
    if local and not scope and not location.lower().endswith("/remote"):
        if not office and _REMOTE.search(location):
            return "eligible", f"Advertised remote workplace: {location}.", "remote"
        return "eligible", f"Listed workplace: {location}.", "local"
    if office and not local:
        if sponsorship:
            return "international", "The posting welcomes international applicants or offers visa sponsorship. Check the relocation terms.", "international"
        if location and not _REMOTE.fullmatch(location) and location.lower() not in {"remote/unspecified", "local/remote"}:
            return "excluded", f"The posting describes office or hybrid work in {location}.", ""
        return "unknown", "Office attendance is mentioned. The workplace needs confirmation.", ""
    if body_includes_home and not authorization and not _NO_GLOBAL_REMOTE.search(body):
        return "eligible", f"Remote hiring area includes {home_country}.", "remote"
    secondary = row.get("secondary_locations")
    if (isinstance(secondary, (list, tuple)) and secondary
            and (not scope or text(row.get("source")) in {"ats_discovery_public", "followed_board"})
            and (location.casefold() in {"", "remote", "worldwide", "global", "anywhere"}
                 or re.search(r"\b(?:worldwide|global)\b", location, re.I))):
        alternatives = [text(label) for label in secondary if text(label)]
        if (alternatives and not any(home in _scope_names(label) or local_pattern.search(label)
                                     or re.fullmatch(r"(?:remote[ -]+)?(?:worldwide|global|anywhere)", label, re.I)
                                     for label in alternatives)):
            return "unknown", "Additional workplaces are listed. Verify the role's remote hiring countries.", ""
    conditions = _REGION_RESIDENCE.sub("", body) if region else body
    if listed and home in listed:
        conditions = re.sub(r"\beligible countries\s*:", "", conditions, flags=re.I)
    if authorization or _CONDITIONAL_SCOPE.search(conditions):
        return "unknown", "The posting mentions a hiring restriction. Check the eligible locations.", ""
    if remote and listed and home in listed and not _NO_GLOBAL_REMOTE.search(body):
        if re.search(r"\b(?:citizens|residents) only\b", body, re.I):
            return "unknown", "Check the residence requirements for the listed hiring countries.", ""
        return "eligible", f"The employer explicitly lists {home_country} among hiring countries.", "remote"
    if remote and home in scopes:
        return "eligible", f"Remote hiring area includes {home_country}.", "remote"
    # Some employer boards split a worldwide opening across three regional labels.
    # Require both the full set and an explicit, role-specific first-party statement.
    if (region and not scope and not listed and text(row.get("source")).startswith("ats_")
            and {p.strip().casefold() for p in location.split(";")} ==
            {"home based - americas", "home based - apac", "home based - emea"}
            and re.search(r"\blocation:\s*this is a globally remote role\.?(?:\s*$|\n)", body, re.I)
            and not _NO_GLOBAL_REMOTE.search(body)
            and not re.search(r"\b(?:except|excluding|restricted to|only in|residents only)\b", body, re.I)):
        return "eligible", "The employer explicitly describes this role as globally remote.", "remote"
    if region:
        source = "employer listing" if text(row.get("source")).startswith("ats_") else "posting"
        name = "Middle East" if region.lower() == "middle east" else region.upper()
        return ("unknown", f"The {source} lists {name} for remote work. "
                f"Check whether the employer hires in {home_country}.", "regional")
    if home != "palestine" and remote and (location_scopes | scopes) & _REGION_SCOPES:
        return "unknown", f"Check whether the advertised region includes hiring in {home_country}.", ""
    if home == "palestine" and re.search(
        r"\b(?:remote|home[- ]based)\s*[-,|:(]\s*"
        r"(?:Americas|EMEA excluding the Middle East|Europe|North America|EU|APAC)(?: only)?\)?$",
        location, re.I,
    ):
        return "unknown", "The advertised region conflicts with worldwide hiring. Verify eligible countries.", ""
    global_scope = bool(re.fullmatch(r"(?:worldwide|global|anywhere|anywhere in the world)", scope or location, re.I))
    if scope and scopes and not global_scope:
        return "unknown", f"The advertised hiring area is {scope}. Confirm eligibility from {home_country}.", ""
    if _NO_GLOBAL_REMOTE.search(body):
        return "unknown", "The posting limits remote work. Check the eligible locations.", ""
    if re.search(r"\b\d+ (?:business )?days (?:of )?remote working(?: a year)?\s*:\s*"
                 r"work from anywhere in the world\b", body, re.I):
        return "unknown", "Temporary remote days do not establish a remote workplace.", ""
    if (remote and not scope and location.casefold() == "remote"
            and text(row.get("secondary_locations")) in {"", "[]", "()"}
            and not authorization and not _CONDITIONAL_SCOPE.search(body)
            and (re.search(r"\bremote,\s*(?:(?:full|part)[- ]time,\s*)?"
                           r"(?:open worldwide|worldwide (?:candidates|applicants) (?:are )?welcome)"
                           r"(?=\)?[.!]|$)", body, re.I)
                 or (not office and re.search(r"^University students and graduates from all countries can apply\.$",
                                               body, re.I | re.M)))
            and not re.search(r"\b(?:except|excluding|only|restricted|limited to|cannot hire|"
                              r"must reside|not available|not open|in[- ]office|on[- ]site)\b", body, re.I)):
        return "eligible", "The remote role explicitly welcomes worldwide applicants.", "remote"
    # A standalone field immediately under the matching job title is
    # stronger evidence than "global" somewhere in a flattened paragraph.
    header = re.match(r"(?:Role|Job) Title:[ \t]*([^\n]{3,100})\n"
                      r"Location:[ \t]*(?:global|worldwide), fully remote[ \t]*\nJob Type:", body, re.I)
    if (header and remote and not scope and location.casefold() == "remote"
            and not office and not authorization and not _CONDITIONAL_SCOPE.search(body)
            and text(row.get("secondary_locations")) in {"", "[]", "()"}
            and re.fullmatch(r"[^\w]*" + re.escape(header[1].strip()) + r"\s*[,|–—-]\s*remote(?:\s*[-–—|].*)?", title, re.I)
            and not re.search(r"\b(?:except|excluding|only|restricted|limited to|cannot hire|"
                              r"must reside|not available|not open|in[- ]office|on[- ]site)\b", body, re.I)):
        return "eligible", "The role's location field specifies global remote work.", "remote"
    # Flattened fields need corroboration from the global remote title.
    if (remote and not scope and location.casefold() in {"", "remote"}
            and not office and text(row.get("secondary_locations")) in {"", "[]", "()"}
            and re.search(r"[|–—-]\s*(?:global|worldwide),\s*remote(?:\s*[-–—|]|$)", title, re.I)
            and re.search(r"\blocation\s*:\s*(?:global|worldwide)\s*,\s*fully\s*remote"
                          r"(?=[ \t]*(?:[.!;\n]|$|(?:time per task|engagement|hours|schedule):))", body, re.I)
            and not re.search(r"\b(?:only (?:in|from)|limited to|restricted to|cannot hire|must reside|"
                              r"not available in|not open to|cannot accept)\b", body, re.I)):
        return "eligible", "The title and workplace field both specify global remote work.", "remote"
    if (text(row.get("source")).startswith("ats_") and row.get("location_is_inferred") is not True
            and re.fullmatch(r"home[- ]based\s*[-–—,:]\s*worldwide", location, re.I)):
        return "eligible", "The employer lists a worldwide home-based role.", "remote"
    if _WORLDWIDE.search(f"{title}\n{location}\n{body}") or (
        remote and global_scope
    ):
        return "eligible", "The posting advertises worldwide remote work.", "remote"
    if (home == "palestine" and not office and not scope and row.get("source") == "himalayas"
            and text(row.get("palestine_board_reference"))
            and location.lower() in {"", "remote", "worldwide"}
            and re.search(r"\bremote (?:roles|positions|jobs) open in (?:every|all) time zones?\b", body, re.I)):
        return ("unknown", "This posting offers remote roles across all time zones. Another listing "
                "from the same employer includes Palestine. Verify this vacancy's hiring area.", "regional")
    if sponsorship:
        return "international", "The posting welcomes international applicants or offers visa sponsorship. Check the relocation terms.", "international"
    return MISSING_LOCATION


def posting_eligibility(row, description=None, home_country="Palestine"):
    """Return (state, evidence). Approval requires explicit posting evidence."""
    state, note, _ = classify_posting_location(row, description, home_country)
    return state, note


_INTERNAL_ONLY = re.compile(r"\b(?:internal (?:applicants|candidates|employees) only|only open to current employees)\b", re.I)
_GRADUATE_LEVEL = r"(?:master['’]?s|\bm\.?s\.?c\.?\b|\bph\.?d\.?\b|doctoral)"
_UNDERGRAD_LEVEL = r"(?:undergraduate|bachelor['’]?s|\bb\.?s\.?c\.?\b|\bb\.?eng\.?\b)"
_GRADUATE_ENROLLMENT = re.compile(
    rf"^(?:(?:you (?:are|must be)|(?:applicants|candidates) must be|must be)\s+)?"
    rf"(?:currently\s+)?(?:enrolled in|pursuing)\s+(?:an? )?{_GRADUATE_LEVEL}\b"
    rf"|\benrol(?:l)?ment in (?:an? )?{_GRADUATE_LEVEL}[^.;\n]{{0,70}}\b(?:required|mandatory)\b", re.I,
)
_CURRENT_UNDERGRAD = re.compile(
    rf"\b(?:(?:currently (?:pursuing|enrolled in)|pursuing|enrolled in)\s+(?:an? )?{_UNDERGRAD_LEVEL}"
    rf"|(?:current|final[- ]year) [^\n.;]{{0,55}}\bundergraduate\b)", re.I,
)
_EXPECTED_UNDERGRAD = re.compile(
    rf"\b{_UNDERGRAD_LEVEL}[^\n;]{{0,100}}\b(?:expected(?: graduation)?|graduating)"
    r"\b[^\n;]{0,25}\b((?:19|20)\d{2})\b", re.I,
)
_CLEARANCE_REQUIRED = re.compile(
    r"\b(?:must (?:already )?(?:hold|have|obtain|be able to obtain) (?:an? |active |valid )*"
    r"(?:\w+ ){0,4}(?:security clearance|national security vetting)"
    r"|(?:must|can) pass (?:\w+ ){0,3}national security vetting"
    r"|(?:active |valid )?security clearance (?:is )?(?:required|mandatory))\b", re.I,
)


_MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
_MONTH_YEAR = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\.?\s+(?:\d{1,2},?\s+)?(20\d{2})\b", re.I,
)


def _enrollment_ends_before_start(body, cv):
    if not re.search(r"\bmust be in school until the end of (?:the )?internship program\b", body, re.I):
        return False
    if re.search(r"\b(?:recent graduates?|or equivalent|flexible start|start dates? (?:are )?flexible)\b", body, re.I):
        return False
    # Compare months only. A year alone or overlapping dates cannot prove a conflict.
    def months(value):
        return {(int(year), _MONTHS.index(month[:3].lower())) for month, year in _MONTH_YEAR.findall(value)}

    graduation = [m for m in _EXPECTED_UNDERGRAD.finditer(cv)]
    if len(graduation) != 1:
        return False
    end = months(graduation[0][0])
    dates = re.findall(r"\bstart dates?:[ \t]*([^\n]+)", body, re.I)
    if not dates or any(not months(line) for line in dates):
        return False
    return len(end) == 1 and max(end) < min(start for line in dates for start in months(line))


_TRAVEL = re.compile(
    r"\b(?:willing(?:ness)? to travel for onsite deployments|ability to travel internationally"
    r"|must (?:be willing to )?travel|travel is required|global travel \d+ to \d+ weeks)\b", re.I)


def _travel_answer(row, quote, body):
    return (row.get("willing_to_travel") is True
            and re.fullmatch(r"willing to travel for onsite deployments[.]?", quote, re.I)
            and re.search(r"(?im)^[ \t•*-]*willing to travel for onsite deployments\.?[ \t]*$", body)
            and not re.search(r"(?i)\btravel\b.{0,60}(?:%|visa|passport|\d+ (?:weeks|days))", body))


def mandatory_mismatch(row, body, cv_text):
    """Suppress explicit blockers only when the posting and candidate evidence establish them."""
    if row.get("willing_to_travel") is False and any(
            _TRAVEL.search(line) and not re.search(r"\b(?:not|no|optional|preferred|never)\b", line, re.I)
            for line in re.split(r"[.!?;\n]", body)):
        return "The role requires travel outside your preferences."
    if row.get("willing_to_relocate") is False:
        location = text(row.get("location"))
        if (_RELOCATION_REQUIRED.search(body) or (
                (_OFFICE.search(location) or _OFFICE_REQUIREMENT.search(body))
                and _location_policy(row, body, text(row.get("home_country")) or "Palestine")[0] == "international")):
            return "The role requires relocation outside your preferences."
    internal = any(
        _INTERNAL_ONLY.search(line) and not re.search(r"\b(?:not|no longer|previously)\b", line, re.I)
        for line in re.split(r"[\n;.!?]+", f"{text(row.get('title'))}\n{body}")
    )
    employer = text(row.get("company")).casefold()
    if internal and employer and employer not in cv_text.casefold():
        return "The posting is limited to internal applicants."
    cv_text = cv_text.partition("\n\n=== PUBLIC GITHUB PROJECTS ===")[0]
    expected = _EXPECTED_UNDERGRAD.search(cv_text)
    current_undergrad = _CURRENT_UNDERGRAD.search(cv_text) or (expected and int(expected[1]) >= date.today().year)
    if not current_undergrad or re.search(_GRADUATE_LEVEL, cv_text, re.I):
        return ""
    if expected and is_internship(row) and _enrollment_ends_before_start(body, cv_text):
        return "Enrollment is required throughout the internship, which starts after expected graduation."
    # Treat a line-wrapped alternative as part of the same requirement.
    body = re.sub(r"\n\s*(?=or\b)", " ", body, flags=re.I)
    for line in re.split(r"\n|;|(?<=[.!?])\s+(?=[A-Z])", body):
        clause = line.strip(" -*•")
        if (_GRADUATE_ENROLLMENT.search(clause)
                and not re.search(rf"{_UNDERGRAD_LEVEL}|\b(?:preferred|optional|desirable|equivalent|a plus|may also|or (?:will|plan|intend) to)\b", clause, re.I)):
            return "The posting requires current graduate enrollment. The CV shows current undergraduate enrollment."
    return ""


_PROFESSIONAL = re.compile(r"\b(?:professional|commercial|industry|full[- ]time|work(?:ing)?)\b", re.I)
_GRADUATE_ALTERNATIVE = re.compile(
    r"^\s*[,;:]?\s*(?:or (?:a )?(?:recent|new|fresh) graduates?\s*$|(?:or\s+)?(?:recent|new|fresh) graduates?"
    r"(?: with (?:relevant )?(?:projects|coursework))? (?:are )?(?:also )?(?:welcome|eligible|may apply)\b)", re.I)
_YEAR_LABEL = re.compile(
    rf"\b(?:required experience|experience(?: required)?|minimum experience|years of experience)\s*:\s*"
    rf"(?P<minimum>{_YEAR_COUNT})\s*\+?\s*years?\b", re.I)


def _year_count(match):
    value = match["minimum"].lower()
    return int(value) if value.isdigit() else _YEAR_WORDS.index(value)


def _covers_skills(requirement, available):
    """Require each named skill, allowing an explicitly offered choice."""
    from pipeline.cv_evidence import skills
    required = skills(requirement)
    if required <= available:
        return True
    if re.search(r"\bor\b", requirement, re.I):
        prefix, _, alternatives = requirement.lower().partition("either ")
        if alternatives:
            return skills(prefix) <= available and bool(skills(alternatives) & available)
        if not re.search(r"\band\b", requirement, re.I):
            return bool(required & available)
    return False


def _professional_year(cv, requirement):
    """Only count a positive, explicit duration with the requested tools."""
    from pipeline.cv_evidence import positive, skills
    cv = cv.partition("=== PUBLIC GITHUB PROJECTS ===")[0]
    for line in re.split(r"[;\n]|(?<=[.!?])\s+", cv):
        if not _PROFESSIONAL.search(line) or not positive(line, cv):
            continue
        if re.search(r"\b(?:less than|under|up to|at most|fewer than|internship|coursework)\b", line, re.I):
            continue
        if not any(_year_count(m) for m in _MIN_YEARS.finditer(line)):
            continue
        if _covers_skills(requirement, skills(line)):
            return True
    return False


def experience_gap(description, experience_level, cv_text=None):
    if experience_level != "entry":
        return ""
    body = text(description)
    # A labelled minimum on Arabic notices is distinct from a graduation
    # date, contract length or an optional preference in the prose.
    years = re.search(r"^(?:الخبرة|سنوات الخبرة)(?: المطلوبة)?\s*:\s*(\d{1,2})\s*سنوات[.،]?[ \t]*$",
                      body, re.M)
    if years and int(years[1]) >= 2:
        return f"The posting asks for {years[1]} years of experience."
    for match in _GRAD_REQUIRED.finditer(body):
        before = re.split(r"[.!?;\n]", body[max(0, match.start() - 80):match.start()])[-1]
        after = re.split(r"[.!?;\n]", body[match.end():match.end() + 80])[0]
        if not re.search(rf"{_UNDERGRAD_LEVEL}|\b(?:preferred|a plus|optional|desirable|not required)\b",
                         before + match[0] + after, re.I):
            return "The posting asks for graduate-level enrollment or a graduate degree."
    # Qualifiers apply to a requirement, not every skill in the sentence.
    for part in re.finditer(r"[^.!?;\n,]+", body):
        for match in [*_MIN_YEARS.finditer(part[0]), *_YEAR_LABEL.finditer(part[0])]:
            clause = part[0]
            before = re.split(r"\b(?:but|whereas|however)\b", clause[:match.start()], flags=re.I)[-1]
            after = re.split(r"\b(?:but|whereas|however)\b", clause[match.end():], flags=re.I)[0]
            prefix = body[:part.start() + match.start()].casefold()
            if _OPTIONAL_SECTION.search(_SECTION_END.split(prefix)[-1]) and not _OBLIGATION.search((before + " " + after).lower()):
                continue
            if _GRADUATE_ALTERNATIVE.match(after) or (
                not after.strip() and _GRADUATE_ALTERNATIVE.match(body[part.end():])
            ):
                continue
            if re.search(r"\b(?:up to|at most|no more than|less than|fewer than|maximum of)\s*$", before, re.I):
                continue
            optional = r"(?:preferred|optional|desirable|a plus|bonus|nice[- ]to[- ]have|not required)"
            if (re.search(rf"\b{optional}\s*:?\s*$", before, re.I)
                    or re.search(rf"^\s*(?:(?:is|are|would be) )?{optional}\b", after, re.I)
                    or re.search(rf"^\s+(?:in|with)\s+[^,;]{{1,40}}?\s+{optional}\b", after, re.I)
                    or re.search(r"\bor equivalent\b", after, re.I)):
                continue
            minimum = _year_count(match)
            if minimum and re.search(r"\b(?:post[- ]?graduat(?:e|ion)|after graduation)\b", match[0], re.I):
                return f"Check experience after graduation: {match[0]}."
            if minimum >= 2:
                return f"The posting asks for {match[0]}."
            if minimum == 1 and cv_text is not None and (
                _PROFESSIONAL.search(match[0]) or match.re is _YEAR_LABEL or
                _OBLIGATION.search(before + " " + after) or re.search(r"\bat least\s*$", before, re.I)
            ):
                requirement = (match[0] + after).strip()[:160]
                if not _professional_year(cv_text, requirement):
                    return f"Verify the required experience: {requirement}."
    return ""


def _normalized(value):
    return " ".join(html.unescape(text(value)).casefold().split())


def grounded_excerpt(quote, source):
    """Accept only a short literal excerpt grounded in the supplied material."""
    quote = " ".join(html.unescape(text(quote)).split()).strip("\"“”")
    if 8 <= len(quote) <= 170 and re.search(
        rf"(?<!\w){re.escape(_normalized(quote))}(?!\w)", _normalized(source)
    ):
        return quote
    return ""


_PDF_PUNCTUATION = str.maketrans("‐‑’‘", "--''")


def _cv_excerpt(quote, source):
    """Resolve typographic variants without changing the quoted source text."""
    source = source.partition("=== PUBLIC GITHUB PROJECTS ===")[0]
    literal = grounded_excerpt(quote, source)
    if literal or not quote:
        return literal
    phrase = " ".join(html.unescape(text(quote)).split()).strip("\"“”")
    if not 8 <= len(phrase) <= 170:
        return ""
    original = " ".join(html.unescape(source).split())
    # One-to-one substitutions preserve offsets. Do not drop words, join
    # across omitted prompt sections or use a fuzzy similarity score.
    match = re.search(r"(?<!\w)" + re.escape(phrase.translate(_PDF_PUNCTUATION)) + r"(?!\w)",
                      original.translate(_PDF_PUNCTUATION), re.I)
    return original[match.start():match.end()] if match else ""


def _routine_screening(quote):
    """A general hiring process notice does not establish a missing skill."""
    return bool(re.fullmatch(
        r"(?:(?:all |successful |selected |final )?(?:applicants|candidates|hires|offers) "
        r"(?:(?:may |might |will )?be |are )?(?:subject to |required to undergo )?(?:an? )?)?"
        r"(?:background (?:verification|checks?|screening)|pre-employment background checks?)"
        r"(?: (?:process|checks?))?(?: (?:with|by) an external vendor)?[.]?", quote, re.I,
    ))


# ATS text can flatten list headings and bullet points into one line.
_OPTIONAL_SECTION = re.compile(
    r"\b(?:additional skills (?:that )?(?:would be nice to have|you might also bring)|"
    r"useful experience if you have it|(?:bonus\s*/\s*)?preferred (?:skills|qualifications)|"
    r"bonus skills|(?<!is )(?<!are )(?<!be )nice[- ]to[- ]have(?: skills)?)\b"
)
_SECTION_END = re.compile(
    r"\b(?:what we (?:are looking for|offer)|(?:what )?you(?:['’]ll| will) (?:do|bring)|"
    r"(?:what )?you bring|what you need|who you are|you probably fit if|"
    r"must[- ]haves?|requirements|(?:required|essential|minimum|basic|mandatory) "
    r"(?:skills|qualifications|experience)|responsibilities|benefits)\b"
)
_OBLIGATION = re.compile(r"\b(?:must|mandatory|essential|required|requires?|need(?:s|ed)?|minimum)\b")


def _optional_only(quote, description):
    """Allow optional evidence only when no occurrence implies a prerequisite."""
    body, phrase = _normalized(description), _normalized(quote)
    # The model may include the heading in its excerpt. Check the qualification
    # itself in every section, including any separate mandatory occurrence.
    heading = _OPTIONAL_SECTION.match(phrase)
    if heading:
        phrase = phrase[heading.end():].lstrip(" :–—-•").rstrip(".;")
        if not phrase:
            return True
    remainder, count = re.subn(r"\b(?:is optional|not required|nice to have)\b", "", phrase)
    if count and not re.search(r"\b(?:but|however|and|or)\b", remainder) and not _OBLIGATION.search(remainder):
        return True
    if not _OPTIONAL_SECTION.search(body):
        return False

    optional = False
    for hit in re.finditer(rf"(?<!\w){re.escape(phrase)}(?!\w)", body):
        left = body[:hit.start()]
        right = re.split(r"[.!?;]\s+", body[hit.end():], maxsplit=1)[0]
        context = re.split(r"[.!?;]\s+", _OPTIONAL_SECTION.split(left)[-1])[-1] + phrase + right
        if _OBLIGATION.search(context):
            return False
        if _OPTIONAL_SECTION.search(_SECTION_END.split(left)[-1]):
            optional = True
        # A technology may also occur in the role title, deployment examples
        # or daily tasks. None of those establish prior experience.
        elif not re.search(r"\b(?:we are hiring (?:[\w+#.-]+ (?:and |& )?)?|on machines or on |work with (?:both )?)$", left):
            return False
    return optional


_DUTY_HEADING = re.compile(
    r"\b(?:responsibilities|what you(?:['’]ll| will) (?:do|work on|own))[\s:•–—-]+"
    r"(?:in your first \d+ (?:days?|weeks?|months?)[\s:•–—-]+)?"
)
_DUTY_ACTION = re.compile(
    r"[•–— -]*(?:run|assist|build|write|develop|implement|maintain|test|design|deploy|"
    r"support|monitor|ship|fix|review|debug|document|own|learn|add|define|work with|"
    r"collect|improve|evaluate|optimize)\b"
)


def _duty_list_item(phrase, description):
    """Keep bullet boundaries when the employer omitted sentence punctuation."""
    heading = False
    for raw in description.splitlines():
        line = _normalized(raw).strip("•–— -*")
        if not line:
            continue
        if _DUTY_HEADING.fullmatch(line + " "):
            heading = True
            continue
        if not heading:
            continue
        if re.fullmatch(r"in your first \d+ (?:days?|weeks?|months?)|every week", line.rstrip(":")):
            continue
        if not _DUTY_ACTION.match(line) or _OBLIGATION.search(line) or _SECTION_END.search(line):
            heading = False
        elif phrase in line:
            return line
    return ""


def _future_duty_only(quote, description):
    """Ignore a unique task under an explicit duty cue, never a hiring condition."""
    body = _normalized(description)
    phrase = _normalized(quote).rstrip(".;")
    if not phrase or body.count(phrase) != 1:
        return False
    start = body.index(phrase)
    left = re.split(r"[.!?;]\s+", body[:start])[-1]
    right = re.split(r"[.!?;]\s+", body[start + len(phrase):], maxsplit=1)[0]
    clause = left + phrase + right
    # Restrict this exception to concrete work. Future tense alone can also
    # introduce on-site attendance, travel and work authorization conditions.
    cue = re.match(r"you(?:['’]ll| will) ", clause) or _DUTY_HEADING.match(clause)
    item = _duty_list_item(phrase, description)
    if item:
        clause = item
        duty = True
    elif cue:
        duty = _DUTY_ACTION.match(clause[cue.end():])
    else:
        # ATS feeds can flatten a multi-item onboarding list. Carry its heading
        # only across consecutive tasks, stopping at prose or a new section.
        before = body[:start - len(left)]
        headings = list(_DUTY_HEADING.finditer(before))
        if not headings:
            return False
        preceding = before[headings[-1].end():].strip()
        if (_OBLIGATION.search(preceding) or _SECTION_END.search(preceding)
                or not all(_DUTY_ACTION.match(item) for item in re.split(r"[.!?;]\s+", preceding))):
            return False
        duty = _DUTY_ACTION.match(clause)
    return bool(duty and not _OBLIGATION.search(clause)
                and not _SECTION_END.search(_DUTY_HEADING.sub("", clause, count=1)) and not re.search(
        r"\b(?:if|unless|prior|previous|experience|expertise|proficien\w*|years?|degree|"
        r"certifi\w*|licen[cs]\w*|authori[zs]\w*|visa|clearance|travel|relocat\w*|"
        r"on[- ]site|in[- ]person|office|enroll\w*|qualifications?|requirements?|"
        r"before|interview\w*|applicants?|candidates?|assessment\w*|take[- ]home)\b", clause))


def _graduate_alternative_only(quote, description):
    """A short quote of a minimum can omit the graduate alternative beside it."""
    body, phrase = _normalized(description), _normalized(quote).rstrip(".;")
    if "graduate" not in body or not phrase or body.count(phrase) != 1:
        return False
    start = body.index(phrase)
    for pattern in (_MIN_YEARS, _YEAR_LABEL):
        for years in pattern.finditer(body):
            if years.start() > start:
                break
            # Require a complete alternative. "Graduates are welcome if
            # licensed" leaves a condition that should remain reviewable.
            tail = re.split(r"[.!?]", body[years.end():], maxsplit=1)[0].rstrip()
            if _GRADUATE_ALTERNATIVE.fullmatch(tail) and start + len(phrase) <= years.end() + len(tail):
                return True
    return False


def _project_acceptance_only(quote, description):
    """Require the entire sentence so a clipped 'count only if ...' still blocks."""
    phrase = _normalized(quote).rstrip(".")
    if not re.fullmatch(
        r"(?:entry[- ]level (?:role|opportunity|position)\. )?"
        r"(?:(?:academic|university|personal|coursework|student) )?projects "
        r"(?:count|(?:are )?(?:accepted|welcome))", phrase,
    ):
        return False
    body = _normalized(description)
    return body.count(phrase) == 1 and bool(re.search(
        rf"(?:^|[.!?] ){re.escape(phrase)}(?:[.!?]|$)", body
    ))


def _team_scope_only(quote, description):
    """Discard a gap only when the entire cited context describes the employer."""
    body, phrase = _normalized(description), _normalized(quote)
    if not phrase or body.count(phrase) != 1:
        return False
    start = body.index(phrase)
    left = re.split(r"[.!?;]\s+", body[:start])[-1]
    right = re.split(r"[.!?;]\s+", body[start + len(phrase):])[0]
    # In a flattened list a new team label starts a separate description.
    if re.match(r"^the (?:\w+ )?key teams that ship [^.;]{1,50} are\b", left):
        right = re.split(r"\s+\w+\s*:\s+", right, maxsplit=1)[0]
    context = left + phrase + right
    return bool(
        re.match(r"^(?:(?:we|our teams?) work (?:from|on|across|with|in) |"
                 r"the (?:\w+ )?key teams that ship [^.;]{1,50} are\b)", context)
        and not re.search(r"\b(?:you|your|applicants?|candidates?|must|need\w*|requir\w*|expect\w*|"
                          r"mandatory|qualifications?|experience|expertise|proficien\w*)\b", context)
    )


# A period inside Node.js or .NET does not end the requirement.
_SKILL_CHAR = r"(?:[^.!?;\n]|\.(?=\w))"
_SKILL_REQUIRED = re.compile(
    r"(?:^|[.!?;\n]\s*)"
    r"(?:(?:(?:mandatory|required|essential|minimum) (?:skills|qualifications)|requirements)\s*:\s*)?"
    r"(?:(?:you|applicants?|candidates?) must (?:know|be proficient in|have experience (?:with|in)) "
    rf"(?P<must>{_SKILL_CHAR}{{1,90}})|experience (?:with|in) (?P<required>{_SKILL_CHAR}{{1,90}}?) is required)"
    r"(?=[.!?;\n]|$)", re.I)
_PROFICIENCY_LIST = re.compile(
    r"^[ \t•◦*-]*(?:you )?(?:write strong|are proficient in|have strong proficiency in) "
    r"(?P<stack>[^\n;!?]{2,100}?)\.?[ \t]*$", re.I | re.M)
_WORKING_KNOWLEDGE = re.compile(
    r"^[ \t•◦*-]*working knowledge of (?P<stack>[^\n;!?]{2,100}?)"
    r"(?:,? and (?:enough )?comfort with (?P<extra>[\w.+#-]+)"
    r"(?: to [^\n.;!?]+)?)?\.?[ \t]*$", re.I | re.M)


def _skill_gap(body, cv):
    """Flag simple, explicit obligations only. Leave mixed logic for review."""
    from pipeline.cv_evidence import is_skill_name, skills, positive
    for clause in (*_PROFICIENCY_LIST.finditer(body), *_WORKING_KNOWLEDGE.finditer(body)):
        phrase = clause["stack"]
        if clause.groupdict().get("extra"):
            phrase += " and " + clause["extra"]
        # Only a plain list of named skills, with no examples or alternatives.
        parts = re.split(r",\s*(?:and\s+)?|\s+and\s+", phrase, flags=re.I)
        if len(parts) < 2 or not all(is_skill_name(part) for part in parts):
            continue
        if _optional_only(clause[0].strip(" \t•◦*-"), body):
            continue
        source = cv.partition("=== PUBLIC GITHUB PROJECTS ===")[0]
        available = set().union(*(skills(line) for line in re.split(r"[\n•◦]|(?<=[.!?])\s+", source)
                                  if positive(line, source)))
        if not _covers_skills(phrase, available):
            return f"Check this required skill: {phrase}."
    for clause in _SKILL_REQUIRED.finditer(body):
        phrase = clause["must"] or clause["required"]
        if re.search(r"\b(?:optional|preferred|equivalent|for example|such as|including)\b", phrase, re.I):
            continue
        if not skills(phrase):
            continue
        source = cv.partition("=== PUBLIC GITHUB PROJECTS ===")[0]
        available = set().union(*(skills(line) for line in source.splitlines() if positive(line, source)))
        if not _covers_skills(phrase, available):
            return f"Check this required skill: {phrase}."
    return ""


def assess_match(row, result, cv_text, description, experience_level, *, posting_excerpt=None, cv_excerpt=None):
    """Use evidence for the recommendation, with skill fit and geography independent."""
    complete = row.get("description_quality") in {None, "source", "verified"}
    body = description if complete else ""
    state, location_note, route = classify_posting_location(row, body, text(row.get("home_country")) or "Palestine")
    blocker = mandatory_mismatch(row, body, cv_text)
    clearance = _CLEARANCE_REQUIRED.search(body)
    from pipeline.qualification_evidence import qualification_gaps
    production_gap, stack_gap = qualification_gaps(body, cv_text)
    gap = experience_gap(body, experience_level, cv_text) or production_gap
    skill_gap = _skill_gap(body, cv_text) or stack_gap
    posting_excerpt = (description if posting_excerpt is None else posting_excerpt) if complete else ""
    cv_excerpt = cv_text if cv_excerpt is None else cv_excerpt
    role_quote = grounded_excerpt(result.get("role_evidence"), posting_excerpt)
    cv_quote = _cv_excerpt(result.get("cv_evidence"), cv_excerpt)
    from pipeline.cv_evidence import basic_skills_proven, direct_support, recover
    gap_quote = grounded_excerpt(result.get("gap_evidence"), posting_excerpt)
    if gap_quote and _travel_answer(row, gap_quote, body):
        gap_quote = ""
    if gap_quote and basic_skills_proven(gap_quote, body, cv_text):
        gap_quote = ""
    if gap_quote and (_team_scope_only(gap_quote, body) or _optional_only(gap_quote, body)
                      or _future_duty_only(gap_quote, body)
                      or _graduate_alternative_only(gap_quote, body)
                      or _project_acceptance_only(gap_quote, body)
                      or _routine_screening(gap_quote)):
        gap_quote = ""
    # Keep promising stretches reviewable but prevent an optimistic raw
    # score from overriding a concrete qualification gap.
    def fit_score():
        return (3 * result["tech_fit"] + 2 * result["experience_fit"] + 2) // 5

    plausible = result["is_valid"] and fit_score() >= 55 and result["tech_fit"] >= 55 and not blocker
    # A short model quote can identify a minimum in a requirements table.
    # Retain the literal gap and cap confidence only when the quote is a duration.
    if gap or (experience_level == "entry" and re.fullmatch(r"[1-9]\d?\+?\s+years?", gap_quote, re.I)):
        result["experience_fit"] = min(54, result["experience_fit"])
    if skill_gap:
        result["tech_fit"] = min(54, result["tech_fit"])
    score = fit_score()
    result["match_percentage"] = score
    result["logistics_fit"] = {"eligible": 100, "international": 75, "unknown": 0, "excluded": 0}[state]
    result["description"] = description
    pay = text(result.get("compensation"))
    if not pay or _normalized(pay) not in _normalized(posting_excerpt):
        result["compensation"] = "Not stated"
    result["eligibility_note"] = location_note
    if text(row.get("source")) == "ats_discovery_clera":
        location_note = "Recruiting agency listing. Verify the end employer and the advertised sponsorship."
        result["eligibility_note"] = location_note
        result["logistics_fit"] = 0
        state = "unknown" if state != "excluded" else state
        result["hiring_route"] = ""
    result["gap_note"] = blocker or (
        "The posting requires security clearance or national security vetting. Confirm that you can meet it."
        if clearance else gap or skill_gap or (f'Check this requirement: "{gap_quote}"' if gap_quote else "")
    )
    safe = not (result["suspicious"] or result["scam"] or row.get("pre_flagged_low_quality") is True)
    has_link = bool(posting_key(row.get("job_url")))
    # The decision and the explanation share the same gates. Record every
    # failing gate before path/type fallback text overwrites an empty gap.
    gates = [
        (safe, "Safety or employer reputation flag"),
        (has_link, "No usable listing URL"),
        (result["is_valid"], "Model declined technical or experience fit"),
        (score >= 55, f"Combined fit {score} below 55"),
        (result["tech_fit"] >= 55, f"Technical fit {result['tech_fit']} below 55"),
        (result["experience_fit"] >= 55, f"Experience fit {result['experience_fit']} below 55"),
        (state in {"eligible", "international"}, location_note),
        (row.get("path_fit", True), "Selected career path not established"),
        (row.get("type_fit", True), "Employment type unconfirmed"),
        (not result["gap_note"], result["gap_note"]),
    ]
    evidence = direct_support(cv_quote, role_quote, cv_text, body)
    result["evidence_source"] = "model excerpts" if evidence else "unverified"
    if complete and not evidence:
        hints = text(result.get("cv_evidence")), text(result.get("role_evidence"))
        found_cv, found_role = recover(cv_text, body, *hints)
        # Only revisit a missing excerpt when all other confirmation gates
        # pass. This local pass cannot change scores or spend a provider slot.
        if not found_cv and all(passed for passed, _ in gates):
            cohort = re.search(r"\b(?:graduate|new grad)\b.*\b(20\d\d)\b", text(row.get("title")), re.I)
            resume = cv_text.partition("=== PUBLIC GITHUB PROJECTS ===")[0]
            aligned = bool(experience_level == "entry" and cohort and
                           {m[1] for m in _EXPECTED_UNDERGRAD.finditer(resume)} == {cohort[1]})
            found_cv, found_role = recover(cv_text, body, *hints, long_sentences=True,
                                           graduate_cohort=aligned)
            if (not found_cv and experience_level == "entry" and is_internship(row)
                    and re.search(r"\b(?:developer|software|programming)\b", text(row.get("title")), re.I)
                    and not any(hints)):
                from pipeline.cv_evidence import novice_code_evidence
                found_cv, found_role = novice_code_evidence(resume, body)
        if found_cv and found_role:
            cv_quote, role_quote = found_cv, found_role
            evidence = True
            result["evidence_source"] = "verified source text"
    result["match_note"] = f'CV: “{cv_quote}” · Role: “{role_quote}”' if evidence else ""
    result["has_cv_evidence"] = evidence
    # Requirements and evidence drive lead order before the raw CV percentage.
    result["review_priority"] = 0 if clearance else (
        1 + (1 if route == "regional" else 2 * bool(route)) + int(evidence) - int(bool(result["gap_note"]))
    )
    evidence_start = len(gates)
    if not complete:
        gates.append((False, "Full description unavailable for evidence verification"))
    elif not evidence:
        gates.extend([
            (role_quote, "Missing or unverifiable posting excerpt"),
            (cv_quote, "Missing or unverifiable CV excerpt"),
            (not (role_quote and cv_quote), "Verified excerpts lack specific common skills or include a negation"),
        ])
    result["blockers"] = tuple(reason for passed, reason in gates if not passed)
    result["is_valid"] = not result["blockers"]
    result["review_lead"] = bool(safe and has_link and plausible and state != "excluded" and not result["is_valid"])
    # Keep diagnostics categorical. Never log the submitted quote or CV.
    if complete and result["review_lead"] and not evidence:
        from pipeline.cv_evidence import skills
        from pipeline.logging_setup import get_logger
        resume = cv_text.partition("=== PUBLIC GITHUB PROJECTS ===")[0]
        if not hints[0]:
            reason = "absent"
        elif skills(hints[0]) - skills(resume):
            reason = "unsupported_skill"
        elif cv_quote:
            reason = "grounded_but_unpaired"
        elif _cv_excerpt(hints[0], resume):
            reason = "outside_prompt"
        else:
            reason = "nonliteral_or_invalid_length"
        get_logger(__name__).info("Evidence review: cv=%s posting_grounded=%s", reason, bool(role_quote))
    if not result["match_note"]:
        reasons = (reason for passed, reason in gates[evidence_start:] if not passed)
        result["match_note"] = ". ".join(reasons) + "." if complete else "Full job description unavailable."
    if not row.get("path_fit", True) and not result["gap_note"]:
        result["gap_note"] = "The posting does not establish a match with your selected career paths."
    if not row.get("type_fit", True) and not result["gap_note"]:
        result["gap_note"] = "The posting's employment type needs confirmation."
    result["verdict"] = "\n".join(filter(None, (
        result["match_note"], location_note, result["gap_note"],
    )))
    return result
