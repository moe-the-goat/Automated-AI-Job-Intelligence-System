"""Recover literal evidence without treating an inferred skill as a CV fact."""
import re

_ALIASES = {
    "powerbi": "power bi", "reactnative": "react native", "springboot": "spring boot",
    "postgresql": "postgres", "node.js": "nodejs", "react.js": "react",
    "vue.js": "vue", "next.js": "nextjs", "k8s": "kubernetes",
    "c sharp": "c#", "golang": "go",
    "restful": "rest", "gcp": "google cloud",
}
_TERMS = set("""
python postgres docker linux ubuntu java javascript typescript ruby rust scala php kotlin swift
fastapi django flask spring laravel sql mysql sqlite mongodb redis dynamodb supabase
react vue angular nodejs nextjs graphql rest express flutter android ios
pandas numpy spark airflow snowflake dbt kafka databricks lightgbm pytorch tensorflow
scikit-learn langchain faiss pgvector rag llm huggingface transformers
aws azure git kubernetes terraform ansible jenkins bash github gitlab pytest selenium playwright
etl pyspark tableau powerbi oracle elasticsearch swiftui reactnative nestjs angularjs symfony grpc
nginx prometheus grafana openshift springboot junit sqlalchemy rabbitmq opencv keras cuda
figma html css embedded firmware verilog matlab cybersecurity c++ c# .net ci/cd
""".split()) | {
    "google cloud", "machine learning", "computer vision", "natural language processing",
    "data engineering", "power bi", "data pipelines", "semantic search", "retrieval augmented generation",
    "react native", "spring boot", "deep learning", "unit testing", "penetration testing", "ruby on rails",
}
_SUPPORTING = {"git", "github", "gitlab", "ci/cd", "rest"}
_SKILL = re.compile(r"(?<![\w+#])(?:" +
                    "|".join(map(re.escape, sorted(_TERMS | set(_ALIASES), key=lambda k: (-len(k), k)))) +
                    r")(?![\w+#])", re.I)
_DENIAL = re.compile(
    r"\b(?:no|never|not|without|lack(?:ing|s)?|unfamiliar|haven['’]t|don['’]t|didn['’]t|"
    r"planning to|plan to|want to|learning to|hope to|interested in learning|aspiring|"
    r"desired|wanted|not yet|will learn|looking to learn|would like to learn|intend to learn)\b", re.I)
_ACTION = re.compile(
    r"\b(?:I build|I develop|built|implemented|created|developed|deployed|maintained|tested|trained|integrated|"
    r"designed|automated|wrote|optimized|shipped|debugged|delivered|migrated|engineered|"
    r"programmed|using|utilized|used)\b", re.I)
_ROLE = re.compile(
    r"\b(?:develop|build|implement|create|use|using|maintain|design|deploy|train|knowledge|"
    r"proficiency|experience|familiarity|skills?|requirements?|required|expertise|"
    r"proficient|working with|deliver|write|strong|hands.on|test|integrate)\b", re.I)


def skills(s):
    hits = {m[0].casefold() for m in _SKILL.finditer(s)}
    if re.search(r"\bGo(?:lang)?\b(?=,|/| and | programming| developer| engineer)", s):
        hits.add("go")
    return {_ALIASES.get(term, term) for term in hits}


_INDIRECT = re.compile(
    r"\b(?:(?:our |my )?(?:clients?|customers?|partners?) (?:requires?|uses?|needs?|wanted|asked|used)|"
    r"(?:our team|the team|my colleagues?|my teammates?) (?:built|developed|used|implemented)|"
    r"seeking|training in|want to learn|optional|nice to have|preferred)\b", re.I)
_SKILLS_LIST = re.compile(r"^(?:technical )?(?:skills|technologies|languages|tools|stack)\s*:", re.I)


def positive(quote, source):
    # A literal substring can silently drop "never" at the start of a clause.
    if not quote or _DENIAL.search(quote):
        return False
    # Preserve section boundaries when an excerpt lies on a single line.
    phrase = " ".join(quote.casefold().split())
    lines = [" ".join(line.casefold().split()) for line in source.splitlines()]
    literal = re.compile(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)")
    body = next((line for line in lines if literal.search(line)), " ".join(lines))
    occurrence = literal.search(body)
    if not occurrence:
        return False
    i = occurrence.start()
    left = re.split(r"[.!?;]\s+", body[:i])[-1]
    right = re.split(r"[.!?;](?:\s+|$)", body[i + len(phrase):])[0]
    context = left + phrase + ("" if phrase.endswith((".", "!", "?")) else right)
    return not (_DENIAL.search(context) or _INDIRECT.search(context) or _SKILLS_LIST.match(context))


def direct_support(cv_quote, role_quote, cv, body):
    common = (skills(cv_quote) & skills(role_quote)) - _SUPPORTING
    return bool(common and not _SKILLS_LIST.match(cv_quote)
                and positive(cv_quote, cv.partition("=== PUBLIC GITHUB PROJECTS ===")[0])
                and positive(role_quote, body))


def _lines(source, action):
    for raw in re.split(r"\n|(?<=[.!?])\s+", source):
        line = raw.strip(" -*•◦")
        if not (8 <= len(line) <= 170) or _DENIAL.search(line) or _INDIRECT.search(line):
            continue
        if re.search(r"https?://|@|\+?\d[\d -]{8,}\d|(?:our (?:customers|clients|partners)|we work |preferred|optional|nice to have)", line, re.I):
            continue
        terms = skills(line)
        if terms:
            yield line, terms, bool(action.search(line))


def recover(cv, body, cv_hint, role_hint):
    """Require two distinct technologies and an action in both documents.

    Accept the second technology from an explicit CV skills list, but always
    display a project or work excerpt. Reject fabricated technical hints.
    """
    cv = cv.partition("=== PUBLIC GITHUB PROJECTS ===")[0]
    if not cv or not body or _DENIAL.search(cv_hint) or _DENIAL.search(role_hint):
        return "", ""
    if skills(cv_hint) - skills(cv) or skills(role_hint) - skills(body):
        return "", ""
    cv_lines = list(_lines(cv, _ACTION))
    roles = [(q, terms) for q, terms, duty in _lines(body, _ROLE) if duty]
    cv_terms = set().union(*(terms for q, terms, action in cv_lines if action or _SKILLS_LIST.match(q)))
    required = set().union(*(terms for _, terms in roles))
    overlap = cv_terms & required
    # Two alternative languages listed in one "one of" requirement are one signal.
    if len(overlap - _SUPPORTING) < 2 or all(
        re.search(r"\b(?:or|one of)\b", q, re.I) for q, terms in roles if terms & overlap
    ):
        return "", ""
    candidates = []
    for snippet, terms, action in cv_lines:
        if not action:
            continue
        for role, requested in roles:
            shared = terms & requested
            if shared - _SUPPORTING:
                candidates.append((len(shared), snippet, role))
    if not candidates:
        return "", ""
    _, cv_quote, role_quote = max(candidates, key=lambda item: item[0])
    return cv_quote, role_quote
