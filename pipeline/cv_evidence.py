"""Recover literal evidence without treating an inferred skill as a CV fact."""
import re
from html import unescape

_ALIASES = {
    "llms": "llm", "powerbi": "power bi", "reactnative": "react native", "springboot": "spring boot",
    "postgresql": "postgres", "node.js": "nodejs", "react.js": "react",
    "vue.js": "vue", "next.js": "nextjs", "k8s": "kubernetes",
    "c sharp": "c#", "golang": "go",
    "restful": "rest", "gcp": "google cloud",
    "html5": "html", "css3": "css",
}
_TERMS = set("""
python postgres docker linux ubuntu java javascript typescript ruby rust scala php kotlin swift elixir
fastapi django flask spring laravel sql mysql sqlite mongodb redis dynamodb supabase
react vue angular nodejs nextjs graphql rest express flutter android ios
pandas numpy spark airflow snowflake dbt kafka databricks lightgbm pytorch tensorflow
scikit-learn langchain faiss pgvector rag llm huggingface transformers
aws azure git kubernetes terraform ansible jenkins bash github gitlab pytest selenium playwright
etl pyspark tableau powerbi oracle elasticsearch swiftui reactnative nestjs angularjs symfony grpc
nginx prometheus grafana openshift springboot junit sqlalchemy rabbitmq opencv keras cuda
figma html css embedded firmware verilog matlab cybersecurity c++ c# .net ci/cd
fpga vhdl rtos microcontroller siem autocad solidworks godot
""".split()) | {
    "unreal engine",
    "google cloud", "machine learning", "computer vision", "natural language processing",
    "data engineering", "power bi", "data pipelines", "semantic search", "retrieval augmented generation",
    "react native", "spring boot", "deep learning", "unit testing", "penetration testing", "ruby on rails",
}
_SUPPORTING = {"git", "github", "gitlab", "ci/cd", "rest"}
_SKILL = re.compile(r"(?<![\w+#])(?:" +
                    "|".join(map(re.escape, sorted(_TERMS | set(_ALIASES), key=lambda k: (-len(k), k)))) +
                    r")(?![\w+#])", re.I)
_DENIAL = re.compile(
    # "Use Git without fear" describes fluency. Keep "without React" negative.
    r"\b(?:no|never|not|without(?!\s+fear\b)|lack(?:ing|s)?|unfamiliar|"
    r"(?:haven|don|didn|aren|isn|wasn|weren|can|couldn|doesn)['’]t|cannot|"
    r"planning to|plan to|want to|learning to|hope to|interested in learning|aspiring|"
    r"desired|wanted|not yet|will learn|looking to learn|would like to learn|intend to learn)\b", re.I)
_ACTION = re.compile(
    r"\b(?:I build|I develop|built|implemented|created|developed|deployed|maintained|tested|trained|integrated|"
    r"designed|automated|wrote|optimized|shipped|debugged|delivered|migrated|engineered|"
    r"programmed|using|utilized|used)\b", re.I)
_ROLE = re.compile(
    r"^(?:basic\s+|comfortable (?:with|using)\b)|"
    r"\b(?:you(?:['’]re| are) comfortable (?:with|using)|you(?:['’]ll| will) work (?:in|with)|"
    r"develop|build|implement|create|use|using|maintain|design|deploy|train|knowledge|"
    r"proficiency|experience|familiarity|skills?|requirements?|required|expertise|"
    r"proficient|software delivery|working with|deliver|write|strong|hands.on|test|integrate)\b", re.I)


def is_skill_name(value):
    return bool(_SKILL.fullmatch(value.strip()))


def skills(s):
    hits = {m[0].casefold() for m in _SKILL.finditer(s)}
    # Ordinary English uses of these words do not demonstrate tool experience.
    if re.search(r"\b(?:microsoft excel|excel (?:spreadsheets?|workbooks?|macros?|dashboards?|formulas?|vba|pivot tables?))\b", s, re.I):
        hits.add("excel")
    if re.search(r"\bunity(?:3d| (?:engine|games?|3d|editor|projects?|scripts?|shaders?))\b", s, re.I):
        hits.add("unity")
    if re.search(r"\bGo(?:lang)?\b(?=,|/| and | programming| developer| engineer)", s):
        hits.add("go")
    return {_ALIASES.get(term, term) for term in hits}


_INDIRECT = re.compile(
    r"\b(?:(?:our |my )?(?:clients?|customers?|partners?) (?:requires?|uses?|needs?|wanted|asked|used)|"
    r"(?:our team|the team|my colleagues?|my teammates?) (?:built|developed|used|implemented)|"
    r"seeking|training in|want to learn|optional|nice to have|preferred)\b", re.I)
_SKILLS_LIST = re.compile(r"^(?:technical )?(?:skills|technologies|languages|tools|stack)\s*:", re.I)
# The action and its object must belong to the applicant. In particular a
# quoted technology inside a relative clause can belong to another actor.
_OTHER_ACTOR = re.compile(
    r"\b(?:customers?|clients?|partners?|founders?|teams?|colleagues?)\s+"
    r"(?:(?:who|that|which)\s+)?(?:(?:is|are|was|were|will)\s+)?"
    r"(?:use[sd]?|using|ship(?:s|ping|ped)?|build(?:s|ing)?|built|develop(?:s|ing|ed)?)\b", re.I)
_ASSIGNED = re.compile(
    r"^(?:you(?:['’]ll| will) (?:be |work directly with (?:our founder|the team)"
    r"(?:, [\w’-]+(?: [\w’-]+){0,3} ?)?, )|you are responsible for )"
    r"(?:shipping|building|testing|maintaining|deploying|implementing|developing)\s+"
    r"(?:new |our |the )?(?:features?|improvements?|services?|tools?|applications?|"
    r"models?|systems?|pipelines?|tests?|firmware|software|apis?|sdks?|dashboards?)\b", re.I)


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
    return not (_DENIAL.search(context) or _INDIRECT.search(context) or _OTHER_ACTOR.search(context)
                or _SKILLS_LIST.match(context))


def direct_support(cv_quote, role_quote, cv, body):
    common = (skills(cv_quote) & skills(role_quote)) - _SUPPORTING
    return bool(common and not _SKILLS_LIST.match(cv_quote)
                and positive(cv_quote, cv.partition("=== PUBLIC GITHUB PROJECTS ===")[0])
                and positive(role_quote, body))


def _lines(source, action, *, long_sentences=False):
    for raw in re.split(r"\n|(?<=[.!?])\s+", source):
        line = raw.strip(" -*•◦")
        if len(line) < 8 or _DENIAL.search(line) or _INDIRECT.search(line) or _OTHER_ACTOR.search(line):
            continue
        assigned = bool(action is _ROLE and _ASSIGNED.match(line)
                        and not re.search(r"\b(?:or|but|if|instead|except|only|unless|who|which)\b|[;/]", line, re.I))
        if re.search(r"https?://|@|\+?\d[\d -]{8,}\d|(?:our (?:customers|clients|partners)|we work |preferred|optional|nice to have)", line, re.I):
            continue
        if len(line) > 170:
            # Reject ambiguous sentences before shortening. Never extract
            # two independent requirements from a clipped alternative.
            if not long_sentences or re.search(
                r"\b(?:or|either|one of|instead|except|but|unless|if|rather|only|alternatively)\b|[/;]",
                line, re.I,
            ):
                continue
            line = line[:171].rsplit(" ", 1)[0]
            if action is _ACTION and not _ACTION.match(line):
                continue
            if len(line) > 170 or not (action.search(line) or assigned) or not positive(line, source):
                continue
        terms = skills(line)
        if terms:
            yield line, terms, bool(action.search(line) or assigned)


# Some parsers flatten qualification bullets into one long paragraph. Keep
# the actual words of each requirement so recovered evidence stays quotable.
_ROLE_BREAK = re.compile(
    r"(?i:(?<!\bno)(?<!\bnot)(?<!\bwithout))\s+(?=(?:Experience (?:with|in|using)|Professional or academic|Confidence to|"
    r"Track record of|Proficiency in|Strong|Ability to|Excellent|Knowledge of|"
    r"Familiarity with|Exceptional|Undergraduate|Personal projects|Passion for|"
    r"Professional written|Nice[- ]to[- ]have|Additional skills|What we|We offer)\b)")
# A preferred distribution narrows a preference, not the requirement to use Linux.
_LINUX_PREFERENCE = re.compile(r"(?<=Linux) \((?:Debian|Ubuntu)(?: or (?:Debian|Ubuntu))? preferred\)", re.I)
_FRAMEWORK_PAIR = re.compile(
    r"(?P<language>python|java|scala|c\+\+) and (?:at least )?one (?:machine learning|ML) framework\.?", re.I)
_ML_FRAMEWORKS = {"pytorch", "tensorflow", "scikit-learn", "keras"}


def _required_sections(body):
    from pipeline.core_match import _OPTIONAL_SECTION, _SECTION_END

    # Preserve required sections after a preference list and never combine
    # excerpts from opposite sides of a removed section.
    optional = False
    headings = rf"({_OPTIONAL_SECTION.pattern}|{_SECTION_END.pattern})"
    for section in re.split(headings, unescape(body), flags=re.I):
        if _OPTIONAL_SECTION.fullmatch(section.casefold()):
            optional = True
        elif _SECTION_END.fullmatch(section.casefold()):
            optional = False
        elif not optional:
            yield re.sub(r"[ \t]+", " ", section)


def _duties(body, *, long_sentences=False):
    for section in _required_sections(body):
        # HTML link text can put a person's name on its own line. Join
        # only a comma-delimited apposition in an applicant duty. Keep
        # whitespace before the second comma so the quote stays literal.
        section = re.sub(
            r"(?i)(you(?:['’]ll| will) work directly with (?:our founder|the team),)"
            r"\s*\n\s*([\w’-]+(?: [\w’-]+){0,3})\s*\n\s*(, [a-z]+ing\b)",
            r"\1 \2 \3", section)
        lines = _ROLE_BREAK.sub("\n", _LINUX_PREFERENCE.sub("\n", section))
        for quote, terms, duty in _lines(lines, _ROLE, long_sentences=long_sentences):
            if pair := _FRAMEWORK_PAIR.fullmatch(quote):
                # A broad mention of machine learning cannot prove use of
                # a framework. Keep the language as the literal anchor.
                yield quote, {pair["language"].casefold()}
            elif duty or (re.match(r"^Data work (?:against|with|using) ", quote, re.I)
                          and len(terms - _SUPPORTING) >= 2
                          and re.search(r"(?im)^what you (?:would|will) work on[ \t]*\n"
                                        r"(?:[^\n]{1,200}\n){0,3}" + re.escape(quote), section)):
                yield quote, terms


def novice_code_evidence(cv, body):
    """An entry internship's basic code-edit task can be proven by actual coding work."""
    duties = re.compile(
        r"(?:make (?:small )?changes to (?:existing )?code(?: with guidance)?|"
        r"help identify and fix bugs|modify existing code under supervision)\.?", re.I)
    if not re.search(r"\b(?:beginners|students|programming fundamentals|basic understanding of programming)\b",
                     body, re.I):
        return "", ""
    for section in _required_sections(body):
        for line in section.splitlines():
            role = line.strip(" -*•")
            if not duties.fullmatch(role) or not positive(role, body):
                continue
            for quote, terms, action in _cv_lines(cv):
                if (action and terms & _LANGUAGES and positive(quote, cv)
                        and re.match(r"^(?:built|developed|implemented|wrote|maintained)\b", quote, re.I)
                        and re.search(r"\b(?:API|app|application|service|agent|software|code|library|SDK)\b",
                                      quote, re.I)):
                    if "bugs" in role.lower() and not re.search(r"\b(?:debugged|fixed bugs)\b", quote, re.I):
                        continue
                    return quote, role
    return "", ""


_CATEGORY_NAME = (r"(?:programming(?: languages)?|engineering|frameworks|languages|tools|"
                  r"backend|frontend|databases|cloud|devops|ai & ml|ml|llm apps)")
_CATEGORY = re.compile(rf"^{_CATEGORY_NAME}\s*:?\s+", re.I)
_FLAT_SKILLS = re.compile(
    rf"\bTechnical Skills[ \t]*:?[ \t]+(?={_CATEGORY_NAME}\b)([^\r\n•◦]+?)"
    r"(?=\s+(?:education|certifications?|experience|projects|awards|interests|volunteering|"
    r"employment|professional experience|work experience|courses?|learning|references|"
    r"objectives?|training|hobbies)\b|[\r\n•◦]|$)", re.I)


def _restore_sections(cv):
    """Recover headings lost when a PDF reader joined lines with spaces."""
    def split_categories(match):
        prefix = re.split(r"[\n.!?;•◦]", cv[max(0, match.start() - 100):match.start()])[-1]
        if _DENIAL.search(prefix) or _INDIRECT.search(prefix):
            return match[0]
        categories = re.split(rf"\s+(?={_CATEGORY_NAME}\s*:?\s+)", match[1], flags=re.I)
        return "\nTechnical Skills\n" + "\n".join(categories) + "\n"

    return re.sub(r"(?<=\S)[ \t]+(?=[•◦])", "\n", _FLAT_SKILLS.sub(split_categories, cv))


def _cv_lines(cv, *, long_sentences=False):
    """Pair a project's technology line with the adjacent work bullet only."""
    cv = _restore_sections(cv)
    for quote, terms, action in _lines(cv, _ACTION, long_sentences=long_sentences):
        if action or _SKILLS_LIST.match(quote):
            yield quote, terms, action
    lines = cv.splitlines()
    in_skills = False
    for i, line in enumerate(lines):
        line = line.strip()
        if line.casefold() in {"technical skills", "skills"}:
            in_skills = True
            continue
        if not line or len(line) > 170 or not skills(line):
            in_skills = False
            continue
        if in_skills and _CATEGORY.match(line) and positive(line, cv):
            # Secondary evidence only. Never display a skill list as work.
            yield line, skills(line), False
            continue
        in_skills = False
        if i + 1 == len(lines) or len(skills(line)) < 2:
            continue
        if not all(_SKILL.fullmatch(token.strip()) for token in line.split(",")):
            continue
        work = lines[i + 1].strip()
        quote = line + " " + work
        bullet = re.match(r"^[•◦*-]\s+(.+)", work)
        if not bullet or len(quote) > 170 or re.search(r"https?://|@|\d{8,}", work):
            continue
        describes_work = _ACTION.match(bullet[1]) or re.match(r"(?:Answers|Ranks|Analyzes|Processes|Extracts)\b", bullet[1])
        if describes_work and positive(quote, cv):
            yield quote, skills(line), True


def basic_skills_proven(quote, body, cv):
    """Resolve only a complete basic requirement backed by applied work."""
    match = re.fullmatch(r"basic (?:understanding|knowledge) of (.+?)\.?", quote, re.I)
    if not match:
        return False
    parts = re.split(r",\s*(?:and\s+)?|\s+and\s+", match[1], flags=re.I)
    if not all(is_skill_name(part) for part in parts):
        return False
    phrase = quote.rstrip(".").casefold()
    if body.casefold().count(phrase) != 1 or not any(
        line.strip().rstrip(".").casefold() == phrase for line in body.splitlines()
    ):
        return False
    source = cv.partition("=== PUBLIC GITHUB PROJECTS ===")[0]
    required = skills(match[1])
    if any(_DENIAL.search(line) and required & skills(line) for line in source.splitlines()):
        return False
    applied = set().union(*(terms for snippet, terms, action in _cv_lines(source)
                            if action and positive(snippet, source)))
    return required <= applied


_BEGINNER_CODING = re.compile(
    r"\bWe (?:welcome|are (?:very much )?open to) beginners\b[^.!?;\n]{0,65}?"
    r"\brequire (?:you to have )?some (?:coding|programming) experience[.,]", re.I)
_LANGUAGES = set("python java javascript typescript kotlin swift c++ c# go rust scala php ruby".split())


def _graduate_project(lines, cv, body):
    """Accept project work when a graduate role explicitly allows any language."""
    requirement = _BEGINNER_CODING.search(body)
    if not requirement or not positive(requirement[0], body):
        return "", ""
    if not re.search(r"\byou can (?:use|get started with) any (?:mainstream )?programming language"
                     r"(?:[.!]|, with (?:the (?:most )?common )?examples\b)", body, re.I):
        return "", ""
    for quote, terms, action in lines:
        if (action and len(terms - _SUPPORTING) >= 2 and terms & _LANGUAGES
                and re.match(r"(?:built|developed|implemented|created|wrote)\b", quote, re.I)
                and positive(quote, cv)):
            return quote, requirement[0].rstrip(",")
    return "", ""


_MODEL_API = re.compile(
    r"(\w+)(?:(,)| or) (\w+)(?(2) or both)[;,] (?:some )?experience with APIs and "
    r"(?:language models|LLMs)\.?", re.I)
_MODEL_WORK = re.compile(r"\b(?:LLMs?|(?:large )?language models?|Gemini API|GPT-\d\w*)\b", re.I)
_PROJECT_EXAMPLE = r"(?:an? )?(?:project|hackathon entry|open-source contribution)"
_MODEL_PROJECT = re.compile(
    r"(?:You )?write (?:good )?code in (\w+) or (\w+) and (?:have )?built "
    r"(?:something|a project|an application) with (?:LLMs|large language models)"
    rf"(?:: {_PROJECT_EXAMPLE}(?:(?:, |,? or ){_PROJECT_EXAMPLE})*)?\.?", re.I)
_SHIP_AI = re.compile(
    r"You (?:have )?built and shipped (?:something with AI|an AI (?:project|product|application))"
    r"(?:, whether [^.!?]+)?\.?", re.I)
_SHIP_PRODUCT = re.compile(r"(?:Build and )?ship end-to-end product features (?:that|for) [^.!?]+\.?", re.I)
_DELIVERED = re.compile(
    r"^(?:(?:built|developed|implemented|created) and )?(?:shipped|launched|released|deployed to production)\b",
    re.I)


def _project_match(cv_lines, cv, body):
    """Require a single work excerpt proving each part of a project requirement."""
    for section in _required_sections(body):
        for raw in re.split(r"\n|(?<=[.!?])\s+", section):
            role = raw.strip(" -*•◦")
            if len(role) > 170:
                continue
            pair = _MODEL_API.fullmatch(role)
            project = _MODEL_PROJECT.fullmatch(role)
            ai = _SHIP_AI.fullmatch(role)
            product = _SHIP_PRODUCT.fullmatch(role)
            if not (pair or project or ai or product) or not positive(role, body):
                continue
            for quote, terms, action in cv_lines:
                if not (action and terms & _LANGUAGES and positive(quote, cv)):
                    continue
                if re.search(r"\b\w+\.(?:com|io|app|org|net|dev)\b|;|\b(?:or|instead|except)\b", quote, re.I):
                    continue
                if pair or project:
                    languages = (pair[1], pair[3]) if pair else project.groups()
                    options = {lang.casefold() for lang in languages}
                    if (re.match(r"^(?:built|developed|implemented|created|integrated)\b", quote, re.I)
                            and options <= _LANGUAGES and options & terms and _MODEL_WORK.search(quote)
                            and (project or re.search(r"\bAPIs?\b", quote, re.I))):
                        return quote, role
                elif _DELIVERED.match(quote) and not re.search(r"\b(?:staging|demo|prototype|tutorial)\b", quote, re.I):
                    if ai and re.search(r"\b(?:AI|LLM)[ -](?:agent|assistant|tool|app|product|system|chatbot)\b", quote, re.I):
                        return quote, role
                    if (product and re.search(r"\b(?:users|customers)\b", role, re.I)
                            and re.search(r"\bend-to-end\b.+\bfeatures?\b.+\b(?:users|customers)\b", quote, re.I)):
                        return quote, role
    return "", ""


def recover(cv, body, cv_hint, role_hint, *, long_sentences=False, graduate_cohort=False):
    """Require shared concrete project evidence or two distinct technologies.

    Accept the second technology from an explicit CV skills list, but always
    display a project or work excerpt. Reject fabricated technical hints.
    """
    cv = cv.partition("=== PUBLIC GITHUB PROJECTS ===")[0]
    if not cv or not body or _DENIAL.search(cv_hint) or _DENIAL.search(role_hint):
        return "", ""
    if skills(cv_hint) - skills(cv) or skills(role_hint) - skills(body):
        return "", ""
    cv_lines = list(_cv_lines(cv, long_sentences=long_sentences))
    if graduate_cohort:
        project, requirement = _graduate_project(cv_lines, cv, body)
        if project:
            return project, requirement
    roles = list(_duties(body, long_sentences=long_sentences))
    cv_terms = set().union(*(terms for _, terms, _ in cv_lines))
    # Alternatives within a single clause supply one signal. Two distinct
    # requirements (e.g. language and operating system) can both offer choices.
    groups = set()
    for role, requested in roles:
        if _FRAMEWORK_PAIR.fullmatch(role) and requested <= cv_terms and cv_terms & _ML_FRAMEWORKS:
            groups.add(frozenset(cv_terms & _ML_FRAMEWORKS))
        # "Python or Java and have built systems with LLMs" has a
        # language choice plus a distinct work requirement. Preserve
        # alternatives within each clause and quote the original text.
        clauses = re.split(
            r"\s+and\s+(?=(?:you\s+)?(?:have|has)\s+(?:built|used|developed|deployed|implemented)\b)",
            role, flags=re.I,
        )
        for clause in clauses:
            common = (cv_terms & requested & skills(clause)) - _SUPPORTING
            if re.search(r"\b(?:or|one of)\b", clause, re.I):
                if common:
                    groups.add(frozenset(common))
            else:
                groups.update(frozenset([term]) for term in common)
    if not any(a.isdisjoint(b) for a in groups for b in groups):
        return _project_match(cv_lines, cv, body)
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
