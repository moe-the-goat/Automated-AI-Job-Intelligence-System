"""Check literal prerequisites that a positive model verdict might omit."""
import re

from pipeline.cv_evidence import is_skill_name, positive, skills


_SECTION = re.compile(
    r"^(?:(?P<required>(?:mandatory|required|essential|minimum|basic) (?:skills|qualifications|experience)"
    r"|requirements|must[- ]haves?|(?:what )?you bring|what you need|what we are looking for in you)"
    r"|(?P<optional>(?:bonus|preferred)(?: skills| qualifications)?|nice[- ]to[- ]haves?"
    r"|additional skills that you might also bring)"
    r"|responsibilities|benefits|what we offer|skills and tools|our (?:stack|tools)|how to apply"
    r"|what you(?:['’]ll| will) do)"
    r"(?:\s*:\s*|$)", re.I)
_OPTIONAL = re.compile(
    r"\b(?:optional|preferred|desirable|bonus|a plus|nice[- ]to[- ]have|not required|"
    r"no (?:prior )?production|or equivalent|or (?:academic|personal|side) projects?)\b", re.I)
_OBLIGATION = re.compile(r"\b(?:must|mandatory|essential|required)\b", re.I)
_PREFIX = re.compile(
    r"^(?:(?:you|candidates?|applicants?) must (?:have |know |be )?)?"
    r"(?:(?:strong |solid |hands-on |prior )?(?:(?:experience|proficiency|proficient|fundamentals) (?:with|in|using)"
    r"|(?:working )?knowledge of|familiarity with) )?", re.I)
_SUFFIX = re.compile(r" (?:is |are )?(?:required|mandatory|essential)$", re.I)
_PRODUCTION = re.compile(r"\bproduction\b(?![- ](?:ready|grade|like))", re.I)
_PAST_WORK = re.compile(
    r"^(?:(?:(?:you|candidates?|applicants?) (?:must )?)?have |you['’]ve )?"
    r"(?:\d+\+? years? (?:of )?(?:backend engineering |software engineering )?experience"
    r"|(?:(?:prior|previous|proven|hands-on|real-world|professional|production) )*experience"
    r"|shipped|deployed|operated|maintained|released|built)\b", re.I)
_APPLIED = re.compile(
    r"\b(?:shipped|deployed|operated|maintained|released|built|managed|supported|monitored|"
    r"ran|debugged|developed|delivered|production experience)\b", re.I)
_OTHER = re.compile(r"\b(?:our team|the team|my teammates?|my colleagues?|our clients?)\b", re.I)
_STRONG = re.compile(
    r"^strong (?:development skills in (?P<languages>[^;]+?)"
    r"(?:,? with experience (?:using|in|with) (?P<framework>React|Vue|Angular) or similar front[- ]?end frameworks?)?"
    r"|(?P<language>[\w.+#]+) skills,? including (?P<tools>.+))$", re.I)
_LEARN_EITHER = re.compile(
    r"^(?:development languages: )?proficient in using [\w -]+ including (.+?), "
    r"with an openness to learning (?:and adapting to )?([\w+#.]+), or the other way around$", re.I)
_PROFESSIONAL = re.compile(
    r"^(?:prior )?professional experience (?:with|in|using) (?:at least )?one "
    r"(?:back[- ]?end|programming) language\b", re.I)
_WORK = re.compile(r"^(?:work experience|professional experience|employment(?: history)?|work history):?$", re.I)
_END_WORK = re.compile(
    r"^(?:(?:academic|personal|selected|technical) )?(?:projects?|skills|education|coursework|"
    r"certifications?|volunteering|internships?)\b", re.I)
_JOB_ACTION = re.compile(
    r"\b(?:built|maintained|used|shipped|deployed|wrote|implemented|created|delivered|"
    r"integrated|developed|designed|tested|automated|programmed|optimized|migrated)\b", re.I)


def _professional_languages(source, evidence):
    """An unrelated job title or skill list cannot establish work in the language."""
    work = False
    for raw in source.splitlines():
        line = raw.strip(" •◦-*\t")
        if _WORK.fullmatch(line):
            work = True
        elif _END_WORK.match(line):
            work = False
        for sentence in re.split(r"[;•◦]|(?<=[.!?])\s+", raw):
            if sentence not in evidence or re.search(r"\b(?:internship|coursework|personal project)\b", sentence, re.I):
                continue
            if (work and _JOB_ACTION.search(sentence)) or re.search(r"\bprofessional experience\b", sentence, re.I):
                yield from skills(sentence)


def _clauses(body):
    section = None
    for line in re.split(r"[\n;•◦]|(?<=[.!?])\s+", body):
        clause = line.strip(" \t\r-*").rstrip(".!?")
        heading = _SECTION.match(clause)
        if heading:
            section = heading.lastgroup
            clause = clause[heading.end():]
        if not clause or _OPTIONAL.search(clause):
            continue
        explicit = bool(_OBLIGATION.search(clause))
        if section != "optional" or explicit:
            yield clause, explicit or section == "required"


_SYSTEMS = tuple(re.compile(pattern, re.I) for pattern in (
    r"\b(?:data pipelines?|distributed data processing systems?)\b",
    r"\b(?:llm|language model)[- ]agents?\b",
    r"\bfull[- ]?stack\b",
))


def _production_gap(clause, evidence):
    # In "pipelines or distributed data processing systems in production"
    # the environment qualifies either alternative. A separate academic
    # alternative, on the other hand, does not require production experience.
    domains = [pattern for pattern in _SYSTEMS if pattern.search(clause)]
    required = skills(clause)
    if re.search(r"\bor\b", clause, re.I):
        if not re.search(r"\bdata pipelines? or distributed data processing systems? in production\b", clause, re.I):
            return False
        required = required - {"data pipelines"}
    return not any(_PRODUCTION.search(line) and _APPLIED.search(line)
                   and all(pattern.search(line) for pattern in domains)
                   and required <= skills(line) for line in evidence)


def qualification_gaps(body, cv):
    """Return independent experience and skill gaps without changing the score gates."""
    source = cv.partition("=== PUBLIC GITHUB PROJECTS ===")[0]
    evidence = None
    for clause, required in _clauses(body):
        production = _PRODUCTION.search(clause) and (_PAST_WORK.match(clause) or re.match(
            r"^you (?:are (?:a |an )?[^.]{0,65}engineer who writes (?:high-quality )?production \w+"
            r"|can (?:set up .{0,80}to )?deploy, monitor and operate services in production)\b",
            clause, re.I))
        professional = _PROFESSIONAL.match(clause)
        strong = _STRONG.fullmatch(clause)
        either = _LEARN_EITHER.match(clause)
        if not (production or required or professional or strong or either):
            continue
        if evidence is None:
            evidence = {line for line in re.split(r"[\n;•◦]|(?<=[.!?])\s+", source)
                        if line.strip() and not _OTHER.search(line) and positive(line, source)}
        if either and all(is_skill_name(name) for name in re.split(r" and ", either[1], flags=re.I) + [either[2]]):
            known = set().union(*(skills(line) for line in evidence))
            if not (skills(either[1]) <= known or skills(either[2]) <= known):
                return "", f"Check this required skill: {clause[:160]}."
            continue
        if professional:
            languages = {"python", "typescript", "javascript", "ruby", "java", "go", "php", "c#", "c++",
                         "kotlin", "scala", "rust"}
            if languages.isdisjoint(_professional_languages(source, evidence)):
                return f"Verify professional experience: {clause[:160]}.", ""
            continue
        if production:
            if _production_gap(clause, evidence):
                return f"Verify production experience: {clause[:160]}.", ""
            continue
        # Only plain lists with unambiguous conjunctions or alternatives.
        if strong:
            phrase = strong["languages"] or f"{strong['language']}, {strong['tools']}"
        else:
            phrase = _SUFFIX.sub("", _PREFIX.sub("", clause, count=1))
            phrase = re.split(r", and (?:enough |the ability |a willingness )", phrase, flags=re.I)[0]
        parts = re.split(r",\s*(?:(?:and|or)\s+)?|\s+(?:and|or)\s+", phrase, flags=re.I)
        if not all(part == "C" or is_skill_name(part) for part in parts):
            continue
        available = set().union(*(skills(line) for line in evidence if not strong or _JOB_ACTION.search(line)))
        if "C" in parts:
            # Standalone C is a language only in the context of this explicit list.
            has_c = any(re.search(r"(?<![\w+#])C(?![\w+#])", line) for line in evidence)
            if re.search(r"\bor\b", phrase, re.I):
                if has_c:
                    continue
            elif not has_c:
                return "", f"Check this required skill: {phrase}."
        if strong and strong["framework"] and not (
                available & {"react", "vue", "angular", "nextjs", "angularjs"}):
            return "", f"Check this required skill: {clause[:160]}."
        alternatives = re.search(r"\bor\b", phrase, re.I)
        if alternatives and re.search(r"\band\b", phrase, re.I):
            continue
        if not (skills(phrase) & available if alternatives else skills(phrase) <= available):
            return "", f"Check this required skill: {phrase}."
    return "", ""
