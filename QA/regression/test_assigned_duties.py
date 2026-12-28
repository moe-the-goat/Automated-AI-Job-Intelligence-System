from pipeline.cv_evidence import recover, direct_support


def test_action_belongs_to_applicant_across_technical_paths():
    for pair in ("Python and PostgreSQL", "React and TypeScript", "JavaScript and Node.js",
                 "Swift and iOS", "PyTorch and Python", "Pandas and scikit-learn", "SQL and Tableau",
                 "Spark and Airflow", "Kubernetes and Terraform", "Selenium and pytest",
                 "SIEM and Python", "FPGA and Verilog", "Godot and C++"):
        cv = f"Built a production project with {pair}."
        duty = f"You’ll work directly with the team, shipping improvements to our tools in {pair}."
        assert recover(cv, duty, "", "") == (cv, duty)
        for bad in (f"Our founder is shipping improvements in {pair}.",
                    f"You’ll work directly with the team, shipping tools to clients who use {pair}.",
                    f"You will be shipping improvements in {pair} or Rust.",
                    f"You will not be shipping improvements in {pair}."):
            assert not recover(cv, bad, "", "", long_sentences=True)[0]
        foreign = f"You’ll work with the team, but our customer is shipping improvements in {pair}."
        assert not direct_support(cv, pair, cv, foreign)
        assert not recover(cv, foreign, "", "")[0]


def test_long_duty_preserves_quotes_and_negation():
    cv = "Built a Python automation tool. Developed TypeScript services."
    duty = ("You’ll work directly with our founder, Alex Taylor, shipping features and improvements "
            "to our developer tools, including our CLI, Python and TypeScript SDKs, and browser extensions.")
    left, right = recover(cv, duty, "", "", long_sentences=True)
    assert left and left in cv and right and right in duty
    assert not recover(cv, duty.rstrip(".") + " but not Python.", "", "", long_sentences=True)[0]


def test_html_name_breaks_keep_a_literal_applicant_quote():
    cv = "Developed Python and TypeScript services."
    role = ("You’ll work directly with our founder,\nAlex Taylor\n, shipping improvements "
            "to our tools in Python and TypeScript.")
    left, right = recover(cv, role, "", "")
    assert left and right and right in " ".join(role.split())
    assert not recover(cv, role.replace("Alex Taylor", "not our team"), "", "")[0]
    assert not recover(cv, role.replace("You’ll", "Customers will"), "", "")[0]


def test_named_data_tools_need_a_matching_responsibility_section():
    cv = "Built a data service with Postgres and Supabase."
    role = "Data work against Postgres through Supabase."
    assert recover(cv, "What you would work on\n" + role, "", "") == (cv, role)
    assert not recover(cv, "Our customers\n" + role, "", "")[0]


def test_basic_code_tasks_still_require_actual_work_and_no_other_blockers():
    from pipeline.core_match import assess_match
    body = "Students welcome.\nMake small changes to existing code with guidance."
    row = dict(title="Developer Intern", job_url="https://example.org/jobs/1", location="Ramallah")
    verdict = dict(tech_fit=83, experience_fit=71, is_valid=True, scam=False, suspicious=False)
    def check(cv, **options):
        return assess_match(dict(row, **options), dict(verdict), cv, body, "entry")["is_valid"]
    cv = "Built a Python application for support engineers."
    assert check(cv)
    assert not check("Skills: Python and TypeScript")
    assert not check(cv, title="Senior Developer")
    assert not check(cv, location="Remote")
    assert not check(cv, type_fit=False)
