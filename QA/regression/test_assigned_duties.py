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
