"""Allocation controls. No inference, new budget, or discarded reserves."""
import pandas as pd

from QA.regression.test_open_role_turns import role, select
from pipeline.core_shortlist import split_shortlist
from pipeline.open_role_turns import fingerprint
from pipeline.retrieval import select_open_roles


def test_current_roles_with_a_known_experience_gap_do_not_reserve_an_employer_slot():
    older = [role(i) for i in range(25)]
    current = [role(100 + i, still_hiring=False, description="5 years of experience required.")
               for i in range(25)]
    window = select(current + older)
    assert window.still_hiring.sum() == 20
    assert len(window) == 45


def test_specific_skills_break_ties_without_losing_employer_diversity_or_history():
    pool = [role(i, description="Build Swift applications. Use Git and GitHub.")
            for i in range(23)]
    hits = [role(100 + i) for i in range(3)]
    cv = "Built Python applications. Git and GitHub."
    chosen = select_open_roles(pd.DataFrame(pool + hits), cv, "entry")
    assert set(chosen.posting_key) >= {row["posting_key"] for row in hits}
    history = {fingerprint(row): (True, 0) for row in hits}
    assert not set(select(pool + hits, history).posting_key) & {row["posting_key"] for row in hits}
    diverse = [role(200 + i, company=f"Studio {i}", description="Ship new features.") for i in range(19)]
    assert select(diverse + hits).company.nunique() == 20


def test_unresolved_series_cannot_fill_the_shortlist_when_other_employers_compete():
    def unresolved(i, company):
        return role(i, company=company, hiring_route="", has_location_evidence=False,
                    _no_known_gap=True, title=f"Software Engineer, specialty {i}")

    series = [unresolved(i, "Bulk") for i in range(14)]
    other = [unresolved(50 + i, f"Other {i}") for i in range(8)]
    ready = [role(100 + i, company="First party", _no_known_gap=True) for i in range(3)]
    rows = pd.DataFrame(series + other + ready)
    primary, reserve = split_shortlist(rows, 6, 2, ("backend",))
    assert len(primary) == 8 and len(reserve) == len(rows) - 8
    assert primary.company.tolist().count("First party") == 3
    assert primary.company.tolist().count("Bulk") == 1
    assert set(primary.posting_key) | set(reserve.posting_key) == set(rows.posting_key)
    primary, reserve = split_shortlist(pd.DataFrame(series), 6, 2, ("backend",))
    assert len(primary) == 8 and len(reserve) == 6
