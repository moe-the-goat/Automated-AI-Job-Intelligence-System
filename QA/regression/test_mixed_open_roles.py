"""Check mixed local and direct-employer traffic before scoring."""
from QA.regression.test_open_role_turns import role, select
from pipeline.core_shortlist import split_shortlist


def test_local_volume_does_not_reserve_slots_outside_the_search():
    employers = [role(i, origin="global") for i in range(25)]
    local = [role(100 + i, still_hiring=False, origin="local", hiring_route="local",
                  location="Ramallah", _complete_source=False) for i in range(39)]
    for mismatch in (dict(path_fit=False, path_matches=()), dict(type_fit=False),
                     dict(has_location_evidence=False, hiring_route="unknown")):
        current = [dict(row, **mismatch) for row in local]
        window = select(current + employers)
        assert window.posting_key.tolist()[:39] == [row["posting_key"] for row in current]
        assert window.still_hiring.sum() == 20
        primary, _ = split_shortlist(window, 30, 5, ("backend",))
        assert len(primary) == 35
        assert primary.still_hiring.sum() == 20
        assert "local" in set(primary.origin)


def test_aligned_local_roles_still_reserve_capacity_in_a_mixed_pool():
    employers = [role(i, origin="global") for i in range(25)]
    local = [role(100 + i, still_hiring=False, origin="local", hiring_route="local",
                  location="Ramallah", path_fit=i < 18, path_matches=("backend",) if i < 18 else ())
             for i in range(39)]
    window = select(local + employers)
    assert window.still_hiring.sum() == 17
    assert len(window) == 39 + 17
