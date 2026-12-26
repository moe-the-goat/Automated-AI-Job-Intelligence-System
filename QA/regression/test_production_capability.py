from pipeline.qualification_evidence import qualification_gaps


def test_current_production_capability_is_distinct_from_future_duties():
    requirement = "You are a strong, hands-on engineer who writes high-quality production Python and delivers at pace."
    operations = "You can set up and work with infrastructure to deploy, monitor and operate services in production."
    cv = "Built Python services for a class project."
    assert qualification_gaps(requirement, cv)[0]
    assert qualification_gaps(operations, cv)[0]
    assert not qualification_gaps("You will deploy, monitor and operate services in production.", cv)[0]
    assert not qualification_gaps(requirement, "Deployed Python APIs in production.")[0]
