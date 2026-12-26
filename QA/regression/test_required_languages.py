from pipeline.qualification_evidence import qualification_gaps


def test_conjunctive_language_list_distinguishes_c_and_cpp():
    line = "Strong fundamentals in C, C++ and Python"
    body = "What we are looking for in you\n" + line
    assert qualification_gaps(body, "Built services using C, Python")[1]
    assert qualification_gaps(body, "Built services using C++, Python")[1]
    assert not qualification_gaps(body, "Built services using C, C++, Python")[1]
    assert not qualification_gaps(body.replace("and", "or"), "Built services using Python")[1]
    assert not qualification_gaps("Additional skills that you might also bring\n" + line, "Built services using Python")[1]
