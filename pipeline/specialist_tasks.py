"""Screen domain-specific AI authoring work before retrieval or scoring."""
import re


_TASK = re.compile(
    r"^software engineer\s*[,–—:-]\s*(?P<field>[^()]{3,90}?)\s*"
    r"\(ai task creation\)(?:\s*[-–—,|].*)?$", re.I)
_FIELDS = {
    "aerospace": r"aerospace|aeronautic\w*|avionics",
    "physics": r"physics|physical simulation",
    "medical devices": r"medical devices?|biomedical engineering",
    "navigation and positioning": r"navigation|positioning|gnss|gps",
    "quantum computing": r"quantum|qiskit",
    "bioinformatics": r"bioinformatics|computational biology|genomics",
    "electronic design automation": r"electronic design automation|verilog|vhdl|fpga",
    "robotics and manufacturing": r"robotics|manufacturing|ros2?",
    "weather and climate": r"meteorology|weather|climate",
    "chemistry and materials science": r"chemistry|materials science",
    "embedded systems": r"embedded|firmware|rtos|microcontrollers?",
}


def unrelated_task(title, cv, paths):
    match = _TASK.fullmatch(" ".join(title.split()))
    if not match or not cv.strip():
        return False
    field = match["field"].casefold().replace(" & ", " and ")
    if field not in _FIELDS or (field == "embedded systems" and "embedded" in paths):
        return False
    return not re.search(r"\b(?:" + _FIELDS[field] + r")\b", cv, re.I)
