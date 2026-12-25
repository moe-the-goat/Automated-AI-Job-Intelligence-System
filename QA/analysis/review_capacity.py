"""Cost and throughput envelopes for Job Alerts. Offline, never a runtime limiter."""
import math
from QA.analysis.efficiency import RATES


def capacity(prompt, completion, model, *, other_neurons=0, other_requests=0,
             other_tokens=0, retry_percent=10):
    """One quota scope, per provider day."""
    if min(prompt, completion) <= 0 or min(other_neurons, other_requests, other_tokens, retry_percent) < 0:
        raise ValueError("Invalid usage assumptions")
    if model == "groq":
        unit = prompt + completion
        calls = min(80 - other_requests, (160000 - other_tokens) // unit, 80)
        if prompt + 2000 > 8000:
            calls = 0
    else:
        a, b = RATES[model]
        unit = (a * prompt + b * completion) / 1_000_000
        calls = math.floor(max(0, 8000 - other_neurons) / unit)
    # Round per workload. Do not borrow another workload's unused remainder.
    return max(0, calls) * 100 // (100 + retry_percent)


def projection(users, searches, *, prompt, outputs, other_neurons=0, retry_percent=10):
    if users <= 0 or searches <= 0:
        raise ValueError("Expected positive demand")
    reviews = users * searches * 60
    available = {m: capacity(prompt, tokens, m, other_neurons=other_neurons,
                             retry_percent=retry_percent) for m, tokens in outputs.items()}
    # CF alternatives share one allowance. Never add their separate maxima together.
    return {model: (reviews, maximum, max(0, reviews-maximum)) for model, maximum in available.items()}


if __name__ == "__main__":
    # Observed output means, rounded up. Granite uses all 300 solo probes.
    outputs = dict(groq=250, large=617, small=612, granite=131)
    for length in (3029, 4283, 4680, 4880):
        print(length, projection(9, 1, prompt=length, outputs=outputs))
