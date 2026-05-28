"""A minimal text eval.

    evalith run examples/capitals.py -m mock:echo
    evalith run examples/capitals.py -m anthropic:claude-sonnet-4-20250514
"""

from evalith import Sample, Task
from evalith.validators import exact_match, length_between

QUESTIONS = [
    ("fr", "France", "Paris"),
    ("jp", "Japan", "Tokyo"),
    ("pe", "Peru", "Lima"),
    ("ke", "Kenya", "Nairobi"),
    ("no", "Norway", "Oslo"),
    ("in", "India", "New Delhi"),
]

task = Task(
    name="capitals",
    system="Answer with the city name only. No punctuation, no explanation.",
    prompt="What is the capital of {input}?",
    samples=[
        Sample(id=sid, input=country, target=capital, tags=("geography",))
        for sid, country, capital in QUESTIONS
    ],
    validators=[
        exact_match(strip_punctuation=True),
        # Catches a model that answers correctly but wraps it in a paragraph.
        length_between(1, 30),
    ],
)
