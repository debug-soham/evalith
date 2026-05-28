"""A coding eval: the model writes a function, the sandbox grades it.

    evalith run examples/coding.py -m anthropic:claude-sonnet-4-20250514

Each sample carries its own test cases in metadata. They run inside the
sandbox, one at a time, so a solution that gets two of three cases right
scores 0.67 instead of a flat zero.
"""

from evalith import Sample, Task
from evalith.sandbox import SandboxPolicy
from evalith.validators import code_passes_tests

PROBLEMS = [
    (
        "fizzbuzz",
        "Write a function fizzbuzz(n) returning the FizzBuzz string for n: "
        "'Fizz' if divisible by 3, 'Buzz' if by 5, 'FizzBuzz' if both, "
        "otherwise str(n).",
        [
            "assert fizzbuzz(3) == 'Fizz'",
            "assert fizzbuzz(5) == 'Buzz'",
            "assert fizzbuzz(15) == 'FizzBuzz'",
            "assert fizzbuzz(7) == '7'",
        ],
    ),
    (
        "rle",
        "Write a function encode(s) that run-length encodes a string: "
        "'aaabb' -> 'a3b2'. Single characters keep their count, so 'ab' -> 'a1b1'.",
        [
            "assert encode('aaabb') == 'a3b2'",
            "assert encode('ab') == 'a1b1'",
            "assert encode('') == ''",
            "assert encode('zzzzzzzzzzzz') == 'z12'",
        ],
    ),
    (
        "balanced",
        "Write a function balanced(s) returning True if the brackets in s "
        "are balanced and correctly nested. Consider (), [] and {}.",
        [
            "assert balanced('([]{})')",
            "assert not balanced('([)]')",
            "assert balanced('')",
            "assert not balanced('(')",
        ],
    ),
]

task = Task(
    name="coding",
    system=(
        "You are given a programming problem. Reply with a single Python code "
        "block containing the function and nothing else."
    ),
    samples=[
        Sample(id=pid, input=prompt, metadata={"cases": cases})
        for pid, prompt, cases in PROBLEMS
    ],
    validators=[
        code_passes_tests(
            # Solutions here are small; anything slower than this is a bug
            # in the solution, not a slow machine.
            policy=SandboxPolicy(timeout_s=5.0, memory_mb=256),
        )
    ],
)
