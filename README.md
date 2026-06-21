# evalith

A lightweight harness for programmatic LLM evals, with sandboxed code
execution, schema validators and contamination checks.

Most eval frameworks want you to adopt a config language, a plugin registry
and a results database. evalith is a library. You write Python, you get a
result object back, and you do what you like with it.

```python
from evalith import Sample, Task, run
from evalith.validators import exact_match

task = Task(
    name="capitals",
    system="Answer with the city name only.",
    prompt="What is the capital of {input}?",
    samples=[
        Sample(id="fr", input="France", target="Paris"),
        Sample(id="jp", input="Japan", target="Tokyo"),
    ],
    validators=[exact_match(strip_punctuation=True)],
)

result = run(task, "anthropic:claude-sonnet-4-20250514", concurrency=8)
print(result.accuracy)          # 1.0
print(result.by_validator())    # {'exact_match': 1.0}
```

## Install

```sh
uv add evalith
```

The core has no dependencies. Provider SDKs and schema validation are extras:

```sh
uv add "evalith[anthropic,openai,schema]"
```

## Why another one

Three things this does that we kept hand-rolling:

- **Sandboxed execution that is actually bounded.** Model-written code runs
  in a child process with a stripped environment, a scratch directory, and
  wall-clock, memory, output and process limits. A `while True: print(1)`
  costs you CPU for a second, not your RAM.
- **Validators that distinguish *malformed* from *wrong*.** A model that
  emits prose instead of JSON failed differently from one that emitted JSON
  with the wrong field, and the report says which.
- **Contamination checks in the same place as the eval.** A 94% score means
  nothing if the benchmark is in the training set.

## Running

```python
result = run(task, "anthropic:claude-sonnet-4-20250514")
await arun(task, model)                       # from async code
await compare(task, ["model-a", "model-b"])   # same task, several models
```

Models are `"provider:model-id"`, or a bare id when the prefix is
unambiguous (`claude-*`, `gpt-*`). Pass your own object instead if it has an
async `generate(messages)`.

Runner knobs, all optional:

```python
run(
    task, model,
    concurrency=8,          # in-flight samples
    max_retries=3,          # retries, with jittered backoff
    sample_timeout_s=300,
    fail_fast=False,        # default: one bad sample never kills the run
    progress=lambda p: print(p.done, p.total),
    temperature=0.0,        # unrecognised kwargs go to the model
)
```

One sample never takes another down. Model errors, timeouts and exceptions
from your own validators all land in `SampleResult.error`, and the run keeps
going.

`result.accuracy` is the fraction of samples where **every** validator
passed. `result.mean_score` averages the raw scores, so partial credit shows
up there.

## Validators

A validator is any callable `(sample, completion) -> Score`. It may be
`async`. Everything below is a factory returning one.

**Text** — `exact_match`, `contains`, `not_contains`, `regex_match`,
`numeric_close`, `one_of`, `length_between`.

```python
from evalith.validators import numeric_close, one_of, not_contains

validators = [
    numeric_close(rel_tol=0.01),          # pulls the last number out of the reply
    one_of(["A", "B", "C", "D"]),         # multiple choice, whole-word matching
    not_contains(["As an AI language model"]),
]
```

**Schema** — `is_json`, `json_schema`, `matches_model` (pydantic),
`json_subset`, `has_keys`. JSON is extracted from prose and fenced blocks,
so `Sure! {"a": 1} Hope that helps` parses.

```python
from evalith.validators import json_schema, matches_model

json_schema({"type": "object", "required": ["name", "age"]})
matches_model(Person)   # a pydantic BaseModel
```

**Code** — `code_runs`, `code_passes_tests`, `produces_output`. These execute
in the sandbox; nothing runs in the harness process.

```python
from evalith.validators import code_passes_tests

Sample(
    id="fizzbuzz",
    input="Write fizzbuzz(n).",
    metadata={"cases": [
        "assert fizzbuzz(3) == 'Fizz'",
        "assert fizzbuzz(15) == 'FizzBuzz'",
    ]},
)
# validators=[code_passes_tests()]
```

Each case runs independently, so two of three passing scores 0.67 rather
than zero. A syntax error, an import that doesn't exist and an infinite loop
each score zero with a reason that says which.

**Model-graded** — `llm_judge`, for what a regex can't check.

```python
from evalith.validators import llm_judge

llm_judge(
    "anthropic:claude-sonnet-4-20250514",
    "The summary must be faithful to the source and under 100 words.",
    scale=(1, 5),   # omit for a PASS/FAIL verdict
)
```

Reach for this last. It costs a call per sample, it's the least
reproducible part of an eval, judging a model with itself inflates scores,
and judges reward length and confidence more than they should. A judge that
returns something unparseable scores zero and says so rather than taking
down the run.

Writing your own:

```python
from evalith import Score, validator

@validator("cites_a_source")
def cites_a_source(sample, completion):
    return Score.boolean("cites_a_source", "http" in completion.text)
```

## Sandbox

```python
from evalith.sandbox import SubprocessSandbox, SandboxPolicy

box = SubprocessSandbox()
result = await box.run(
    "print(sum(range(10)))",
    policy=SandboxPolicy(timeout_s=5, memory_mb=256, network=False),
)
result.ok, result.stdout, result.timed_out
```

What you get: a fresh scratch directory deleted afterwards, an environment
stripped to a handful of safe variables (your `ANTHROPIC_API_KEY` does not
reach model-written code), `-I` isolated mode, output caps, and on timeout a
kill of the whole process group. On Linux and macOS, real rlimits on memory,
CPU and process count.

**What you don't get:** a security boundary against code that is actively
trying to escape. The network block is a monkeypatch and the filesystem is
not jailed.

For that, use `DockerSandbox`: no network, read-only root filesystem,
all capabilities dropped, `no-new-privileges`, a non-root user, and memory,
CPU and pid limits as container flags. On timeout it `docker kill`s the
container rather than the client, so a hung eval doesn't leave orphans.

```python
from evalith.sandbox import DockerSandbox

box = DockerSandbox(image="python:3.12-slim")   # bring your own deps in the image
code_passes_tests(sandbox=box)
```

Container start-up costs tens to hundreds of milliseconds per sample, so
raise `concurrency` rather than cutting timeouts. `DockerSandbox.is_available()`
lets you choose a backend at startup.

## Contamination

Two independent methods, because they fail in different ways.

**Corpus overlap** — hash 13-grams of a corpus you hold, then ask how much
of each eval sample already appears in it.

```python
from evalith.contamination import NgramIndex, scan_task

index = NgramIndex(n=13)
index.add_file("dumps/train.jsonl", key="text")

report = scan_task(task, index, threshold=0.5)
print(report.summary())
print([f.sample_id for f in report.flagged])
```

Samples shorter than `n` tokens are reported as *unscoreable*, not clean —
the distinction matters when you are deciding whether to trust a result.

**Memorization probe** — no corpus needed. Feed the model the first half of
a sample and see whether it reproduces the rest verbatim.

```python
from evalith.contamination import probe_memorization

report = await probe_memorization(task, model, min_run=30)
```

**Canaries** — if a model emits a benchmark's canary GUID, it saw the
benchmark. `canary_guard()` is a validator you can bolt onto a task you
already run; it costs nothing and a single hit is worth more than any
similarity score.

Neither overlap method is proof. A high overlap on "what is the boiling
point of water" means the question is unremarkable. Read the flagged samples
before you throw a dataset away.

## Caching

Tweaking a validator shouldn't mean paying for 500 completions again — and
with a non-deterministic model, re-sampling means your before/after numbers
differ for reasons unrelated to the change you made.

```python
from evalith import DiskCache

run(task, model, cache=DiskCache(".evalith-cache"))
```

Entries are keyed by model, the exact messages, and the sampling params;
change any of those and you get a fresh call. Failed samples are never
cached. From the CLI, `--cache`.

## Reports

```python
from evalith.report import to_console, to_markdown, write_json, write_jsonl

print(to_console(result))
print(to_markdown(result))        # for a PR comment
write_json(result, "runs/latest.json")
write_jsonl(result, "runs/latest.jsonl")   # one line per sample, easy to diff
```

## CLI

A task file defines a module-level `task` (see `examples/`).

```sh
evalith run examples/capitals.py -m anthropic:claude-sonnet-4-20250514
evalith run examples/coding.py -m mock:echo --limit 20 --json out.json
evalith run examples/capitals.py -m gpt-4o-mini --min-accuracy 0.8   # exit 1 below
evalith index dumps/train.jsonl -o train.idx --key text
evalith scan examples/capitals.py --index train.idx --fail-on-flag
```

`--min-accuracy` and `--fail-on-flag` exit non-zero, which is all you need
to put either one in CI.

## Testing your eval

`evalith.models.mock` has models that make no network calls: `EchoModel`,
`ScriptedModel` (canned replies, by order or by prompt), `FunctionModel`
(wrap any callable) and `FlakyModel` (fails a fraction of calls, for
exercising retries). Point a task at one to check your validators before
spending money.

```python
from evalith.models.mock import ScriptedModel

run(task, ScriptedModel(["Paris", "Kyoto"]))
```

## Status

Used in anger, but early. The API still moves; pin a version.

## License

MIT
