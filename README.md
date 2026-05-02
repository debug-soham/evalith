# evalith

A lightweight harness for programmatic LLM evals.

Most eval frameworks want you to adopt a config language, a plugin system and a
results database. evalith is a library. You write Python, you get a result
object back, you do what you want with it.

```python
from evalith import Task, Sample, run
from evalith.validators import exact_match

task = Task(
    name="capitals",
    samples=[
        Sample(input="What is the capital of France?", target="Paris"),
        Sample(input="What is the capital of Japan?", target="Tokyo"),
    ],
    validators=[exact_match()],
)

result = run(task, model="claude-sonnet-4-20250514")
print(result.accuracy)
```

## Status

Early. The API will move around. Pin a commit if you depend on it.

## Install

```sh
uv add evalith
```

Provider SDKs and schema validation are optional extras:

```sh
uv add "evalith[anthropic,schema]"
```

## License

MIT
