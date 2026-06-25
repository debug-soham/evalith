# Changelog

## 0.1.0 - 2026-06-25

First version we're comfortable pinning.

### Running
- `run` / `arun` / `compare` with bounded concurrency, jittered retries and
  per-sample timeouts. One failing sample never takes down a run.
- Anthropic and OpenAI adapters (the latter works with any compatible
  endpoint via `base_url`); offline mock models for testing evals.
- Completion cache (`DiskCache`, `MemoryCache`) keyed on model, messages and
  sampling params. Failed samples are never cached.

### Validators
- Text: `exact_match`, `contains`, `not_contains`, `regex_match`,
  `numeric_close`, `one_of`, `length_between`.
- Schema: `is_json`, `json_schema`, `matches_model`, `json_subset`,
  `has_keys`, with JSON extraction from prose and fenced blocks.
- Code: `code_runs`, `code_passes_tests` (per-case partial credit),
  `produces_output`.
- Model-graded: `llm_judge`, binary or on a scale.

### Sandbox
- `SubprocessSandbox`: stripped environment, scratch dir, `-I` isolation,
  output caps, process-group kill on timeout, rlimits on POSIX.
- `DockerSandbox`: no network, read-only rootfs, dropped capabilities,
  non-root user, resource limits as container flags.

### Contamination
- `NgramIndex` over hashed n-grams, with save/load.
- `scan_task` (corpus overlap, scans the rendered prompt by default),
  `probe_memorization` (no corpus needed), canary detection and
  `canary_guard`.

### CLI
- `evalith run`, `evalith scan`, `evalith index`. `--min-accuracy` and
  `--fail-on-flag` exit non-zero for CI.
