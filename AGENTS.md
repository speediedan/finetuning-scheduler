# AGENTS.md

Guidance for coding agents (Claude Code and others) working in this repository.
`CLAUDE.md` is a one-line redirect to this file, so this is the single canonical copy.

**Only using the library?** This file is for working on the repository. Read
[llms.txt](https://finetuning-scheduler.readthedocs.io/en/latest/llms.txt) (source: `docs/source/llms.txt`) instead.

Fine-Tuning Scheduler (FTS) runs multi-phase training schedules for PyTorch models through two interfaces that share one
scheduling core (`src/finetuning_scheduler/core/`) and one schedule format:

- the Lightning callback, `FinetuningScheduler` (`src/finetuning_scheduler/lightning/`, stable);
- the PyTorch API, `TuningScheduler` (`core/tuning_scheduler.py`, experimental), for a training loop of the user's own.

## Environment

Development uses **traditional venvs built by a repo script**, not `uv venv` or `uv run` directly.
Activate the venv and invoke `python`/`pytest` normally.

```bash
export FTS_VENV_BASE=/mnt/cache/${USER}/.venvs
export FTS_TARGET_VENV=fts_latest
export FTS_REPO_DIR=${HOME}/repos/finetuning-scheduler

./scripts/build_fts_env.sh --repo-home=${PWD} --target-env-name=fts_latest --venv-dir=${FTS_VENV_BASE}
source ${FTS_VENV_BASE}/${FTS_TARGET_VENV}/bin/activate
```

Key `build_fts_env.sh` flags: `--oldest`, `--no-commit-pin`, `--venv-dir`, `--torch-backend`,
`--from-source="lightning:${HOME}/repos/lightning:pytorch"`, `--uv-install-flags`, `--dry-run`.

Venv placement matters: uv hardlinks only work within the same filesystem as the uv cache, hence
`--venv-dir=/mnt/cache/${USER}/.venvs` rather than a home-directory venv.

Manual install into an existing env:

```bash
export UV_OVERRIDE=${PWD}/requirements/ci/overrides.txt
uv pip install -e ".[all]"
```

`requirements/` holds CI and docs pins only — there is no top-level `requirements.txt`.
`requirements/ci/requirements.txt` and `requirements-oldest.txt` are **generated**; regenerate with
`./requirements/utils/lock_ci_requirements.sh`, never hand-edit.

## Testing

```bash
python -m pytest src/finetuning_scheduler tests -v          # src/ IS a test target (--doctest-modules)
python -m pytest tests/test_fsdp.py::test_name -v --capture=no
python -m coverage run --source src/finetuning_scheduler -m pytest src/finetuning_scheduler tests -v
```

`src/finetuning_scheduler` must be passed alongside `tests` — `--doctest-modules` is in `addopts`, so
docstring examples run as tests.

**Plain pytest does not run the standalone or experimental-patch tests.** Those need gpu-epsilon's special-test
runner, which selects on `@RunIf(...)`-generated `skipif` marker kwargs (there are no custom pytest markers despite
`--strict-markers`). Run it from the repository root:

```bash
python -m gpu_epsilon.special_tests --lease                     # defaults to --mark_type=standalone
python -m gpu_epsilon.special_tests --lease --mark_type=standalone --filter_pattern='test_f'
python -m gpu_epsilon.special_tests --lease --mark_type=standalone --collect_dir='src/fts_examples' --filter_pattern='model_parallel_examples'
python -m gpu_epsilon.special_tests --lease --mark_type=exp_patch --filter_pattern='test_f' --experiment_patch_mask="1 0 0 1"
```

Other flags: `--log_file`, `--log-dir`, `--experiments_list`, `--allow-failures`, `--select_file`. The
`--experiment_patch_mask` bit order follows `tests/.experiments`. To run one standalone test directly:
`PL_RUN_STANDALONE_TESTS=1 python -m pytest tests/test_x.py::test_y -v`.

The runner (`gpu_epsilon.special_tests`, pinned in `requirements/ci/gpu-epsilon.txt`) is configured by
`[tool.gpu-epsilon.special-tests]` in `pyproject.toml`; change the mark table or the coverage command there. Each node's
outcome is read from per-rank records, not from the log. Any rank's failure, a non-zero exit, or a session that never
finished fails the node. A run writes a JSON results file beside its session log. `--lease` takes the host's GPU lease
once for the whole run (a no-op unless `GPU_LEASE_CMD` is set, see below); CI runs it without, under the job's own
leases.

`RunIf` conditions live in `tests/helpers/runif.py` (`min_cuda_gpus`, `standalone`, `bf16_cuda`,
`exp_patch`; aliases `alone`, `bf16_alone`). `min_cuda_gpus` and `bf16_cuda` tests run only with
`PL_RUN_CUDA_TESTS=1`, an explicit opt-in so that a plain `pytest` never uses a host's GPUs. The special-test runner,
`gen_fts_coverage.sh` and the Azure job set it, under the GPU lease. Set it yourself only for GPU work you have
leased; a terminal-summary line counts the CUDA tests skipped for want of it.

Distributed cases that need no Lightning run in a persistent worker pool (`tests/helpers/dist_pool.py`, cases in
`tests/dist_cases/`): one process group per test module rather than one process per test. Its tests run in the
ordinary suite (gloo on Linux, NCCL with `PL_RUN_CUDA_TESTS=1`), not through the special-test runner, whose one process
per node id would discard the saving. Under `coverage run`, the pool measures its workers with the same settings and
merges their data into the run's own when it closes, so no `coverage combine` step is needed (under `parallel = true`
it leaves their files beside the run's own, for the `coverage combine` that mode needs anyway).

When torch or Lightning leaks a new env var, add it to the allowlist in the `restore_env_variables`
autouse fixture in `tests/conftest.py` rather than working around the failure.

Full local coverage (~30 min) is orchestrated by `scripts/gen_fts_coverage.sh`; wrap long multi-GPU runs
in `scripts/manage_standalone_processes.sh --use-nohup` (VS Code kills plain nohup jobs). The script builds or activates
the environment, then runs its test phases through gpu-epsilon's phase driver (`python -m gpu_epsilon.phases`), which
reads them from `[tool.gpu-epsilon.phases]` in `pyproject.toml`. The environment half stays shell because it runs before
a usable Python environment exists; the phases moved because inferring each one's outcome in shell was where the bugs
were. `--dry-run` prints the phase plan, a failed phase fails
the run (the report is still written), and the driver's JSON record of the run lands beside the session log.

## Serializing GPU work on a shared host

A multi-GPU host is often shared by more consumers than it looks: several interactive/agent sessions in
this repo, sessions in a sibling project (`interpretune` shares this project's host and self-hosted CI
agent), and the self-hosted Azure Pipelines agent, which can dispatch a GPU job as soon as one is approved.
Two GPU suites at once contend **silently** — OOM, flaky timing, or mutual slowdown rather than an obvious
error — so it is easily misdiagnosed as a real test failure.

`scripts/gpu_lease_wrap.sh` provides an **opt-in** `flock`-based lease. It is a **complete no-op unless
`GPU_LEASE_CMD` points at a lease implementation**, so contributors and hosted CI are unaffected and nothing
here is required to work on this project.

```bash
export GPU_LEASE_CMD=/path/to/gpu_lease.sh                           # opt in for this shell
python -m gpu_epsilon.special_tests --lease --mark_type=standalone   # now serialized
```

The special-test runner (with `--lease`) and `scripts/gen_fts_coverage.sh` self re-exec under the lease, so one
acquisition covers a whole suite. The Azure GPU pipeline participates too, by bind-mounting the lease directory into
the job container (`flock` works on the inode, so container and host processes interlock). It tags its lease
`project=azure-<buildId>` with **no project infix** (`.azure-pipelines/gpu-tests.yml`, the "Acquire host GPU
leases" step), so that is the shape to recognize in `--status` output. `interpretune` builds share this
agent and tag `azure-it-<buildId>`, so the infix is how you tell whose build holds the lease.

Two things worth knowing up front:

- **Waiting is normal, not a failure.** A run may sit at `'gpu' lease is held; waiting...` for as long as
  whatever holds it (a CI job is ~37 min). Let it queue — do not disable the lease or kill the holder.
- **Notebooks and other interactive GPU work are not lease-aware**, by design: a Jupyter kernel lives for
  hours, so holding the lease for its lifetime would starve CI. Check `--status` before starting one, and
  for a long session reserve deliberately with `--hold` / `--release`. The lease warns whoever acquires it
  next that unleased processes are on the GPUs.

**For planning, notebook guidance, and recovery from stuck or stale leases, use the `gpu-lease` skill.**
It also carries the one hard rule: **never force-reset a lease held by a CI job** — cancel the pipeline run
instead.

## Checks required before a change is done

1. `pre-commit run --all-files`
1. `pyright -p pyproject.toml` — the type checker (mypy was removed). Covers `src/finetuning_scheduler` only.
1. A `CHANGELOG.md` entry under the unreleased section for anything non-trivial.
1. `python -m gpu_epsilon.special_tests --lease` for changes touching FSDP, model-parallel, or strategy adapters. A
   pull request that changes how a strategy is driven (how an adapter wraps, shards, checkpoints or reconfigures the
   module, or how the callback drives a distributed strategy) also gets the `full-gpu-suite` label before its GPU gate
   is approved, so the gate runs every standalone test rather than the smoke set (see CI below).
1. `python scripts/verify_version_consistency.py` for any change touching a torch/CUDA/Lightning/Python
   version declaration — those live in six or seven files that must agree (Dockerfiles, both
   `dockers/docker_images_*.sh`, the Azure image tag, the `release-docker.yml` matrix). It exits
   non-zero and flags the outlier with `!`. A `<not found>` probe means a file was restructured and the
   probe needs updating — treat that as a failure, not noise.

CPU coverage reported by `ci_test-full.yml` must be >= existing coverage.

The only ruff pre-commit hook id is `ruff` (with `--fix`) — `pre-commit run ruff-check` and
`pre-commit run ruff-format` do not exist. There is no `ruff format` in the pipeline; formatting comes
from `docformatter`, `pyupgrade`, `blacken-docs`, `mdformat`, and the pre-commit-hooks set.

## Code style

- Line length 120. Docstrings wrap at `--wrap-summaries=115 --wrap-descriptions=120` (docformatter).
- Ruff lint selects `E`, `W`, `F` only; ignores `E731`; `max-complexity = 10`.
- isort is configured (`known-first-party`, `force-sort-within-sections = false`, `order-by-type = false`)
  but ruff's `I` rules are **not** enabled, so it is inert — don't reorder imports to satisfy it.
- Google-style docstrings (Sphinx Napoleon).
- Every source file carries the 11-line Apache-2.0 header. Copy it into new files.
- Builtin generics (3.10+) are the convention, but `from __future__ import annotations` is **not** —
  only one file uses it. Some `typing.Dict` uses are deliberate (runtime `isinstance()` checks).

## Mathematical notation

Write mathematics as LaTeX on every surface a reader sees: `docs/`, this file, docstrings, notebook
markdown cells, and issue and PR bodies. `$\ell$`, `$W_{enc}$`, `$\lVert h \rVert$`, not `l`, `W_enc`,
`||h||`. ASCII transliteration is ambiguous in ways the notation is not, and the ambiguity is silent: a
reader cannot tell a subscript from a variable name, or an index from a norm, and nothing flags it.

**Load the `cross-platform-latex` skill before writing or editing any of it.** Its rules are not
stylistic. Each resolves a specific disagreement between GitHub's renderer and a Sphinx + MyST docs
build, and the failure mode is the dangerous one: a formula that is correct in one place and quietly
wrong in the other, rather than one that visibly fails. The four that catch people most often:

- **`\lt` and `\gt`, never bare `<` and `>`.** GitHub encodes a raw `<` inside math twice, so the math
  engine receives the literal string `&lt;` rather than the operator. MyST passes it through untouched,
  so the docs build looks right while the README does not.
- **No backslash before ASCII punctuation** (`\,` `\;` `\%` `\&`). GitHub reads these as CommonMark
  escapes and drops the backslash, which does not merely lose a space: it changes the formula.
  `\bar J_\ell\, h` arrives as `\bar J_\ell, h` and renders a stray comma, and `\%` becomes a bare `%`
  that starts a LaTeX comment and swallows the rest of the line.
- **`$$` on its own lines, and exactly two backslashes for a line break.** Four is the most common
  advice on the subject, and it is a real fix for a parser that cannot render math at all; once the
  target is configured, four is wrong everywhere.
- **Do not press an opening `$` against a word character.** `layer-$\ell$` renders as plain text on
  GitHub and as math in the docs build. A *trailing* hyphen is fine, which is what makes this easy to
  miss: `$\gamma$-marked` works and `permuted-$\gamma$` does not.

This repo's docs are configured for it: `dollarmath` is enabled, with `myst_dmath_allow_space` and
`myst_dmath_allow_digits` off so a spaced prose pair like `$HOME and $PATH` is not read as an equation.
That reduces the blast radius rather than closing it, and the distinction matters when you are writing:
an *adjacent* pair such as `$TMPDIR/$SLURM_JOB_ID` still matches, so on a line carrying shell variables
put every `$` inside a code span. Wrapping only some is worse than wrapping none, because the prose `$`
then opens a span that closes inside the backticks.

Do not take that from this paragraph. The skill ships an audit, and both it and the content check are
cheap:

```bash
python .claude/skills/cross-platform-latex/scripts/check_math.py --config-audit .
python .claude/skills/cross-platform-latex/scripts/check_math.py <files you touched>
```

The skill is vendored from a shared master and is not editable here; corrections go upstream.

## Architecture gotchas

**The core never imports Lightning.** `import finetuning_scheduler` and everything under `core/` must work without it: the
Lightning names in the package's `__init__.py` load on first access, and the `core-no-lightning` CI job runs the core
with only the base dependencies installed.

**Dual Lightning package support.** The default build targets the unified `lightning` package
(`lightning.pytorch`); `PACKAGE_NAME=pytorch` targets standalone `pytorch_lightning`. `setup.py` rewrites
import statements in `src/`, `tests/`, and `requirements/` **in place** via `use_standalone_pl()` /
`use_unified_pl()` in `src/finetuning_scheduler/dynamic_versioning/utils.py`. The `toggle-lightning-mode`
console script exposes this post-install. `EXCLUDE_FILES_FROM_CONVERSION` guards self-modification.

**Dependencies are dynamic.** `pyproject.toml` does not declare them; `setup.py` reads
`BASE_DEPENDENCIES` from `dynamic_versioning/utils.py`. `[tool.fts.min-versions]` in `pyproject.toml` is
explicitly **informational only** — changing it changes nothing at install time.

**Lightning is pinned to a git commit** for dev/CI in `requirements/ci/overrides.txt`, applied via
`UV_OVERRIDE`. `USE_CI_COMMIT_PIN=1` enables it in CI; `--no-commit-pin` disables it locally. This pin
must be **unset** for release builds or the git URL leaks into `Requires-Dist` and PyPI rejects the upload.

**PyTorch prerelease channel is data, not a flag.** `requirements/ci/torch-pre.txt` is three lines:
version, CUDA target, then `test` or `nightly`. All commented out means stable. Both the CI action and the
build scripts parse it; there is no `--torch_dev_ver` or `--torch_test_channel` flag.

**Versioning policy** (`docs/source/versioning.rst`): since 2.9 FTS aligns to **PyTorch** minor versions
(not Lightning), supporting the latest 4. The compatibility table must be updated each release.

Adding a new YAML config directory under `fts_examples` requires extending `package-data` in
`pyproject.toml` by hand.

## Docs

```bash
cd docs && make clean
make html --debug SPHINXOPTS="-W --keep-going"
make linkcheck SPHINXOPTS="-W --keep-going"
grep -i "error\|broken" build/linkcheck/output.txt || echo "No errors found in linkcheck"
```

`-W` means warnings are errors, both locally and on Read the Docs (`fail_on_warning: true`). Any new
cross-reference target needs an explicit label (`.. _label_name:`). `docs/source/api`,
`docs/source/generated`, and `docs/source/*/generated` are generated and gitignored.

The docs use stock pydata-sphinx-theme, pinned in `requirements/docs.txt`, with FTS overrides in
`docs/source/_static/main.css` and one template, `docs/source/_templates/sidebar-nav-full.html` (the whole captioned
toctree in the sidebar, since every page is a child of `index`). The theme drops any toctree entry whose link contains
`#`, so a toctree entry cannot point at an anchor.

### The usage guide for agents

`docs/source/llms.txt` tells an agent how to use the library. It leads with interpretability research and experiments as
stages, the main use, and keeps accumulating phases and the Lightning callback as the supported secondary one. The rules a
schedule must follow and an index of the pages come after. It is written by hand and published by `docs/source/_ext/llms_txt.py`, which points its `{docs}` links at
the version being built and fails the build on a link to a page or anchor that does not exist. Read the Docs serves it at each
version's root, and at the site's root from the default version. **Update it with any change to the schedule format, to
either interface's basic usage, or to the docs' page layout**, and run its code after editing it.

### Tutorial notebooks

Edit the authoring copies in `src/fts_examples/notebooks/dev/`. The `nbpress-publish` pre-commit hook copies them to
`src/fts_examples/notebooks/publish/` (outputs stripped, Colab badge and install cell added); `nbpress-strip` keeps both
lanes free of outputs. The docs render the executed copies in `docs/notebook_artifacts/`, which are produced offline and
committed, never by the docs build:

```bash
uv pip install "$(grep -E '^nbpress @ git\+' requirements/docs.txt)" papermill   # once per environment
nbpress-render --list
nbpress-render --notebook fts_superglue --timeout 7200   # GPU work: run under the lease
nbpress-render --check-stale                              # exit 3 when an artifact drifted
```

Rendering needs `papermill`, `ipykernel` and the `examples` extra. Each notebook has a cell tagged `parameters`; the
tests in `src/fts_examples/test_examples.py` run it shortened through those parameters.

The tunable-view examples and notebooks look venngram's maps up in its seed registry pinned to a revision
(`fts_examples.tunable_views.SEED_REGISTRY`), so a rendered artifact cannot be moved by a later registry generation;
moving that pin means re-rendering both tunable-view artifacts. Their tests use a local registry instead of the Hub
(`tests/helpers/venngram_registry.py`).

The publisher, the renderer and the output stripper are [nbpress](https://github.com/speediedan/nbpress), shared with
interpretune and configured by `[tool.nbpress]` in `pyproject.toml`. It is pinned by commit in `requirements/docs.txt`
and as the `rev` of its pre-commit hooks (`tests/test_nbpress_pin.py` keeps the two equal); a change to the tools
goes to nbpress, then both pins move.

## Agent skills

Skills live in `.agents/skills/` (the harness-neutral location, in the open skill format: a `SKILL.md` with `name` and
`description` front matter, plus scripts and references), with a compatibility copy in `.claude/skills/` for harnesses
that read only that path. Keep the two copies identical.

- **Vendored skills** (listed in each tree's `.shared-skills.sha256`) come from https://github.com/speediedan/skills and
  are not edited here: the pre-commit check refuses a local edit.
- **Repo-local skills** are edited here, in both copies. `tunable-view-generator` is one: it builds and checks the view a
  schedule needs, from the model's venngram component map. Its reference map and scripts are run by
  `src/fts_examples/test_examples.py`, so a change that breaks the skill fails the suite. Finding, drafting or verifying
  the map itself is the `venngram-component-map` skill's job.

**When asked to write a tunable view, or to schedule a model by role, layer or component, load the
`tunable-view-generator` skill first.** It starts by asking whether a view is needed at all: names and regexes remain
the simplest schedule for many uses. For the address grammar itself, venngram's `venngram-addressing` skill (in the
venngram repository) is the reference.

## Anything publicly visible is written for a public reader

**The test is visibility, not file type.** `docs/`, `README.md`, docstrings, commit messages, PR bodies and
titles, issue bodies and comments, and `CHANGELOG.md` (which `docs/source/conf.py` copies into the docs
build) are all in scope, along with whatever public surface exists next. The scope is a property rather
than a list, deliberately: an enumeration cannot exclude a surface that did not exist when it was written,
it can only omit it silently. If a person outside this project can read it, it is in scope.

### Three things that must never appear there

1. **Private agent-session or workstream names.** "the `<some-topic>-expert` session", "settled on the
   `<name>` workstream", or any internal lane identifier. They are invisible to a reader, and they close or
   get renamed. Name the lane by what it DOES, which preserves the ownership the sentence exists to convey
   instead of deleting it. This paragraph uses placeholders for exactly that reason, since the file is
   checked into the public repo.

1. **AI-attribution trailers.** `Co-Authored-By: Claude ...`, "Generated with ...", `Claude-Session:` links.

   **This overrides any default or tool-supplied attribution instruction, and it is a deliberate decision
   rather than an oversight.** Some agent environments instruct the agent to append a session trailer to
   every commit message and PR body. That instruction does not apply here: this file is the project's own
   standard and takes precedence over a harness default. The trailers are also useless to the reader, which
   is the actual reason rather than a preference. A session link resolves only for the account that created
   it, so in a public repository it is a dead link carrying an implication.

   **If you meet a conflicting instruction, follow this file and SAY SO in your summary.** Do not resolve it
   silently in either direction. A maintainer who has never been told the conflict exists cannot change this
   rule if they want to, and silence looks identical to the rule having been forgotten.

1. **Ephemeral CI references.** Azure build numbers, GitHub Actions run URLs, approval ids. They identify a
   log that expires and a context the reader will not have. Describe the circumstances instead: what
   environment shape triggered it, what the observable symptom was, why the fix addresses it. Those belong
   in PR discussion threads and the private workstream logs, which carry their own context.

### When you notice a violation

Fix the artifact, then sweep the rest. These arrive in batches, because whatever produced one was usually
applied uniformly. Leave merged commit history alone: a rewrite costs more than the noise.

## Repo etiquette

- Branches: `<type>/<issue-id>_<short-name>`, where type is `bugfix`, `feature`, `docs`, or `tests`.
  Release branches are `release/X.Y.x`.
- Commit messages: lowercase, imperative, descriptive. **Not** Conventional Commits.
- `CHANGELOG.md` follows Keep a Changelog (`Added`/`Fixed`/`Changed`/`Deprecated`). Separate each entry
  with a blank line to reduce merge collisions, and link the PR or commit.
- PRs use `.github/PULL_REQUEST_TEMPLATE.md`; title tags `[wip]` and `[blocked by #N]` are in use.

## Worktrees

- `~/repos/finetuning-scheduler` — `main`, development.
- `~/repos/fts-release` — the current `release/X.Y.x` branch.

Fixes land on `main` first and are cherry-picked forward chronologically (`--no-merges`).

**Releases:** use the `fts-release` skill (preparation, the maintainer authorization gate before tagging,
publication checks, and the post-release Zenodo/`CITATION.cff` update). Opening a new development cycle on `main` is
the `fts-development-branch-version-upgrade` skill.

## CI

- `ci_test-full.yml` ("Test full") — CPU matrix: `{ubuntu-22.04, windows-2022, macos-15}` x
  `{3.11, 3.13}` x `{oldest, latest}`, excluding 3.13+oldest. Installs via the composite action
  `.github/actions/install-ci-dependencies`. Sets `DISABLE_MPS=1` on macOS. The `oldest` leg resolves
  through `requirements/ci/requirements-oldest.txt`.
- `code-checks.yml` ("Type Checks") — `pyright -p pyproject.toml`.
- `.azure-pipelines/gpu-tests.yml`: self-hosted, on either GPU agent (NVIDIA or AMD), through the any-vendor job
  template below; a manual run can pin one with the `vendor` parameter. A release's per-vendor legs are not part of
  it: they are queued deliberately, after the AMD agent is switched to release mode. It runs the non-standalone CUDA tests only (`FTS_CUDA_TESTS_ONLY=1`; the
  hosted matrix runs every other test in that collection, on CPU), then the standalone tests under `tests/`,
  examples, and multi-GPU examples as separate steps, asserting `>= 2` devices of the agent's vendor first. It takes
  the host's `gpu` and `cpu-heavy` leases after installing, through `ci_host_lease_hold` in
  `scripts/gpu_lease_wrap.sh`: by the host's lease tool when an operator has installed it at the mounted path, else by
  the plain locks (the `gpu-lease` skill's "CI jobs in a container" section). Its phase reports gate the build.
  - **Standalone scope** (`.azure-pipelines/scripts/standalone_scope.sh`): a pull request into `main` runs the smoke
    set in `tests/.standalone_smoke`, one test per strategy family. Every other build runs every standalone test:
    release branches and tags, builds of `main`, manual runs (one queued on a pull request's merge ref included), and a
    pull request labeled `full-gpu-suite` (read when the build runs, so a label added before the gate is approved
    counts).
  - **The trade:** a regression in one FSDP or model-parallel case that the smoke set does not cover surfaces at the
    next full run rather than on the pull request that caused it, which is why strategy-driving changes take the
    label (see "Checks required before a change is done").
  - **Release validation** (`.azure-pipelines/gpu-release.yml`, queued by hand, never triggered): one full leg per
    vendor under the `ci-release` class, then a CPU job checks both legs' phase evidence
    (gpu-epsilon's shared checker at the commit `requirements/ci/gpu-epsilon.txt` pins, configured by
    `tests/gpu_ci/release.json`) and publishes `fts-release-eligibility`. The AMD agent takes release work
    only in its release mode, and a vendor-demanded job queued while no agent matches fails at once, so the agent is
    switched to release mode BEFORE the run is queued.
  - **Nightly** (`schedules:`, 06:00 UTC, only when `main` changed since the last scheduled run): the full standalone
    suite and examples, plus the persistent distributed pool's modules in reverse order (`FTS_REVERSE_ORDER=1`,
    `tests/conftest.py`), which catches a pool case that leaves state for the next. Merge builds of `main` run that
    reverse-order pass too, so a green merge build covers what a nightly of the same tree would run. Path filters do not
    apply to a schedule, so any change to `main` counts. Like every build on the shared agent it waits for its gate to
    be approved, and only a successful scheduled run resets "changed": a nightly left unapproved is followed by another
    the next night, so reject the stale one. Once approved, its "Scheduled-run coverage" step cancels it when a green
    full run (one whose standalone phase ran every standalone test) already ran its exact tree, and runs it otherwise
    (gpu-epsilon's `gpu_epsilon.scheduled_runs --in-job`, configured by `[tool.gpu-epsilon.scheduled-runs]`). For the
    gate itself, `python -m gpu_epsilon.scheduled_runs --build <id>` prints a verdict (release when uncovered and the
    pool is quiet, reject when covered or stale, hold otherwise); `--help` names its Azure, pool and lease options.
- `.azure-pipelines/templates/fts-gpu-job.yml`: the any-vendor GPU job, gpu-epsilon's `templates/gpu-job.yml` (shared
  with interpretune, pinned to a tag in each GPU pipeline's `resources`) with this repository's settings and steps: a
  host job that reads the agent's `GPU_VENDOR` and starts its own container from a digest-pinned image (CUDA or
  `dockers/base-rocm`), running the same phases through `.azure-pipelines/scripts/gpu_job_container.sh`. Its phase
  reports gate the job: a skip or xfail is clean only when `tests/gpu_ci/reviewed_exclusions.json` gives its reason, so
  **a new skip on the GPU phases needs an entry there** or every GPU build goes red. Agents are admitted to it by `ci-*`
  user capabilities; `.azure-pipelines/gpu-proof.yml` (manual, `ci-proof`) is the run that admits an agent before its
  `ci` mode is used.

## Known stale references

`.actions/` no longer exists, but dead references remain in `pyproject.toml` addopts
(`--ignore='.actions/assistant.py'`) and in workflow path filters. `.github/copilot-instructions.md` is
superseded by this file and contains numerous stale paths and commands; prefer this file.
