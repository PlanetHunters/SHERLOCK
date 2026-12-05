# Testing SHERLOCK

How the tests are organised, when each kind runs in the life of a change and of a release, and what a new test has to
declare. The commands are in the "Testing" section of `AGENTS.md`; this page is the reasoning.

## The two axes

Every test has a **type**, which says what it checks and decides *when* it runs, and it may have **conditions**, which say
what it needs and decide *where* it can run. They are independent: an E2E test can be offline, a unit test never is slow.

| Type (marker) | What it checks | Offline | Budget per test | Example |
|---|---|---|---|---|
| `unit` (the default) | One function or class with its inputs made by the test. | yes | < 1 s | a scoring formula, a column of `candidates.csv`, a report page. |
| `integration` | Several modules together on small synthetic or stored data, through their Python interfaces. | yes | < 60 s | EMLS on a synthetic planet, the fit report from stored posteriors, the planner on a stored candidate. |
| `e2e` | A command launched from its entrypoint (`python -m sherlockpipe...`, `run_search`, `run_vet`) and run to the end, checking that the results are consistent. | when the data is stored | minutes | search, fit, vet, plan, stability and EMLS on one reference target. |
| `smoke` | That what the documents promise exists: every documented command answers `--help` with the documented options, the package imports, the installed package carries its data. | yes | seconds | `test_docs_commands.py`. |
| `regression` | A result that was validated once and must not change without a decision (golden numbers, with the tolerance that the method has). | yes | minutes | the injected moon is the selected period or an alias as likely. |
| `perf` | Time and scaling of what dominates a run. | yes | minutes | the TLS search with 1 and 4 processes: the 4 must be clearly faster. |

| Condition (marker) | Meaning |
|---|---|
| `network` | Needs MAST, ExoFOP, Vizier... **Skipped, not failed, when the service cannot be reached**, with the reason in the report. |
| `slow` | More than about a minute. Keeps a test out of the fast gates, never out of the release. |

Scientific validation (injection and recovery campaigns, false-alarm rates over many targets) is not a test: it takes hours or
days, its answer is a number to read and not a pass or a fail, and it is run on demand with its results kept. It lives outside
the suite.

A test with no type marker is a `unit` (`conftest.py` adds it). A test that takes longer than a unit, or builds a pipeline,
has to say `integration` (or `e2e`), so that the cost of each stage can be read from the markers.

## The life of a change

| Stage | Runs | Where | Budget | Blocks |
|---|---|---|---|---|
| **While developing** | the tests of what you touch, `pytest path -x -n 4` | your machine | seconds | nothing |
| **Pull request** | `py311-gha`: everything offline and not slow (unit, integration, smoke, and the offline E2E that are quick), plus the build and clean installation of the package | GitHub Actions | 10-15 min | the merge |
| **Merge to master** | the same, on the merge result | GitHub Actions | 10-15 min | the status of master |
| **Every night** | `py311-nightly`: the `network` tests and the E2E on real targets, and the timings (`perf`) | GitHub Actions, scheduled | 60 min | nothing, it reports |
| **Release** (`release.sh --tests`) | everything: `py311-gha`, `py311-local` (network, slow, E2E, regression, perf), and `tools/verify_package.sh` on the built package | the machine of the release | 1-2 h | the release |
| **After the release** | `tools/verify_release.sh VERSION`: the published version installed from PyPI in a clean container, its commands and a real `--explore` | any machine with Docker | 10 min | the announcement |

Two rules make the stages worth something:

1. **The gate reports everything that fails, it does not stop at the first.** `-x` is for the loop of one developer. A release
   gate with `-x` shows one broken test per attempt, and an attempt takes an hour.
2. **A skip is not a pass.** The release report lists what was skipped and why (`-ra` is on). A release made with the network
   tests skipped because an online service was down says so, and the owner decides.

## What the tests may and may not do

- Work in a temporary directory and with their own cache (`tmp_path`, `Sherlock(cache_dir=...)`): never write into the
  repository, never delete files of the home of the user, never need to run alone (they run in parallel, one file per worker).
- Be deterministic: seeded random numbers, no wall-clock thresholds. A timing check is a `perf` test and compares scaling, not
  seconds.
- Ask of another package only what its command promises. A test that asserts a file that WATSON writes, or a period that
  EMLS selects, goes stale when that package changes and nobody notices until a release; two did in December 2026. Check
  the property (the injected moon is among the aliases that are as likely as the selected period), not the incidental
  (the selected period is the injected one; `..._summary.pdf` exists).
- Not sleep. Waiting between requests to a service is the job of the `network` marker.

## Where things live

- `sherlockpipe/tests/<module>/`: unit and integration tests, one directory per module of the package.
- `sherlockpipe/tests/test_docs_commands.py`: the smoke test of the documents.
- `sherlockpipe/regression_tests/`: the E2E checks of the entrypoints and of EMLS on real data (the conftest marks everything
  there `e2e` and `slow`; the checks of validated numbers also carry `regression`).
- `sherlockpipe/tests/perf/`: the timing checks (`perf` and `slow`: they run in the release and at night).
- `tools/verify_package.sh`: builds the package, installs it in a clean environment and checks it (CI job `package`, and a step
  of `release.sh --tests`). `tools/verify_release.sh VERSION`: the same for the published version, from PyPI, in a clean container.
- `conftest.py` (root) defines the rules above, `pytest.ini` the markers, `tox.ini` the stages, `.github/workflows` the
  CI and the night.

## Open items

- Classify every module of `sherlockpipe/tests` as unit or integration from its measured time, and move the ones that run a
  full EMLS search on synthetic data (20 to 110 s each) to `integration`, with a smaller grid where the check allows it.
- Make the entrypoint E2E offline: a stored light curve as the target instead of a download, so that they run in the pull
  request and the network ones are a second, nightly check.
- The tests of `lcbuilder`, `foldedleastsquares`, `exoml` and `watson` have the same problems (`pytest-forked` with pytest 9.2,
  Vizier outages that fail the suite); the same tiers apply there.
