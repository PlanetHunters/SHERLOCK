# AGENTS.md — SHERLOCK (sherlockpipe)

> Agent-facing guide for the `SHERLOCK` (sherlockpipe) project.

## CRITICAL: Never Timeout Shell Commands

**WARNING: The `bash` tool defaults to a 120-second (120000ms) timeout if you omit the `timeout` parameter.** This means simply omitting `timeout` will STILL kill long-running SHERLOCK processes. You MUST explicitly pass a timeout value.

SHERLOCK executions (searches, fits, vetting, validation, stability checks, etc.) routinely take hours to days. Any timeout will kill the process mid-execution, producing truncated or useless results.

**Do NOT do this:**
```
bash(command="...")                       # WRONG — defaults to 120s timeout, will kill SHERLOCK
bash(command="...", timeout=120000)       # WRONG — same result
```

**Always pass an explicit, very large timeout:**
```
bash(command="...", timeout=0)            # 0 means no timeout
```

If `timeout=0` is rejected, use the maximum allowed value:
```
bash(command="...", timeout=9007199254740991)
```

Long-running commands should be delegated to a subagent via `task(subagent_type="general")`. The subagent prompt must include the full conda activation command, e.g.: `conda run -n sherlock311 python3 -m sherlockpipe --properties my_properties.yaml`. The subagent must also be instructed to use the timeout pattern above.

## Git Workflow

**CRITICAL: Always push to `origin` (PlanetHunters/SHERLOCK), never to `franpoz`.**

| Remote | URL | Purpose |
|--------|-----|---------|
| `origin` | `PlanetHunters/SHERLOCK` | **Daily work.** All commits, PRs, and pushes go here. |
| `franpoz` | `franpoz/SHERLOCK` | **Releases only.** Only used when syncing forks for version releases. Do NOT push daily work here. |

The `master` branch tracks `origin/master`. When committing changes, always verify the target with `git branch -vv` before pushing.

**Every pull request updates the documentation that it touches, everywhere, in the same pull request:** see
"Documentation goes in the same pull request" at the end of this file.

## Read the `docs/` folder first

The `docs/` folder says how the project is meant to be worked on. Before anything beyond a trivial edit, read what applies, and
update it in the same change when you change what it describes:

| When you... | Read |
|---|---|
| write, change, run or fix tests; decide where a check belongs; touch the CI or `release.sh` | `docs/TESTING.md`: the types of test, what runs at each stage of the life of a change (pull request, merge, night, release, after the release), what a test may do |
| change a system requirement or the installation | `docs/source/installation.rst`, the reference; the README, the user guide and the Dockerfile repeat it |
| change a command, an option or a result | the page of the module in `docs/source/` (`*-module.rst`, `search-proc.rst`); `test_docs_commands.py` fails when a document shows an option that does not exist |
| explain SHERLOCK to a person who uses it | `docs/AGENTS_USER.md`, the guide that users copy as their `AGENTS.md` |

## Before Making Changes

Always understand the user's question or command fully before writing any code. If there is any ambiguity or doubt about what to change, ask clarifying questions. Only make edits when the action is clear and unambiguous. Do not assume intent — confirm it.

## Project Intent

**SHERLOCK** (Search for Hints of Exoplanets fRom Lightcurves Of spaCe-based seeKers) is an end-to-end Python pipeline for exploring TESS, Kepler, and K2 data to search for exoplanetary transit candidates. It can recover known candidates (TOIs, KOIs, EPICs), search for new ones, vet signals, perform Bayesian transit fitting, statistical validation, dynamical stability checks, and compute ground-based observational windows.

- **Package:** `sherlockpipe`
- **Version:** the one in `sherlockpipe/__init__.py` and `setup.py` (`release.sh` bumps both; do not copy it here)
- **Authors:** M. Dévora-Pajares & F.J. Pozuelos
- **License:** MIT
- **Repository:** https://github.com/franpoz/SHERLOCK

## Architecture

```
sherlockpipe/
├── __init__.py              # Patches SSL/requests
├── __main__.py              # Main CLI entrypoint
├── properties.yaml          # Default configuration template
├── search/
│   ├── sherlock.py          # Sherlock class — central orchestrator
│   ├── sherlock_target.py   # SherlockTarget configuration DTO
│   ├── Searcher.py          # ABC for search algorithms
│   ├── TlsSearcher.py       # TLS via transitleastsquares
│   ├── transit_shape.py     # Duration measured on the folded curve; depths, S/N and in-transit points follow it
│   ├── BlsSearcher.py       # BLS search
│   ├── transitresult.py     # Transit search result container
│   └── run.py               # Orchestrates search from YAML
├── scoring/                 # Signal selection algorithms
├── loading/                 # YAML/properties loading helpers
├── ois/                     # Objects of Interest manager
├── bayesian_fit/            # Transit fitting (alexfitter)
├── vetting/                 # Vetting (dearwatson)
├── system_stability/        # Rebound (MEGNO) stability checks
├── observation_plan/        # Ground-based observation planning
├── single_transits/         # MORIARTY: calibrated single-transit search (exoml search_star) and its report (WATSON cards)
├── ir.py                    # Injection and recovery: hands over to tkmatrix
├── search_zones/            # Habitable zone definitions
├── plot/                    # Plotting utilities
├── catalog/                 # Catalog helpers (MAST)
└── tests/ & regression_tests/
```

### Key Classes

| Class | Role |
|-------|------|
| `Sherlock` | Central orchestrator. Prepares, detrends, identifies signals iteratively. |
| `SherlockTarget` | Configuration container for a single target (detrend params, search zone, etc.). |
| `Searcher` (ABC) | Interface for transit search engines. |
| `TlsSearcher` | TLS search via `transitleastsquares`. |
| `BlsSearcher` | BLS search. |
| `SignalSelector` (ABC) | Picks the best signal among detrended curves. |
| `OisManager` | Downloads/loads TOI/KOI/EPIC metadata. |

### Execution Flow

1. `__main__.py` or `search/run.py` parses CLI / properties YAML.
2. `run_search()` loads default + user YAML, constructs `SherlockTarget`s.
3. `Sherlock.run()` iterates over targets:
   - **Prepare**: fetch light curve via `lcbuilder`, compute star info, mask known OIs. In `--explore` the field-of-view plots and
     the target info report are made here, in line, and `lcbuilder` lists what the archives hold for the target
     (`log_available_data`, 10 to 35 s, only information). In a search the field-of-view plots and the report are made in a
     forked process **while the signals are searched** (the sectors still go one after the other: the archives refuse parallel
     requests) and the listing is not asked for.
   - **Detrend**: apply biweight or GP detrending with multiple window lengths.
   - **Identify signals**: run TLS/BLS on original + detrended curves.
   - **Select best signal** using configured `SignalSelector`.
   - **Mask / subtract** the best signal and repeat up to `max_runs`.
4. Results written to per-object directories (`candidates.csv`, plots, logs). After every run `search/search_report.py` rewrites
   `<object_id>_search.pdf` from `candidates.csv` and the run sheets; it can never stop a search.

## Entrypoints

No `console_scripts` in `setup.py`. Entry is via `python -m` module execution or library import.

### CLI Entrypoints (`python -m <module>`)

| Command | Purpose |
|---------|---------|
| `python3 -m sherlockpipe --properties my_properties.yaml` | Run full search pipeline. |
| `python3 -m sherlockpipe --properties my_properties.yaml --explore` | Run only preparation/detrending (no search). |
| `python3 -m sherlockpipe.update` | Download/update TOI/KOI/EPIC metadata. |
| `python3 -m sherlockpipe.update --force` | Force update metadata. |
| `python3 -m sherlockpipe.update --clean` | Wipe and rebuild metadata. |
| `python3 -m sherlockpipe.update --only_ois` | Refresh only the objects of interest. |
| `python3 -m sherlockpipe.vet --properties my_properties.yaml` | Run vetting (WATSON and TRICERATOPS validation) on candidates. **Needs Poppler.** |
| `python3 -m sherlockpipe.vet --candidate N` | Simplified vet from results directory. |
| `python3 -m sherlockpipe.fit --properties my_properties.yaml` | Run Bayesian fitting (alexfitter). |
| `python3 -m sherlockpipe.fit --candidate N` | Simplified fit from results directory. |
| `python3 -m sherlockpipe.fit --candidate N --gpu` | The same with the noise estimation and the nested sampling on an NVIDIA GPU (needs CuPy; not with `--mcmc`). |
| `python3 -m sherlockpipe.stability --candidate 1,2,4` | System stability with Rebound and SPOCK. `--candidate` is a comma-separated list. |
| `python3 -m sherlockpipe.emls --candidate N --exposure_time auto` | EMLS exomoon search around a candidate (`emls_N/`). |
| `python3 -m sherlockpipe.moriarty --candidates 1,2` | Calibrated MORIARTY single-transit search (`moriarty/`, `moriarty_1,2/` with masks): `events.csv`, `scores.csv`, `cards.csv`, `<id>_moriarty.pdf`. |
| `python3 -m sherlockpipe.ir --properties matrix.yaml` | Injection and recovery: runs `tkmatrix` as it is, with its own properties file (`<target>_ir_<n>/`). |
| `python3 -m sherlockpipe.plan --candidate N --observatories obs.csv` | Observation planning. |

### Library Entrypoint

```python
from sherlockpipe.search.sherlock import Sherlock
from sherlockpipe.search.sherlock_target import SherlockTarget
from lcbuilder.objectinfo.MissionObjectInfo import MissionObjectInfo

info = MissionObjectInfo([9], "TIC 181804752", cadence=[1800])
target = SherlockTarget(object_info=info, detrends_number=2, max_runs=1)
Sherlock([target]).run()
```

## Environment Setup

### Prerequisites

- Python `>= 3.11`
- `gcc` and a Fortran compiler (`gfortran`): `ellc==1.9.0` is installed from its PyPI sdist and builds `libellc.so` with meson at
  install time. These two and Poppler (below) are the whole system list; it was verified in a clean `python:3.11-slim` container
  (no `make`, `g++`, Tk or HDF5). The reference text is `docs/source/installation.rst`; keep every other copy equal to it.
- `conda` (tox-conda is used for tests)
- **Poppler (`poppler-utils`: the `pdfinfo` and `pdftoppm` commands).** Required by the vetting report (WATSON converts the
  TRICERATOPS figures and the mission DVR PDFs with `pdf2image`, unguarded) and by the regression suite; `release.sh`
  refuses to run the tests without them. `pip` cannot install them. `vetting/system_tools.py` warns at the start of a vetting.
  Keep it in the Dockerfile, `docs/source/installation.rst`, `README.md` and `docs/AGENTS_USER.md`.

### Conda Environment Setup

```bash
cd /path/to/SHERLOCK
conda create -n sherlock311 python=3.11
conda activate sherlock311

# Install the package (builds the ellc dependency, needs gfortran)
pip install -e .
# or install pinned deps first
pip install -r requirements.txt
```

### Docker (alternative)

```bash
docker build -t sherlock .                                  # installs the latest sherlockpipe of PyPI
docker build --build-arg SHERLOCK_VERSION=1.8.0 -t sherlock:1.8.0 .   # installs exactly that version (what a release does)
docker run -it sherlock
```

The published image is `sherlockpipe/sherlockpipe` on Docker Hub, tagged with every release and `latest`. Its build is part of
the release: see "Releasing SHERLOCK and its dependency chain", item 7.

### Key Dependencies

The pins live in `setup.py` (authoritative) and `requirements.txt` (a full freeze that is not used to install). Most of
the scientific stack reaches SHERLOCK **through `dearwatson`**, with exact pins at every step:

```
transitleastsquares ──► lcbuilder ──► exoml ──► dearwatson ──► sherlockpipe
```

MORIARTY knows the transits that the run deleted from the light curve only through `transit_masks.csv`
(`Sherlock.__write_transit_masks`, read by `single_transits.search.run_transit_masks`): a new way of masking transits
before `lc_predetrends.csv` must add its rows there, or MORIARTY will name its events by the gap rule. The a priori rules
are the calibration of the paper (gap rule included); do not relax them here, change them in `exoml` with a decision.

`setup.py` pins `dearwatson`, `exoml` (MORIARTY imports `exoml.santo.single_transits` directly: keep this pin equal to the one of
`dearwatson`), `alexfitter`, `rebound`, `astroplan`, ... (`triceratops` comes through `dearwatson`); `dearwatson` pins `exoml==`, `exoml` pins
`lcbuilder==` and `lcbuilder` pins `transitleastsquares==`. **Taking a new `transitleastsquares` therefore needs a release of
`lcbuilder`, `exoml` and `dearwatson` first**, and then a pin change here. `setup.py` pins neither `lcbuilder` nor
`transitleastsquares`; do not add a pin that conflicts with the one of the package that brings them.

`tkmatrix` (the command `sherlockpipe.ir`) pins `lcbuilder==` and `ellc==` too, and they must be the versions that SHERLOCK
gets: otherwise pip refuses to install SHERLOCK. **A change of either needs a release of `tkmatrix` with the same version
before the one of SHERLOCK.** tkmatrix is its own project and knows nothing of SHERLOCK; `sherlockpipe/ir.py` only launches it.

| Package | Purpose |
|---------|---------|
| `lcbuilder` | Light curve building/preparation |
| `transitleastsquares` | TLS search engine (numba threads over the periods) |
| `wotan` | Detrending |
| `alexfitter` | Bayesian transit fitting |
| `dearwatson` | Vetting (WATSON), brings `exoml` |
| `rebound`, `triceratops` | N-body stability, statistical false-positive validation |
| `astroplan` | Observation planning |
| `tkmatrix` | Injection and recovery (MATRIX), run by `sherlockpipe.ir` |
| `lightkurve` | Mission data download |
| `tensorflow`, `torch`, `keras` | ML backends (`exoml` keeps `keras<3.16`) |

## Build & Test

### Testing

`docs/TESTING.md` explains the types of test (unit, integration, e2e, smoke, regression, perf), what runs at each stage of the life of
a change (pull request, merge, night, release, after the release) and what a new test must declare. The tiers, with markers (declared in
`pytest.ini`, applied by `conftest.py`):

| Tier | Selects | What is in it |
|------|---------|---------------|
| fast (default) | `-m "not network and not slow"` | Everything that runs offline in seconds: unit tests of the modules, the reports, EMLS with synthetic data, and `test_docs_commands.py`, which runs `--help` of every command that README, AGENTS.md and the docs show and checks the options they mention. |
| network | `-m network` | Needs MAST, ExoFOP or Vizier. **Skipped, not failed, when the service cannot be reached**, so an outage never blocks a release (an outage is not a pass: check the skips). They wait `SHERLOCK_TEST_NETWORK_DELAY` seconds (2) between them. |
| slow | `-m slow` | Takes minutes: a full SHERLOCK run on a real target. |
| regression | `sherlockpipe/regression_tests` | End-to-end checks of the commands on real data (EMLS on a Kepler light curve, the entrypoints). |

```bash
tox -e py311-gha     # the fast tier, what the CI runs on every pull request
tox -e py311-local   # network, slow and regression: what release.sh adds
tox                  # both; release.sh runs this
pytest -n 4 --dist loadfile sherlockpipe/tests -m "not network and not slow"   # the same without tox
```

How the suite is run and why:

- **In parallel, one file per worker** (`-n 4 --dist loadfile`, `SHERLOCK_TEST_WORKERS` changes the 4). `loadfile` keeps the
  module-scoped fixtures of a file in one process, so the expensive ones are computed once. `--forked` is not used any more: it
  recomputed every module fixture in every test (the EMLS regression module took 7 times longer) and `pytest-forked` does not work
  with pytest 9.2 (every forked test, even an empty one, exits with status 3). Each library runs with one thread
  (`OMP_NUM_THREADS=1`...), the parallelism is the workers.
- **No `-x`.** The run reports every failing test. With `-x` each release attempt of one hour showed one broken test, and five
  attempts were needed in December 2026 to find three tests that nobody had run since the code changed.
- **Quiet output.** No `-s` and no `--log-cli-level=DEBUG` (that printed the DEBUG log of TensorFlow, astropy and HTTP of every
  test); the log is captured and shown for a failing test. `--durations=25` lists the slowest tests on every run: watch it.
- **Isolated.** A test that touches the working directory or the caches of the user does it in a temporary directory
  (`TestsSherlock.setUp` shows how, and the OI manager takes a `cache_dir`). A test must never delete files of the home of
  the user, and must not need to run alone.
- **The CI runs tests.** `.github/workflows/tests.yml` installs `gcc`, `gfortran` and `poppler-utils`, and runs `py311-gha` with a
  plain virtualenv. Before, `tox-conda` could not find conda there and the job passed after 43 seconds without running a test.

Notes that cost time before:

- `tox.ini` pins `pytest==9.1.1`.
- Poppler must be in the `PATH` (see Prerequisites) or `release.sh` aborts before running the tests.
- Vizier was down in December 2026 (`/viz-bin/votable` answered 404): `lcbuilder` could not resolve KIC and EPIC stars and the
  tests that need it skip when Vizier returns nothing. A skip for that reason is not a pass of the Kepler and K2 paths.
- Run `python -m pip cache purge` before a test cycle that must see a package published minutes ago: pip keeps a stale
  copy of the index page and reports that the new version does not exist.
- A test that expects the output of another package (the files that WATSON writes, a period of EMLS) goes stale when that package
  changes and nobody sees it until a release. Two did in December 2026: the vetting test asked for the summary pdf that
  `dearwatson` 2.1 no longer writes, and the EMLS test for a period that is now an alias of the selected one. Keep such checks to
  what the command promises.

## TOI / KOI Target Resolution

When a user asks to search, vet, fit, or explore a **TOI** or **KOI** target by its catalog name (e.g. "TOI-2079", "KOI-1234"), you MUST first resolve it to its underlying mission ID:

1. **Look up the TIC or KIC ID** at [https://exofop.ipac.caltech.edu/](https://exofop.ipac.caltech.edu/). Search by TOI/KOI name; the target page will show the corresponding TIC (TESS) or KIC (Kepler) identifier.
2. **Retrieve the known candidates/planets** from the same ExoFOP page. Record each confirmed or candidate planet's period, epoch (t0), duration, and depth. These are needed for masking (`INITIAL_TRANSIT_MASK`) or fitting/vetting configuration.
3. **Use the resolved TIC/KIC ID** when constructing `MissionObjectInfo` or the properties YAML — SHERLOCK downloads data by mission ID, not by TOI/KOI alias.
4. **Populate `INITIAL_TRANSIT_MASK`** with the period, t0, and duration from ExoFOP to mask known signals during the search, or set `INITIAL_OIS_MASK: True` to auto-mask from the built-in OI catalog. **Only enable masking if the user explicitly requests it. Never mask by default.**
5. **Never set `MAX_RUNS` to 0.** The minimum is 1.

Example: "TOI-2079" → TIC 27989529 (from ExoFOP) → uses "TIC 27989529" as the target ID in the YAML.

## Search Configuration — Mandatory Prompts

**CRITICAL: Before running ANY search (`--properties` without `--explore`), you MUST ask the user for:**

- **`PERIOD_MIN`** and **`PERIOD_MAX`** (days) — the search period grid boundaries. Defaults in `properties.yaml` are 0.5–33 d but the user may want a narrower or wider range.
- **`MAX_RUNS`** — how many iterative search runs. Default is 5. **Never set MAX_RUNS to 0.**
- **`SNR_MIN`** and **`SDE_MIN`** — signal detection thresholds. Defaults are 5.0 for both.

Do NOT start a search or explore without explicit confirmation of these values.

## Execution Recipes

> **CRITICAL**: The `bash` tool defaults to a 120s timeout when `timeout` is omitted. You MUST explicitly pass `timeout=0` (or a huge value). See the [CRITICAL section](#critical-never-timeout-shell-commands) at the top. SHERLOCK executions can take hours to days.
>
> Long-running commands MUST be delegated to a subagent via `task(subagent_type="general")`. The orchestrator should never run these inline. The subagent prompt must include the full conda activation command, e.g.: `conda run -n sherlock311 python3 -m sherlockpipe --properties my_properties.yaml`.

### Use Case A: First-Time Setup

```bash
cd /path/to/SHERLOCK
python3 -m pip install -e .
python3 -m sherlockpipe.update --force
```

### Use Case B: Run a Search from YAML

1. Create a properties YAML based on `sherlockpipe/properties.yaml`.
2. Launch:
   ```bash
   python3 -m sherlockpipe --properties my_properties.yaml
   ```
3. Results appear in a directory named after the object ID (e.g., `TIC12345678_[sectors]/`).

### Use Case C: Explore-Only Mode

```bash
python3 -m sherlockpipe --properties my_properties.yaml --explore
```

### Use Case D: Vetting a Candidate

```bash
python3 -m sherlockpipe.vet --candidate 1
```

### Use Case E: Fitting a Candidate

```bash
python3 -m sherlockpipe.fit --candidate 1
```

### Use Case F: Validation (part of the vetting)

```bash
python3 -m sherlockpipe.vet --candidate 1
```

### Use Case G: Stability Analysis

```bash
python3 -m sherlockpipe.stability --candidate 1,2,4
```

### Use Case H: Observation Planning

```bash
python3 -m sherlockpipe.plan --candidate 1 --observatories observatories.csv
```

### Use Case I: Programmatic Usage

```python
from sherlockpipe.search.sherlock import Sherlock
from sherlockpipe.search.sherlock_target import SherlockTarget
from lcbuilder.objectinfo.MissionObjectInfo import MissionObjectInfo

info = MissionObjectInfo([9], "TIC 181804752", cadence=[1800])
target = SherlockTarget(object_info=info, detrends_number=2, max_runs=1)
Sherlock([target]).run()
```

## Releasing SHERLOCK and its dependency chain

The cross-repository protocol is in `C:\workspace\ph\AGENTS.md` (dependency-first order, `bash release.sh VERSION --tests`,
verify the tag and PyPI). What matters here:

1. **Release from a clean clone** (`git clone https://github.com/PlanetHunters/SHERLOCK.git`, set `user.name` and
   `user.email` in it) when your checkout is dirty or has local branches and tags. `release.sh` refuses a dirty tree and
   requires `origin/master` to be an ancestor of `HEAD`.
2. SHERLOCK's `release.sh` pushes `HEAD` to `master` and **only the new tag**. The other repositories of the chain
   (`lcbuilder`, `exoml`, `watson`) have scripts that run `git push --tags`: that uploads **every local
   tag** to the public repository, with the commits behind it, and GitHub does not run the upload workflow when more than
   three tags arrive in one push. Compare `git tag` with `git ls-remote --tags origin` before running them, or use a clean clone.
3. Nothing can be pushed to `master` while a release is running: its final push would not be a fast-forward. Merge
   documentation and other work before or after, not during.
4. Pushing a change to `.github/workflows/` needs the `workflow` scope of the GitHub token (`gh auth refresh -h github.com -s workflow`).
5. The PyPI upload is done by the GitHub workflow of the tag. After the push, wait for the workflow, then check the
   version in a clean environment with `pip install --no-cache-dir --no-deps PACKAGE==VERSION`; `pip index versions` can
   lag behind PyPI by minutes.
6. Never reuse a tag that has been pushed. If the workflow fails because of the workflow itself, publish the next patch
   version unless the owner decides otherwise.
7. **The Docker image is part of the release.** The same workflow (`python-publish.yml`) builds and pushes
   `sherlockpipe/sherlockpipe:<tag>` and `:latest` to Docker Hub right after the upload to PyPI (secrets `DOCKERHUB_USERNAME`
   and `DOCKERHUB_TOKEN`), with `SHERLOCK_VERSION=<tag>` as a build argument: the `Dockerfile` installs exactly that version,
   retries while the index of pip catches up with PyPI, and fails if the installed version is not the asked one. Nobody pushes it
   by hand, and a machine that is not logged in to Docker Hub (this one is not) cannot. A release is not complete until
   `tools/verify_image.sh VERSION` passes (it pulls the image, checks the version and the pins of `dearwatson` and `alexfitter`,
   Poppler, the 9 commands, `pip check`, and that `latest` is the same image). Run it after `tools/verify_release.sh`. If the
   Docker step of the workflow fails, the package is already on PyPI: fix the cause and publish the next patch version, as in 6.

## Known issues

- `python -m sherlockpipe.haunter` is a standalone script: nothing else in SHERLOCK imports it and the documentation does not
  mention it. It downloads the 10-fold models of the old Haunter (`HAUNTER_MODEL_ZIP_URL`, 6 raw inputs) and runs them with
  `exoml`'s `Haunter.predict_cv`. `exoml` 1.5.0 replaced that implementation (7 inputs, log10 outputs, residual network), whose
  `predict_cv` needs fold directories with `train_dataset.csv`, `validation_dataset.csv` and a `model.keras` trained with it, so
  the old models do not load. Checked on 2026-12-05 with the real zip: `predict_cv` of `exoml` 1.5.0 on fold 0 fails with `KeyError: 'input_log10_mass_Mearth'` (the
  old `train_dataset.csv` has no log10 columns and its model is a `model.h5`). No test covers it. It stays
  broken until 10-fold models of the new Haunter are trained and hosted and `HAUNTER_MODEL_ZIP_URL` and `HAUNTER_MODEL_VERSION`
  are updated.

## Performance and benchmarking

- Most of the time of a search is `transitleastsquares`, which spreads the periods over `CPU_CORES` numba threads.
- `sherlockpipe/__init__.py` selects the `workqueue` threading layer of numba (unless `NUMBA_THREADING_LAYER` is set): `wotan` >= 2
  and `transitleastsquares` >= 2 run parallel kernels, and with the OpenMP layer a process forked after them is terminated when it
  runs one, which leaves `multiprocessing.Pool.map` waiting for ever. `workqueue` does not admit parallel kernels called from
  several threads at once, so do not call them from a thread pool. `tests/search/test_fork_after_numba.py` covers it.
- Outside the search there are fixed costs that do not depend on the cores: imports, the `lcbuilder` queries to MAST, and the
  field-of-view plots of WATSON (`Watson.vetting_field_of_view` runs one sector at a time, `cpus = 1` and `cadence = 121`
  hard-coded, because the archive refuses parallel requests). Since `lcbuilder` 0.28.0 the build does not list everything the
  archives hold (that was 10 to 35 s of ~50 s of a build, only to write the log) and skips the authors with no data of the
  mission; on `master` (not yet in a release) the field of view is made in a process of its own while the search runs. TIC
  305048087 sector 2, 8 cores: complete run 185 s -> 118 s (one run each). Explore keeps the listing and took 72 s and 115 s
  in two runs, the difference being how fast MAST answered: almost all of it is waiting for the archives.
- The vetting (`dearwatson` 2.3.0) runs the TRICERATOPS validation in a process of its own next to the plots and the DVR,
  downloads the TRILEGAL population once and validates the scenarios at the same time (one per two cpus, four at most, as many
  as the free memory holds, ~2 GB each): 273 s -> 191 s with the 5 scenarios of the default.
- **What kinds of problem were found, so that the next one is looked for by kind.** (1) Threads that wait for one another:
  BLAS, numba and OpenMP threads times the processes of a pool; every `Pool` starts its workers with
  `sherlockpipe.threads.one_blas_thread_per_worker` (one BLAS and one numba thread) and `test_threads.py` fails for one that does not. (2) Work that grows with
  the data when it should not: drawing every point of 169 pixels, pickling 1 MB per period. (3) Serial waits for a network
  service. (4) The same work done twice: six identical PNGs, TRILEGAL once per scenario. (5) Something computed only to be
  logged. Measure the kind first: the CPU time of a run against its wall time separates waiting from computing, and the slope
  of the cost against the size of the data separates what scales from what does not.
- **The machine is not a constant.** `uptime`, the busy cores and the topology change the numbers: cores 8-15 of the development
  machine are 4 physical cores with SMT (`lscpu`, `thread_siblings_list`), so a speed-up measured on them stops at ~4x. A test
  never asserts seconds. It compares with the alternative measured in the same process at the same moment (a ratio), or it
  checks a property that does not depend on the clock (the BLAS threads, the number of axes). Something found under load,
  like the 200x of a decomposition with the threads free, is reported as found under load.
- `run_search(properties, explore, results_dir, cpus)` **overrides** `CPU_CORES` of the YAML with `cpus` when it is not
  `None`; `python -m sherlockpipe` passes none.
- To measure: check `uptime` and the busy cores first (the machine is shared; with a load of 15 or more the timings are
  noise), pin the process with `taskset -c`, keep the number of processes within the limit you were given, set
  `MPLBACKEND=Agg` (a headless run dies with an X server error otherwise), alternate the versions you compare and repeat
  each one. Say how many repetitions a number comes from.

## Documentation goes in the same pull request

**Every pull request updates the documentation that its change touches, everywhere it is written, in that same pull
request.** Not afterwards and not in a follow-up: a change merged with stale documents is a regression of the documents, and
the next person or agent that reads them acts on what is false. This holds for every kind of change, **performance changes
included**: if a number, a default, a log line, a file, a mode or a limitation changed, the pages that mention it change.

Where to look. A change usually touches several of these; check all of them, do not stop at the first that you find:

| Surface | What lives there |
|---|---|
| `README.md` | what SHERLOCK is, installation, the commands |
| `docs/source/*.rst` (Read the Docs) | one page per module, `search-proc.rst` (the results directory and the explore mode), `installation.rst` (the reference for system requirements), `complete-workflow.rst`, `the-pipeline.rst` |
| `docs/TESTING.md` | the types of test, the stages, what a test may do, where the tests live |
| `docs/AGENTS_USER.md` | the guide for people who use SHERLOCK, copied by them as their `AGENTS.md` |
| `AGENTS.md` (this file) | architecture, execution flow, environment, release, known issues, performance notes |
| `CHANGELOG.md` | every change a user can see, under *Unreleased* |
| docstrings | the API pages of Read the Docs are built from them (autosummary) |
| `sherlockpipe/properties.yaml`, `examples/` | the comments of every option, the example YAML files and notebooks |
| `Dockerfile`, `.github/workflows/*` | system requirements, the stages of the CI (their comments say what they do) |
| `tools/verify_*.sh` | what is checked of the package, the published release and the Docker image, with the list of commands |
| `C:\workspace\ph\AGENTS.md` (not in git) | the dependency graph and the order of the releases of the whole chain |

What counts as a change to document: a command, an option or a default; a file or a directory of the results, or what is
written to the log; a system requirement or a dependency version **and what that version changes**; how the tests or the
CI work; the release; a known issue that appears or goes away; and a measured performance number or a finding about it.

Before you open the pull request:

1. List what your change alters that a reader could rely on.
2. Search every surface for it (`grep -rn` the option, the file name, the old number, the old behaviour) and update what you find.
3. Run `test_docs_commands.py`: it fails when a document shows a command or an option that does not exist.
4. Put a `## Docs` section in the description: the files that you updated, or `Docs: not needed, because ...` with the
   reason. The template of the pull request has it. A pull request without it is not ready.

### When you add, rename or remove a command

`test_docs_commands.py` only checks the commands that a document already shows: it says nothing about a place that forgot a new one.
Go through this list (`sherlockpipe.ir` was merged without the last three):

- `README.md`: the section of the command.
- `docs/source/`: its `*-module.rst` page, the list of pages in `index.rst` and the table of `the-pipeline.rst`; also
  `complete-workflow.rst` if it is a step of the workflow.
- `docs/AGENTS_USER.md`: the table of steps, and "Going further with a candidate" if it works on a candidate.
- `AGENTS.md`: the tree of "Architecture", the table of "CLI Entrypoints" and the number of commands in "Releasing SHERLOCK and its
  dependency chain".
- `CHANGELOG.md`, under *Unreleased*.
- `tools/verify_package.sh`, `tools/verify_image.sh` (the list and the number of commands in its message) and
  `tools/verify_release.sh`: the three have their own `for module in ...` list.
- If it brings a dependency: `setup.py`, `requirements.txt`, "Key Dependencies" here, the packages that `tools/verify_image.sh`
  compares with their pins, and the graph and the order of the releases in `C:\workspace\ph\AGENTS.md`.

Other rules:

- **A dependency that changes what SHERLOCK does or shows** (`lcbuilder`, `exoml`, `dearwatson`, `transitleastsquares`): the
  pull request that bumps its pin here updates these documents too, and the dependency updates its own.
- **Numbers in the documents** say where they come from: the target, the machine, the number of repetitions. A timing is
  not a promise: say the ratio and what it was compared with.
- Check the commands of the code (`--help`) before documenting them. The README once described a `sherlockpipe.validate`
  module and `stability --bodies`; neither exists (validation is part of `sherlockpipe.vet`, stability takes `--candidate`).
