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
│   ├── TlsSearcher.py       # TLS via foldedleastsquares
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
├── single_transits/         # Single transit search tools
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
| `TlsSearcher` | TLS search via `foldedleastsquares`. |
| `BlsSearcher` | BLS search. |
| `SignalSelector` (ABC) | Picks the best signal among detrended curves. |
| `OisManager` | Downloads/loads TOI/KOI/EPIC metadata. |

### Execution Flow

1. `__main__.py` or `search/run.py` parses CLI / properties YAML.
2. `run_search()` loads default + user YAML, constructs `SherlockTarget`s.
3. `Sherlock.run()` iterates over targets:
   - **Prepare**: fetch light curve via `lcbuilder`, compute star info, FOV plots, mask known OIs.
   - **Detrend**: apply biweight or GP detrending with multiple window lengths.
   - **Identify signals**: run TLS/BLS on original + detrended curves.
   - **Select best signal** using configured `SignalSelector`.
   - **Mask / subtract** the best signal and repeat up to `max_runs`.
4. Results written to per-object directories (`candidates.csv`, plots, logs).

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
| `python3 -m sherlockpipe.stability --candidate 1,2,4` | System stability with Rebound and SPOCK. `--candidate` is a comma-separated list. |
| `python3 -m sherlockpipe.emls --candidate N` | EMLS exomoon search around a candidate (`emls_N/`). |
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
docker build -t sherlock .
docker run -it sherlock
```

### Key Dependencies

The pins live in `setup.py` (authoritative) and `requirements.txt` (a full freeze that is not used to install). Most of
the scientific stack reaches SHERLOCK **through `dearwatson`**, with exact pins at every step:

```
foldedleastsquares ──► lcbuilder ──► exoml ──► dearwatson ──► sherlockpipe
```

`setup.py` pins `dearwatson` (and `alexfitter`, `rebound`, `astroplan`, ...; `triceratops` comes through `dearwatson`), `dearwatson` pins `exoml==`, `exoml` pins
`lcbuilder==` and `lcbuilder` pins `foldedleastsquares==`. **Taking a new `foldedleastsquares` therefore needs a release of
`lcbuilder`, `exoml` and `dearwatson` first**, and then a pin change here. `setup.py` pins neither `lcbuilder` nor
`foldedleastsquares`; do not add a pin that conflicts with the one of the package that brings them.

| Package | Purpose |
|---------|---------|
| `lcbuilder` | Light curve building/preparation |
| `foldedleastsquares` | TLS search engine (multi-process over the periods) |
| `wotan` | Detrending |
| `alexfitter` | Bayesian transit fitting |
| `dearwatson` | Vetting (WATSON), brings `exoml` |
| `rebound`, `triceratops` | N-body stability, statistical false-positive validation |
| `astroplan` | Observation planning |
| `lightkurve` | Mission data download |
| `tensorflow`, `torch`, `keras` | ML backends (`exoml` keeps `keras<3.16`) |

## Build & Test

### Run Tests (tox — recommended)

```bash
tox
```

Runs two environments:
- `py311-gha`: `pytest --forked -n 1 -v -x sherlockpipe/tests/`
- `py311-local`: `pytest --forked -n 1 -v -x sherlockpipe/regression_tests/`

Notes that cost time before:

- `tox.ini` pins `pytest==9.1.1`. `pytest-forked` 1.7.5 does not work with pytest 9.2: every test run with `--forked`,
  even an empty one, exits with status 3. If tox suddenly fails everything, check the pytest version first.
- Poppler must be in the `PATH` (see Prerequisites) or `release.sh` aborts before running the tests.
- Some tests and data need online services (MAST, ExoFOP, the Vizier catalogues of CDS). Vizier was down in December 2026
  (`/viz-bin/votable` answered 404): `lcbuilder` could not resolve KIC and EPIC stars and the tests that need it skip
  when Vizier returns nothing. A skip for that reason is not a pass of the Kepler and K2 paths.
- Run `python -m pip cache purge` before a test cycle that must see a package published minutes ago: pip keeps a stale
  copy of the index page and reports that the new version does not exist.

### Run Tests (pytest directly)

```bash
# Unit tests
pytest --forked -n 1 -v -x sherlockpipe/tests/

# Regression tests
pytest --forked -n 1 -v -x sherlockpipe/regression_tests/
```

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
   (`foldedleastsquares`, `lcbuilder`, `exoml`, `watson`) have scripts that run `git push --tags`: that uploads **every local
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

- More than 90 % of the time of a search is `foldedleastsquares`, which spreads the periods over `CPU_CORES` processes.
  Before `foldedleastsquares` 1.1.14 it pickled the light curve and the template cache with every period (about 1 MB per
  task, more than 20 GB for a long grid), so adding cores barely helped. Reference full run (TIC 305048087, sector 2, same
  signals): 765 s with 2 cores before, 418-443 s with 2 cores and 195 s with 8 cores after.
- Outside the search, about 50-60 s of a run are fixed costs: imports, the `lcbuilder` queries to MAST (lightkurve lists the
  products of every author), and the field-of-view plots of WATSON (`Watson.vetting_field_of_view` runs one sector at a
  time, `cpus = 1` and `cadence = 121` hard-coded, before the search starts). They do not depend on the cores.
- `run_search(properties, explore, results_dir, cpus)` **overrides** `CPU_CORES` of the YAML with `cpus` when it is not
  `None`; `python -m sherlockpipe` passes none.
- To measure: check `uptime` and the busy cores first (the machine is shared; with a load of 15 or more the timings are
  noise), pin the process with `taskset -c`, keep the number of processes within the limit you were given, set
  `MPLBACKEND=Agg` (a headless run dies with an X server error otherwise), alternate the versions you compare and repeat
  each one. Say how many repetitions a number comes from.

## Keep the documents in sync

A system requirement, a command or a default has to be changed in all of these together: `README.md`,
`docs/source/installation.rst` and the page of the module, `Dockerfile` (`Singularity` builds on the published image),
`docs/AGENTS_USER.md` (the guide for people who use SHERLOCK, copied by them as their `AGENTS.md`) and this file.
The README used to describe a `sherlockpipe.validate` module and `stability --bodies`; neither exists (validation is part of
`sherlockpipe.vet`, stability takes `--candidate`). Check the commands of the code (`--help`) before documenting them.
