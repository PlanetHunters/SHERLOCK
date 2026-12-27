# AGENTS.md — Using SHERLOCK (user guide for AI coding agents)

> Copy this file as `AGENTS.md` into the directory where you run SHERLOCK, and your AI coding agent
> (Claude Code, Codex, OpenCode, Cursor, ...) will know how to install it, launch searches, read the results and
> go on to vetting, fitting and follow-up. It is written for **people who use SHERLOCK**, not for people who
> develop it (the developer guide is the `AGENTS.md` at the root of the repository).
>
> Documentation: <https://sherlock-ph.readthedocs.io> · Examples: [`examples/`](../examples) ·
> Workshop material: <https://github.com/iaa-so-training/sherlock-tutorial>

## What SHERLOCK is

SHERLOCK (Search for Hints of Exoplanets fRom Lightcurves Of spaCe-based seeKers) is a pipeline to look for transit
signals in **TESS, Kepler and K2** light curves, and to take the best ones further: vetting, Bayesian fitting,
system stability, ground-based observation planning and an exomoon search. Its results are **candidates**, never
confirmed planets: say so in every summary you write.

| Step | Command | What it does |
|------|---------|--------------|
| Metadata | `python -m sherlockpipe.update` | Downloads the TOI, KOI and EPIC catalogues SHERLOCK needs. |
| Search | `python -m sherlockpipe --properties my.yaml` | Downloads the light curve, detrends it and searches for transits iteratively. |
| Explore | `python -m sherlockpipe --properties my.yaml --explore` | Only the preparation stage: light curve, periodogram and first report, no search. The log lists what the archives hold for the target (authors, cadences, sectors): use it to choose `SECTORS` and `AUTHOR`. |
| Vetting | `python -m sherlockpipe.vet --candidate N` | WATSON vetting plus TRICERATOPS statistical validation of candidate N. |
| Fit | `python -m sherlockpipe.fit --candidate N` | Bayesian transit fit with allesfitter (nested sampling by default). |
| Stability | `python -m sherlockpipe.stability --candidate 1,2,3` | N-body stability of the system with REBOUND and SPOCK. |
| Plan | `python -m sherlockpipe.plan --candidate N --observatories obs.csv` | Observable transits from ground-based observatories. |
| Exomoons | `python -m sherlockpipe.emls --candidate N --exposure_time auto` | EMLS exomoon search around candidate N. |
| Single transits | `python -m sherlockpipe.moriarty --candidates 1,2` | Calibrated MORIARTY search of transits seen once, with WATSON cards and one sheet per event. |
| Injection and recovery | `python -m sherlockpipe.ir --properties matrix.yaml` | Runs MATRIX (`tkmatrix`): which planets, by period and radius, could be found in the light curve. The YAML is the one of [MATRIX](https://github.com/PlanetHunters/tkmatrix/blob/master/tkmatrix/properties.yaml), not the one of a search, and no results directory is read. Every scenario is a search: ask before launching a large grid. |

There is no `console_scripts` entry: everything is launched with `python -m`. `sherlockpipe.validate` no longer
exists; the TRICERATOPS validation is part of `sherlockpipe.vet`. Every command accepts `--help`.

## Rules for the agent

1. **Ask before a search.** Do not launch a search or an explore run until the user has confirmed
   `PERIOD_MIN`, `PERIOD_MAX`, `MAX_RUNS`, `SNR_MIN` and `SDE_MIN`. The defaults (0.5–33 d, 10 runs, 5, 5) are only a
   starting point. Never set `MAX_RUNS` to 0; the minimum is 1.
2. **Runs are long.** A search takes minutes to hours per target, and fits, vetting and stability runs can take hours
   to days. Launch them in the background and write the output to a log, for example
   `nohup python -m sherlockpipe --properties my.yaml > run.log 2>&1 &`, then read the log. Never run them with a
   short command timeout, never kill them without asking, and never start two runs on the same results directory.
3. **They need the internet** (MAST, ExoFOP, TIC catalogues) and several GB of disk for light curves and metadata.
4. **Do not invent results.** Report what the files and the log say. If a run fails, show the relevant lines of the
   error and say what you tried; do not hide it behind a summary.
5. **Do not change the science settings silently.** If you change a detrend, a mask or a threshold to get a signal,
   say so; it changes what the result means.
6. **Resolve TOI and KOI names first.** SHERLOCK downloads data by mission id, not by TOI or KOI name. For "TOI-2079"
   find its TIC on <https://exofop.ipac.caltech.edu/> (for a KOI, its KIC), use `TIC 27989529` as the target and
   take the known planets' period, epoch and duration from the same page to fill `INITIAL_TRANSIT_MASK`.

7. **Do not upgrade packages one by one.** SHERLOCK pins its dependencies in a chain (`foldedleastsquares` →
   `lcbuilder` → `exoml` → `dearwatson` → `sherlockpipe`, and `keras` stays below 3.16 because of `exoml`). A
   `pip install -U lcbuilder` or similar breaks the chain; to update, upgrade `sherlockpipe` itself in a clean
   environment: `python -m pip install -U sherlockpipe`.
8. **Stop on the Poppler warning.** The vetting prints a warning at its start if `pdfinfo` or `pdftoppm` is missing.
   When you see it, stop, install Poppler and launch the vetting again: carrying on only means the report fails hours
   later. Check with `pdfinfo -v` before any vetting.
9. **Record the versions.** When you report a result, give `python -m pip show sherlockpipe foldedleastsquares lcbuilder
   dearwatson exoml` and the properties file used (SHERLOCK saves it in the results directory as `properties.yaml`).

## Install

SHERLOCK needs **Python 3.11 or newer** and three tools of the operating system that `pip` cannot install: `gcc`,
`gfortran` (the `ellc` model is built from source) and **Poppler (`poppler-utils`: `pdfinfo` and `pdftoppm`), which the
vetting needs**: the report converts the TRICERATOPS figures and the mission Data Validation Reports with them, and without
them the vetting fails at the end, after the long part. That is all: it was checked in a clean Python 3.11 container, where
`pip install sherlockpipe` took about two minutes. Tk, HDF5, `make`, `g++` or a preinstalled `numpy` are not needed. The
reference is [`docs/source/installation.rst`](source/installation.rst); keep this section equal to it.

```bash
sudo apt install gcc gfortran poppler-utils        # Debian or Ubuntu; check with: gfortran --version && pdfinfo -v
conda create -n sherlock311 python=3.11
conda activate sherlock311
python -m pip install sherlockpipe
python -m sherlockpipe.update                      # first time only; downloads the TOI, KOI and EPIC tables
```

For a source checkout use `python -m pip install -e .`. On a machine without a display set `MPLBACKEND=Agg`, otherwise
matplotlib may try to open a window and the run can die with an X server error.

**GPU search (optional).** Needs an NVIDIA GPU with a CUDA 13 driver. Install `cupy-cuda13x==14.1.1`,
`nvidia-cuda-nvrtc==13.0.88` and `nvidia-cuda-runtime==13.0.96` and set `SEARCH_ENGINE: 'gpu'` and `GPU_DEVICE_ID: 0`
in your YAML. The default is the CPU search. GPU candidates found with SHERLOCK 1.8.1 or earlier had wrong per-transit depths,
transit count, odd/even mismatch, depth error and FAP: search them again.

## Your first search

Create `my.yaml`; only the keys you want to change are needed, everything else comes from the packaged
[`properties.yaml`](../sherlockpipe/properties.yaml).

```yaml
TARGETS:
  'TIC 305048087':          # TIC, KIC or EPIC ids; the quotes matter
    SECTORS: [2]            # a list of sectors or quarters, or 'all'
    MODE: 'GLOBAL'          # GLOBAL: all the sectors together · SECTOR: one by one · BOTH
EXPTIME: [120]              # cadence in seconds: REQUIRED in practice, see below
PERIOD_MIN: 0.5             # days
PERIOD_MAX: 15
MAX_RUNS: 5
SNR_MIN: 5
SDE_MIN: 6
CPU_CORES: 4                # processes of the transit search
DETREND_CORES: 4            # processes of the detrending
```

```bash
python -m sherlockpipe --properties my.yaml --explore   # look at the light curve first
python -m sherlockpipe --properties my.yaml             # the search
```

**Always set `EXPTIME`.** With the default empty value, a TESS target such as TIC 305048087 gets no light curve: the run
ends with `AttributeError: 'NoneType' object has no attribute 'time'` in `lcbuilder` and the command still exits with code 0,
so read the log, not the exit code. Use 120 for TESS 2-minute data (20 for 20-second data) and 200, 600 or 1800 for
FFIs; the examples set it per target (`EXPTIME: 1800`). `AUTHOR` alone does not fix it.

Settings you will want most (defaults in brackets; the full list, with comments, is in `properties.yaml`):

| Key | Meaning |
|-----|---------|
| `PERIOD_MIN`, `PERIOD_MAX` [0.5, 33] | Period range searched, in days. `SEARCH_ZONE: 'hz'` or `'ohz'` replaces it with the habitable zone. |
| `MAX_RUNS` [10] | Search rounds. After each round the best signal is masked and the search is repeated. |
| `SNR_MIN`, `SDE_MIN` [5, 5] | Thresholds for a signal to be accepted; the run stops when the best signal fails them. |
| `DETREND_METHOD` [`biweight`], `DETRENDS_NUMBER` [6] | `biweight` or `gp`, and how many window lengths are tried. |
| `DETREND_L_MIN`, `DETREND_L_MAX` | Window range of the detrending; by default derived from the transit duration. |
| `BEST_SIGNAL_ALGORITHM` [`quorum`] | How the best signal is chosen among the detrended curves (`basic`, `border-correct`, `quorum`, `basic-snr`, `border-correct-snr`, `quorum-snr`, `average-spectrum`). |
| `CPU_CORES` [7], `DETREND_CORES` [7] | Parallel processes of the search and of the detrending. With `foldedleastsquares` 1.1.14 or newer (check `pip show foldedleastsquares`) the search scales with `CPU_CORES`; older versions gain little from extra cores. Leave some for the rest of the machine. |
| `EXPTIME` [empty: set it], `AUTHOR` [SPOC, TESS-SPOC, Kepler] | Which light curves are downloaded: the cadence in seconds and the pipeline. |
| `INITIAL_TRANSIT_MASK` | Known transits to mask before searching: a list of `T0`, `P` (days) and `D` (minutes). |
| `INITIAL_OIS_MASK` [False] | Mask the TOIs and KOIs SHERLOCK already knows. |
| `STAR` | Your own stellar parameters per target (`MASS`, `RADIUS`, `TEFF`, `LD_COEFFICIENTS`, with errors). |
| `IGNORE_ORIGINAL` [False] | Skip the undetrended curve in the search. |
| `AUTO_DETREND_ENABLED` [False] | Removes a strong periodic trend first. Good for fast rotators, bad for hot Jupiters. |

More examples, one per feature, are in [`examples/properties`](../examples/properties).

A run has fixed costs before the search starts, about one minute even for a single sector: importing the libraries,
querying MAST for the light curve and the star, and the field-of-view plots (about 20 s per sector). It is normal and
does not shrink with more cores. The search of every detrended curve that follows is what scales.

## Reading the results

Each target gets a directory named `TIC305048087_[2]` (`_all` when all the sectors are used), containing:

| File or directory | Content |
|-------------------|---------|
| `<name>_search.pdf` | **Read this first**: a table with the signal that every run selected and, one per page, the sheet of each (folded transit, TLS spectrum, parameter checks and the individual transits). Written again after every run; for an older execution: `python -m sherlockpipe.search.search_report <target directory>`. |
| `candidates.csv` | One row per accepted signal. **The candidate number `N` used by every other command is the row number, starting at 1.** |
| `<name>_candidates.log`, `<name>_report.log` | The log of the run and the table of the most promising candidates. |
| `1/`, `2/`, ... | One directory per search run, with a plot per detrended curve and `Run_N_SELECTED_...png`, the chosen one. |
| `lc_0.csv`, `lc_1.csv`, ... | The light curve before detrending (`lc_0`) and every detrended version (`time, flux, flux_err`). |
| `lc_data.csv`, `params_star.csv`, `apertures.yaml`, `properties.yaml` | Raw data, the stellar parameters used, the apertures, and the properties of the run. |
| `transits_stats.csv` | Depth of every individual transit of every candidate. |
| `fov/`, `periodicity/`, `rms_mask/`, `detrends/` | Field-of-view plots, periodicity analysis, masked noisy regions and detrending plots. In a search the field of view (`fov/`, `tpfs/`, and `*_info.pdf`, which includes it) is made while the signals are searched: if it is not there yet, wait for the run to end before saying it is missing. |
| `fit_[N]/`, `vet_N/`, `emls_N/` | Created later by the fit, vetting and exomoon commands. |

Columns of `candidates.csv` you will use: `period` (days), `duration` (minutes), `t0` (in the time system of the
mission, BTJD for TESS), `depth` (ppt), `snr`, `sde`, `border_score` (the closer to 1, the farther the transits are from data gaps and
borders), `oi` (the TOI or KOI that matches, if any), `rad_p` (planet radius in Earth radii), `rp_rs`, `hz`,
`transits` and `sectors`.

How to talk about them: an SDE well above 7–9 and an SNR above 7 are the usual signs of a robust detection; low
`border_score` values, only two transits, or a period that is an integer multiple of a known one should be flagged
as risks. A matching `oi` means the signal is already known.

## Going further with a candidate

Run these from the target directory (or pass `--object_dir /absolute/path`). `N` is the candidate number.

```bash
python -m sherlockpipe.fit  --candidate N          # allesfitter fit; results in fit_[N]/
python -m sherlockpipe.vet  --candidate N          # WATSON + TRICERATOPS; results in vet_N/
python -m sherlockpipe.stability --candidate 1,2,3 # stability of the system formed by those candidates
python -m sherlockpipe.plan --candidate N --observatories observatories.csv
python -m sherlockpipe.emls --candidate N --exposure_time auto  # exomoon search; results in emls_N/
python -m sherlockpipe.moriarty --candidates 1  # single transits; results in moriarty_1/ (moriarty/ without masks)
```

- **Fit.** Several candidates at once with `--candidate 1,2`. `--cpus` sets the processes, `--mcmc` uses MCMC instead
  of nested sampling, `--detrend gp|no` selects the detrending inside the fit, `--only_initial` stops after the
  initial fit. `--gpu` runs the noise estimation and the nested sampling on an NVIDIA GPU (same CuPy as the GPU search; not with `--mcmc`). Run the fit before the vetting: the vetting uses the fitted parameters when `fit_[N]/main` exists.
- **Vetting.** `--cpus` sets the processes, `--only_summary` produces only the summary report. Besides a candidate
  of a search, `--properties vet.yaml` vets a signal you describe yourself (see
  [`examples/vetting`](../examples/vetting)); the TRICERATOPS options (`--triceratops_*`) accept your own light
  curve, contrast curve and nearby stars. The WATSON-NET neural network runs by default; `--gpt` needs an API key and
  is optional.
- **Stability.** Takes the candidates as a comma-separated list, or a YAML with additional bodies
  ([`examples/stability`](../examples/stability)). Results go to a `stability` directory, with one line per
  simulated scenario in `stability.csv`, sorted by score.
- **Plan.** `observatories.csv` lists the observatories (see [`examples/observatories.csv`](../examples/observatories.csv));
  use `--lat --lon --alt --tz` for a single site. It needs the ephemeris of the fit, so run the fit first.
- **Exomoons (EMLS).** `--mask_candidates 1 2` masks the transits of other candidates, `--planet_mass` (Earth masses)
  overrides the forecast mass, `--min_moon_radius` and `--max_moon_radius` set the radii in Earth radii. The results
  are in `emls_N/emls.log` and `emls_N/emls_results.json`. An EMLS detection is a screening result: read the
  log for its false-alarm probability and its checks before calling anything a moon candidate.
- **Single transits (MORIARTY).** Without options it searches the whole light curve and names every event that falls on a
  transit of a signal of the run (`sherlock_signal` in `events.csv`, listed apart in the report), so there is no need to mask
  the signals to know which events are theirs. `--candidates 1,2` masks the transits of those signals instead; the target's TOIs,
  CTOIs, KOIs and K2 objects of `~/.sherlockpipe` are masked too (`--no_catalog_mask` to skip), and the transits
  masked by the run itself (`INITIAL_TRANSIT_MASK`, `INITIAL_OIS_MASK`, listed in `transit_masks.csv`) are always known
  transits. The first page gives the rules coverage: how much of the light curve stays open to new 1, 2 and 4 h transits
  (known transits close part of it). The pixel cards use the run's `tpfs/`. Every event
  with network score >= 0.5 (`--min_score`) is reported in `moriarty/events.csv`, `moriarty/cards.csv` and
  `moriarty/<object id>_moriarty.pdf`: a table of cards and one sheet per event, the most worrying first. A red card
  means that a mandatory filter of the calibrated search fails (rules, S/N corrected for red noise, transit shape,
  distance to a gap, background veto); amber, that an optional check warns (centroids, pointing, neighbours,
  asteroids...) or that the network score is below its calibrated threshold. Only events without red cards and
  without amber network cards pass every calibrated filter (`candidate` in `events.csv`). The vetoes of the catalogue
  search that compare many stars at the same time are not applied: check other stars of the sector before trusting an
  event. The model (47 MB) is downloaded the first time; `--offline` skips the online checks of the cards.

## Using SHERLOCK from Python

```python
from lcbuilder.objectinfo.MissionObjectInfo import MissionObjectInfo
from sherlockpipe.search.sherlock import Sherlock
from sherlockpipe.search.sherlock_target import SherlockTarget

info = MissionObjectInfo([9], "TIC 181804752", cadence=[1800])
Sherlock([SherlockTarget(object_info=info, detrends_number=2, max_runs=1)]).run()
```

## When something goes wrong

| Symptom | Likely cause and what to do |
|---------|-----------------------------|
| `AttributeError: 'NoneType' object has no attribute 'time'` from `lcbuilder`, no `lc.csv`, exit code 0 | No light curve was found for the cadence. Set `EXPTIME` (see above). |
| `XIO: fatal IO error ... on X server` | No display. Run with `MPLBACKEND=Agg`. |
| `PDFInfoNotInstalledError`, or a warning that Poppler was not found, while vetting | Install `poppler-utils` (`conda install -c conda-forge poppler` also works); the Python package `pdf2image` is not enough. Then run the vetting again. |
| Build error mentioning `ellc` or Fortran | Install `gfortran` and a C compiler, then reinstall. |
| Errors reaching MAST, ExoFOP or Vizier | The services are sometimes down or slow. Retry later; do not loop on it. A KIC or EPIC target failing with `object of type 'NoneType' has no len()` usually means the Vizier catalogue service is not answering. |
| "User selected a wrong candidate number" | `N` is the row of `candidates.csv`, starting at 1. |
| The search finds nothing | Check the period range, the sectors, and whether a known planet should be masked. Run `--explore` and look at the periodogram before relaxing thresholds. |
| Many warnings from TensorFlow about CUDA or `cuInit` | Harmless on machines without a GPU. |
| `python -m sherlockpipe.haunter` fails loading its models | Known: that standalone script (planetary interior prediction, not part of the search pipeline) needs models trained with the new Haunter of `exoml` 1.5.0, which are not published yet. Do not try to fix it by downgrading `exoml`. |
| Results look stale after a SHERLOCK upgrade | Run `python -m sherlockpipe.update --force`, and re-run, since the results of different versions are not always comparable. |

The `--explore` help text printed by `--help` ("Whether to run using mcmc or ns") is a typo of the program: the flag
stops the run after the preparation stage.

## Citing

If SHERLOCK contributes to a publication, cite Dévora-Pajares et al. (2024),
[MNRAS 532, 4752](https://ui.adsabs.harvard.edu/abs/2024MNRAS.532.4752D/abstract), and, if you wish,
Pozuelos et al. (2020), [A&A 641, A23](https://ui.adsabs.harvard.edu/abs/2020A%26A...641A..23P/abstract).
