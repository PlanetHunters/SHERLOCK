"""
The calibrated MORIARTY single-transit search of a SHERLOCK results directory.

MORIARTY scores every cadence of the light curve with the fine-tuned SANTO network of ``exoml`` and runs, through
:func:`exoml.santo.single_transits.search_star`, the chain of the calibrated catalogue search: segments, network
regions, a priori selection rules, characterization (box fit, red-noise S/N, transit shape, periods, radius, centroid,
pointing and background checks) and the calibrated decision. Every event whose network score reaches ``min_score``
(0.5 by default) is reported, with one ``pass_*`` column per filter:

* mandatory filters: ``pass_rules`` (a priori rules and characterization), ``pass_snr_red`` (S/N corrected for red
  noise >= 5), ``pass_shape`` (transit shape against a step, a sinusoid and a polynomial, delta BIC >= 25.64),
  ``pass_gap`` (at least 0.5 d from a gap of 0.5 d or more, or from a segment edge) and ``pass_background`` (the
  background veto);
* ``pass_network``: the network score reaches its calibrated threshold (0.90 below 1200 s cadence, 0.55 from 1200 s).

The two shared-time vetoes of the catalogue search need many stars observed at the same time and are not applied to
one star.

The light curve of the results directory may come without the transits that the SHERLOCK run masked
(``INITIAL_TRANSIT_MASK``, ``INITIAL_OIS_MASK``): lcbuilder deletes those cadences. They are read from
``transit_masks.csv`` (written by the run; ``properties.yaml`` for older runs) and passed to the search as known
transits, as the SHERLOCK candidates given with ``--candidates`` are and, unless ``--no_catalog_mask``, the objects of
interest of the target in SHERLOCK's TOI, CTOI, KOI and K2 catalogues. The events at a known transit stay in
``events.csv`` but the report lists them apart (the known transits that the network recovers), without cards or pages. The a priori gap rule of the calibrated search counts the cadences of a known transit as missing data
(removed or not), which leaves part of the light curve of a star with short-period planets blind: the report gives the
fraction of the observed time where the rules would accept a new transit (:func:`rules_coverage`).

Outputs of :meth:`MoriartySearch.run`, in ``moriarty/`` (``moriarty_<runs>/`` when candidates are masked):
``events.csv`` (every event of the search), ``scores.csv`` (network score per cadence), ``cards.csv`` (the WATSON
cards of every event) and ``<object_id>_moriarty.pdf`` (the report). The report is never allowed to stop the search.
"""
import logging
import os
import shutil

import numpy as np
import pandas as pd

#: Mandatory filters of the calibrated search (a failure is a red card) and the optional network threshold (amber).
MANDATORY_PASS_COLUMNS = ('pass_rules', 'pass_snr_red', 'pass_shape', 'pass_gap', 'pass_background')
#: Transit masks applied by the SHERLOCK run to the light curve (written by the search, read here).
TRANSIT_MASKS_FILE = 'transit_masks.csv'
#: Object-of-interest catalogues that SHERLOCK keeps in ``~/.sherlockpipe`` (``OisManager``).
CATALOG_FILES = ('tois.csv', 'ctois.csv', 'kois.csv', 'epic_ois.csv')
#: Origin of the mission time of each identifier prefix (BTJD for TESS, BKJD for Kepler and K2).
MISSION_EPOCH_OFFSETS = {'TIC': 2457000.0, 'KIC': 2454833.0, 'EPIC': 2454833.0}
#: Durations (hours) of the coverage of the a priori rules shown in the report.
COVERAGE_DURATIONS_H = (1.0, 2.0, 4.0)
#: Columns of ``lc_data.csv`` (lcbuilder) renamed for the WATSON single-transit sheets.
LC_DATA_TO_FRAME = {'background_flux': 'sap_bkg', 'centroids_x': 'centroid_x', 'centroids_y': 'centroid_y',
                    'motion_x': 'motion_x', 'motion_y': 'motion_y'}
EVENTS_FILE = 'events.csv'
SCORES_FILE = 'scores.csv'
CARDS_FILE = 'cards.csv'


def report_file_name(object_id):
    """Name of the PDF report of a MORIARTY run of ``object_id``."""
    return f"{object_id}_moriarty.pdf"


def star_parameters(star_df):
    """
    ``exoml`` ``StarParameters`` from the first row of SHERLOCK's ``params_star.csv`` (``R_star`` and ``M_star`` with
    the largest of their lower and upper errors; ``radius`` and ``mass`` when those are missing), or None when the
    radius or the mass is unknown: the search then computes no periods nor planet radius.
    """
    from exoml.santo.single_transits import StarParameters
    if star_df is None or len(star_df) == 0:
        return None
    row = star_df.iloc[0]

    def value(*names):
        for name in names:
            number = pd.to_numeric(row.get(name, np.nan), errors='coerce')
            if np.isfinite(number):
                return float(number)
        return np.nan

    def error(*names):
        values = [abs(float(v)) for v in (pd.to_numeric(row.get(n, np.nan), errors='coerce') for n in names)
                  if np.isfinite(v)]
        return max(values) if values else 0.0
    star = StarParameters(radius=value('R_star', 'radius'), mass=value('M_star', 'mass'),
                          radius_err=error('R_star_lerr', 'R_star_uerr'), mass_err=error('M_star_lerr', 'M_star_uerr'))
    return star if star.is_valid() else None


def known_transits_from_candidates(candidates, name="SHERLOCK candidate {number}"):
    """
    ``exoml`` ``KnownTransit`` objects from rows of SHERLOCK's ``candidates.csv`` (``period`` and ``t0`` in days,
    ``duration`` in minutes, optional ``per_err`` and ``number``, the 1-based row). Given to the search, it masks one
    duration at each side of every mid-transit, leaves those cadences out of the baselines and rejects an event close to
    one of them (``known_transit``). ``name`` is formatted with ``number``.
    """
    from exoml.santo.single_transits import KnownTransit
    if candidates is None:
        return []
    transits = []
    for index, row in candidates.reset_index(drop=True).iterrows():
        period, t0 = float(row['period']), float(row['t0'])
        duration_days = float(row['duration']) / 60 / 24
        period_err = pd.to_numeric(row.get('per_err', 0.0), errors='coerce')
        number = pd.to_numeric(row.get('number', index + 1), errors='coerce')
        number = int(number) if np.isfinite(number) else index + 1
        transits.append(KnownTransit(epoch=t0, period=period, duration=duration_days,
                                     name=name.format(number=number),
                                     period_err=float(period_err) if np.isfinite(period_err) else 0.0))
    return transits


def known_transits_from_masks(masks, source='masked by the run'):
    """``KnownTransit`` objects from transit masks of SHERLOCK (``P`` and ``T0`` in days, ``D`` in minutes, optional
    ``name``). Masks without a finite period and epoch are skipped."""
    from exoml.santo.single_transits import KnownTransit
    transits = []
    for number, mask in enumerate(masks or [], start=1):
        try:
            period, t0, duration = float(mask['P']), float(mask['T0']), float(mask['D']) / 60 / 24
        except (KeyError, TypeError, ValueError):
            continue
        if not (np.isfinite(period) and np.isfinite(t0) and np.isfinite(duration)):
            continue
        name = str(mask.get('name') or f"mask {number}")
        transits.append(KnownTransit(epoch=t0, period=period, duration=duration, name=f"{name} ({source})"))
    return transits


def _properties_masks(object_dir, object_id):
    """``INITIAL_TRANSIT_MASK`` of ``properties.yaml`` in the results directory (the target entry overrides the global
    one), or an empty list."""
    path = os.path.join(object_dir, 'properties.yaml')
    if not os.path.exists(path):
        return []
    import yaml
    with open(path) as file:
        properties = yaml.safe_load(file) or {}
    masks = properties.get('INITIAL_TRANSIT_MASK')
    wanted = str(object_id).replace(' ', '').upper()
    for target, config in (properties.get('TARGETS') or {}).items():
        if str(target).replace(' ', '').upper() == wanted and isinstance(config, dict) \
                and config.get('INITIAL_TRANSIT_MASK') is not None:
            masks = config['INITIAL_TRANSIT_MASK']
    return list(masks or [])


def run_transit_masks(object_dir, object_id):
    """
    The transits that the SHERLOCK run masked in the light curve, as ``KnownTransit``: ``transit_masks.csv`` of the run
    (user masks and the masked objects of interest), or, for runs older than that file, the ``INITIAL_TRANSIT_MASK`` of
    ``properties.yaml``. Never raises: a mask that cannot be read is logged and left out.
    """
    try:
        path = os.path.join(object_dir, TRANSIT_MASKS_FILE)
        if os.path.exists(path):
            table = pd.read_csv(path)
            return known_transits_from_masks(table.to_dict('records'))
        masks = _properties_masks(object_dir, object_id)
        report_logs = [n for n in os.listdir(object_dir) if n.endswith('_report.log')]
        for name in report_logs:
            with open(os.path.join(object_dir, name), errors='replace') as file:
                if 'Masking OIS' in file.read():
                    logging.warning("The run masked the objects of interest (INITIAL_OIS_MASK) but has no "
                                    f"{TRANSIT_MASKS_FILE}: their ephemerides are unknown here, events at them will be "
                                    "named by the gap rule instead of as known transits")
                    break
        return known_transits_from_masks(masks)
    except Exception:
        logging.exception("The transit masks of the SHERLOCK run could not be read")
        return []


def _first_finite(row, names):
    for name in names:
        value = pd.to_numeric(row.get(name, np.nan), errors='coerce')
        if np.isfinite(value):
            return float(value)
    return np.nan


def catalog_known_transits(object_id, catalog_dir=None):
    """
    The objects of interest of the target in the catalogues that SHERLOCK keeps (``tois.csv``, ``ctois.csv``,
    ``kois.csv``, ``epic_ois.csv`` in ``catalog_dir``, ``~/.sherlockpipe`` by default), as ``KnownTransit`` with their
    epoch and period uncertainties, so that the known-transit rule widens as the ephemeris drifts. The epochs (BJD) are
    moved to the mission time of the identifier (BTJD for TIC, BKJD for KIC and EPIC); the CTOI epochs are read from
    their own column. Objects without an epoch or a duration, or with an epoch that is not a time of the mission, are
    skipped; objects without a period are single transits (only their epoch is known). Every disposition is used: a
    false positive is still a dip in the light curve. The catalogues are not downloaded here (a SHERLOCK search does
    it); a missing catalogue is skipped. Never raises.
    """
    from exoml.santo.single_transits import KnownTransit
    try:
        object_id = str(object_id).strip()
        prefix = object_id.split(' ')[0].upper()
        offset = MISSION_EPOCH_OFFSETS.get(prefix)
        if offset is None:
            return []
        directory = os.path.expanduser(catalog_dir or os.path.join('~', '.sherlockpipe'))
        wanted = object_id.replace(' ', '').upper()
        transits, names = [], set()
        for file_name in CATALOG_FILES:
            path = os.path.join(directory, file_name)
            if not os.path.exists(path):
                continue
            table = pd.read_csv(path, low_memory=False)
            if 'Object Id' not in table:
                continue
            rows = table[table['Object Id'].astype(str).str.replace(' ', '').str.upper() == wanted]
            for _, row in rows.iterrows():
                name = str(row.get('OI', '') or '').strip() or f"{object_id} {file_name}"
                epoch = _first_finite(row, ('Epoch (BJD)', 'Transit Epoch (BJD)'))
                duration_h = _first_finite(row, ('Duration (hours)',))
                if name in names or not np.isfinite(epoch) or not (np.isfinite(duration_h) and duration_h > 0):
                    continue
                epoch = epoch - offset if epoch > offset else epoch
                if not -1e4 < epoch < 1e5:
                    continue
                period = _first_finite(row, ('Period (days)',))
                period = period if np.isfinite(period) and period > 0 else np.nan
                epoch_err = abs(_first_finite(row, ('Epoch (BJD) err', 'Transit Epoch (BJD) err')))
                period_err = abs(_first_finite(row, ('Period (days) err', 'Period (days) Error')))
                disposition = next((str(row[c]) for c in ('Disposition', 'TESS Disposition', 'koi_pdisposition')
                                    if c in row and isinstance(row[c], str) and row[c].strip()), '')
                label = f"{name} ({disposition}, catalogue)" if disposition else f"{name} (catalogue)"
                transits.append(KnownTransit(epoch=epoch, period=period, duration=duration_h / 24, name=label,
                                             epoch_err=epoch_err if np.isfinite(epoch_err) else 0.0,
                                             period_err=period_err if np.isfinite(period_err) else 0.0))
                names.add(name)
        return transits
    except Exception:
        logging.exception("The catalogues of objects of interest could not be read")
        return []


def known_event_mask(events, known_transits):
    """Rows of ``events`` at a known transit, by the known-transit rule of the calibrated search (with the ephemeris
    uncertainty), whatever reason the selection gave."""
    if events is None or len(events) == 0 or not known_transits:
        return np.zeros(0 if events is None else len(events), dtype=bool)
    from exoml.santo.single_transits import close_to_known_transit
    from exoml.santo.single_transits.search import TOLERANCE_DAYS
    return np.array([close_to_known_transit(float(t0), known_transits, TOLERANCE_DAYS) is not None
                     for t0 in events['t0']], dtype=bool)


def signal_of_events(events, signals, numbers):
    """
    For every row of ``events``, the 1-based number of the SHERLOCK signal (row of ``candidates.csv``) whose transit
    the event falls on, by the known-transit rule of the calibrated search, or NaN. ``signals`` are ``KnownTransit``
    objects (:func:`known_transits_from_candidates`) and ``numbers`` their signal numbers, in the same order; they only
    name the events: they are not masked.
    """
    if events is None or len(events) == 0 or not signals:
        return np.full(0 if events is None else len(events), np.nan)
    from exoml.santo.single_transits import close_to_known_transit
    from exoml.santo.single_transits.search import TOLERANCE_DAYS
    out = []
    for t0 in events['t0']:
        match = close_to_known_transit(float(t0), signals, TOLERANCE_DAYS)
        out.append(next((n for s, n in zip(signals, numbers) if s is match), np.nan) if match is not None else np.nan)
    return np.array(out, dtype=float)


def rules_coverage(time, known_transits=(), cadence_s=None, durations_h=COVERAGE_DURATIONS_H, samples=2000,
                   min_gap_days=0.5):
    """
    Fraction of the observed time where the a priori rules of the calibrated search would accept a new transit of each
    duration: ``{duration_h: fraction}``. The candidate mid-times are spread evenly over the stretches of data
    separated by gaps of ``min_gap_days`` or more (the gaps of the gap veto: orbit and sector gaps are not observed
    time, while a removed transit or a shorter gap counts as time where nothing can be accepted). The known transits are
    left out of the time as the search does; momentum dumps are ignored. ``None`` when it cannot be computed.
    """
    try:
        from exoml.santo.single_transits import calibrated_select_event
        from exoml.santo.single_transits.ephemerides import known_transits_mask
        time = np.sort(np.asarray(time, dtype=float)[np.isfinite(time)])
        if len(time) < 10:
            return None
        cadence = float(np.median(np.diff(time)) * 86400) if cadence_s is None else float(cadence_s)
        known = list(known_transits or [])
        selection_time = time[~known_transits_mask(time, known)] if known else time
        edges = np.r_[0, np.flatnonzero(np.diff(time) >= min_gap_days) + 1, len(time)]
        spans = [(time[a], time[b - 1]) for a, b in zip(edges[:-1], edges[1:]) if b - a > 1]
        total = sum(stop - start for start, stop in spans)
        if total <= 0:
            return None
        t0s = np.concatenate([np.linspace(start, stop, max(2, int(round(samples * (stop - start) / total))))
                              for start, stop in spans])
        coverage = {}
        for duration_h in durations_h:
            points = max(int(round(duration_h * 3600 / cadence)), 1)
            kept = sum(calibrated_select_event(selection_time, t0, points, cadence, known)[0] is None for t0 in t0s)
            coverage[float(duration_h)] = kept / len(t0s)
        return coverage
    except Exception:
        logging.exception("The coverage of the a priori rules could not be computed")
        return None


def mandatory_verdict(row):
    """'red' when a mandatory filter of the event fails, 'amber' when only the network threshold does, else 'green'.
    The verdict of the report comes from the WATSON cards, which add the optional checks; this one is the fallback
    when the cards cannot be computed."""
    if not all(bool(row.get(column, True)) for column in MANDATORY_PASS_COLUMNS):
        return 'red'
    return 'green' if bool(row.get('pass_network', True)) else 'amber'


def _read_csv(path):
    return pd.read_csv(path) if os.path.exists(path) else None


def watson_frame(lc_df, lc_data=None, lc_with_sectors=None):
    """
    The light curve table of the WATSON single-transit sheets: ``time`` and ``flux`` of the searched light curve,
    the sector of each cadence (from ``lc.csv``) and, from ``lc_data.csv``, the flux in e-/s as ``sap_flux`` (it is
    the PDCSAP flux: lcbuilder keeps no SAP flux), ``sap_bkg``, the centroids and the pointing, matched to the nearest
    cadence within half a cadence.
    """
    frame = pd.DataFrame({'time': lc_df['time'].to_numpy(dtype=float), 'flux': lc_df['flux'].to_numpy(dtype=float)})
    frame = frame.loc[np.isfinite(frame['time'])].sort_values('time').reset_index(drop=True)
    if len(frame) < 2:
        return frame
    tolerance = float(np.nanmedian(np.diff(frame['time']))) / 2
    if lc_with_sectors is not None and 'sector' in lc_with_sectors:
        sectors = lc_with_sectors[['time', 'sector']].dropna().sort_values('time')
        frame = pd.merge_asof(frame, sectors, on='time', direction='nearest', tolerance=max(tolerance, 1 / 24))
    if lc_data is not None and 'time' in lc_data:
        columns = {'flux': 'sap_flux', **{k: v for k, v in LC_DATA_TO_FRAME.items() if k in lc_data}}
        auxiliary = lc_data[['time'] + [c for c in columns if c in lc_data]].rename(columns=columns)
        auxiliary = auxiliary.loc[np.isfinite(auxiliary['time'])].sort_values('time')
        frame = pd.merge_asof(frame, auxiliary, on='time', direction='nearest', tolerance=tolerance)
    return frame


class MoriartySearch:
    """
    The calibrated MORIARTY single-transit search of one SHERLOCK results directory.

    Parameters
    ----------
    object_dir : str or None
        Results directory of the target (the current directory when None).
    object_id : str
        Name of the target (``TIC 224298134``): written in the outputs and part of the random seed of every event.
    candidates_df : pandas.DataFrame, optional
        SHERLOCK candidates whose transits are masked as known (``period``, ``t0``, ``duration`` in minutes,
        ``run``). None or empty: nothing is masked.
    min_score : float
        Events whose network score is below it are not reported (0.5 by default).
    lc_file : str
        Light curve of the results directory to search (``lc_predetrends.csv``: the light curve before the detrend).
    workers : int
        Processes for the characterization of the events.
    online : bool
        Whether the WATSON cards query the TIC, TESScut, SkyBoT and ExoFOP (each optional).
    model_path : str, optional
        Fine-tuned SANTO model (see :func:`exoml.santo.single_transits.moriarty_model_path`); by default the
        environment variable ``EXOML_MORIARTY_MODEL`` or the copy downloaded to ``~/.exoml/models``.
    batch_size : int
        Batch size of the network predictions (only speed and memory: the scores do not depend on it).
    catalog_mask : bool
        Whether the objects of interest of the target in SHERLOCK's catalogues (TOIs, CTOIs, KOIs, K2) are known
        transits too (:func:`catalog_known_transits`).
    catalog_dir : str, optional
        Directory of those catalogues (``~/.sherlockpipe`` by default).
    signals_df : pandas.DataFrame, optional
        The other signals of the SHERLOCK run (rows of ``candidates.csv`` with their 1-based ``number``), not masked:
        the search runs on the whole light curve and an event on one of their transits gets its number in the column
        ``sherlock_signal`` of ``events.csv`` and is listed with the known transits in the report.
    """

    def __init__(self, object_dir, object_id, candidates_df=None, min_score=0.5, lc_file='lc_predetrends.csv',
                 workers=1, online=True, model_path=None, batch_size=1024, catalog_mask=True, catalog_dir=None,
                 signals_df=None):
        self.object_dir = os.getcwd() if object_dir is None else object_dir
        self.object_id = object_id
        self.candidates_df = candidates_df if candidates_df is not None and len(candidates_df) > 0 else None
        self.signals_df = signals_df if signals_df is not None and len(signals_df) > 0 else None
        self.min_score = min_score
        self.lc_file_name = lc_file
        self.workers = max(1, int(workers))
        self.online = online
        self.model_path = model_path
        self.batch_size = batch_size
        self.catalog_mask = catalog_mask
        self.catalog_dir = catalog_dir

    @property
    def moriarty_dir(self):
        """``moriarty`` or, with masked candidates, ``moriarty_<runs>`` (e.g. ``moriarty_1,2``)."""
        if self.candidates_df is None:
            return os.path.join(self.object_dir, 'moriarty')
        if 'run' in self.candidates_df:
            runs = ','.join(self.candidates_df['run'].astype(int).astype(str))
        else:
            numbers = self.candidates_df['number'] if 'number' in self.candidates_df else \
                range(1, len(self.candidates_df) + 1)
            runs = ','.join(str(int(n)) for n in numbers)
        return os.path.join(self.object_dir, f"moriarty_{runs}")

    def load(self):
        """The inputs of the search: light curve, ``lc_data.csv``, ``lc.csv`` (sectors) and ``params_star.csv``."""
        lc_df = pd.read_csv(os.path.join(self.object_dir, self.lc_file_name))
        lc_data = _read_csv(os.path.join(self.object_dir, 'lc_data.csv'))
        if lc_data is not None:
            lc_data = lc_data.loc[:, ~lc_data.columns.str.startswith('Unnamed')]
        lc_sectors = _read_csv(os.path.join(self.object_dir, 'lc.csv'))
        star_df = _read_csv(os.path.join(self.object_dir, 'params_star.csv'))
        return lc_df, lc_data, lc_sectors, star_df

    def score(self, time, flux):
        """
        Network scores of the light curve, per segment as the calibrated search cuts it, and the model used.

        Returns
        -------
        (list of numpy.ndarray, list of numpy.ndarray, str)
            Times and scores of each segment, and the model path.
        """
        from exoml.santo.single_transits import clean_light_curve, moriarty_model_path, predict_scores, segment_bounds
        model = moriarty_model_path(self.model_path)
        time, flux = clean_light_curve(time, flux)
        segments = [(time[a:b], flux[a:b]) for _, a, b in segment_bounds(time)]
        scores = predict_scores(segments, model, batch_size=self.batch_size)
        return [segment[0] for segment in segments], scores, model

    def search(self, time, flux, star, known_transits, lc_data, scores):
        """:func:`exoml.santo.single_transits.search_star` with the scores of :meth:`score`."""
        from exoml.santo.single_transits import search_star
        return search_star(time, flux, star=star, known_transits=known_transits, lc_data=lc_data,
                           min_score=self.min_score, workers=self.workers, object_id=self.object_id, scores=scores)

    def run(self):
        """
        Runs the search and writes ``events.csv``, ``scores.csv``, ``cards.csv`` and the report into
        :attr:`moriarty_dir` (replaced if it exists). The search itself may raise (no light curve, no model); the
        cards and the report never do.

        Returns
        -------
        pandas.DataFrame
            The events (``events.csv``).
        """
        moriarty_dir = self.moriarty_dir
        lc_df, lc_data, lc_sectors, star_df = self.load()
        time = lc_df['time'].to_numpy(dtype=float)
        flux = lc_df['flux'].to_numpy(dtype=float)
        star = star_parameters(star_df)
        if star is None:
            logging.warning("No stellar radius and mass in params_star.csv: the periods and planet radii are not "
                            "computed")
        known = known_transits_from_candidates(self.candidates_df) + run_transit_masks(self.object_dir, self.object_id)
        if self.catalog_mask:
            catalogue = catalog_known_transits(self.object_id, self.catalog_dir)
            if not catalogue:
                logging.info("No object of interest of the target in the catalogues of SHERLOCK (or they are not "
                             "downloaded): only the masked candidates and the masks of the run are known transits")
            known += catalogue
        for transit in known:
            logging.info(f"Masking {transit.name}: P={transit.period:.5f} d, T0={transit.epoch:.5f}, "
                         f"duration={transit.duration * 24:.2f} h")
        signals = known_transits_from_candidates(self.signals_df, name="SHERLOCK signal {number} (not masked)")
        signal_numbers = [int(n) for n in self.signals_df['number']] if self.signals_df is not None else []
        for transit in signals:
            logging.info(f"Naming the events at {transit.name}: P={transit.period:.5f} d, T0={transit.epoch:.5f}, "
                         f"duration={transit.duration * 24:.2f} h")
        logging.info(f"Scoring {len(time)} cadences of {self.lc_file_name} with the MORIARTY network")
        score_times, scores, model = self.score(time, flux)
        logging.info(f"Model {model}; {len(scores)} segments")
        events = self.search(time, flux, star, known, lc_data, scores)
        events['sherlock_signal'] = signal_of_events(events, signals, signal_numbers)
        if os.path.exists(moriarty_dir):
            shutil.rmtree(moriarty_dir)
        os.makedirs(moriarty_dir)
        events.to_csv(os.path.join(moriarty_dir, EVENTS_FILE), index=False)
        score_table = pd.DataFrame({'time': np.concatenate(score_times) if score_times else [],
                                    'score': np.concatenate([np.asarray(s, dtype=float)[:len(t)]
                                                             for t, s in zip(score_times, scores)])
                                    if scores else []})
        score_table.to_csv(os.path.join(moriarty_dir, SCORES_FILE), index=False)
        passed = int(events['candidate'].sum()) if len(events) else 0
        logging.info(f"{len(events)} events with network score >= {self.min_score}; {passed} pass every calibrated "
                     f"filter")
        for _, row in events.iterrows():
            failed = [c.replace('pass_', '') for c in ('pass_network',) + MANDATORY_PASS_COLUMNS if not row[c]]
            logging.info(f"Event t0={row['t0']:.4f} score={row['max_score']:.2f} S/N_red={row['snr_red']:.1f} "
                         f"status={row['status']} selection={row['selection']} "
                         f"fails: {', '.join(failed) if failed else 'none'}")
        coverage = rules_coverage(time, known)
        if coverage:
            logging.info("Fraction of the observed time where the a priori rules accept a new transit: " +
                         ", ".join(f"{d:g} h {100 * f:.0f}%" for d, f in coverage.items()))
        settings = {'lc_file': self.lc_file_name, 'min_score': self.min_score, 'model': model,
                    'online': self.online, 'workers': self.workers,
                    'known_transits': [t.name for t in known + signals], 'coverage': coverage}
        at_signal = events['sherlock_signal'].notna().to_numpy() if len(events) else np.zeros(0, dtype=bool)
        at_known = known_event_mask(events, known) | at_signal
        for _, row in events.loc[at_signal].iterrows():
            logging.info(f"Event t0={row['t0']:.4f} is a transit of SHERLOCK signal {int(row['sherlock_signal'])}")
        if at_known.any():
            logging.info(f"{int(at_known.sum())} events are at known transits or at transits of the SHERLOCK signals: "
                         f"listed apart in the report")
        tpfs_dir = os.path.join(self.object_dir, 'tpfs')
        pixels = {self.object_id: [tpfs_dir]} if os.path.isdir(tpfs_dir) else None
        from sherlockpipe.single_transits.report import write_moriarty_report
        write_moriarty_report(moriarty_dir, self.object_id, events[~at_known].reset_index(drop=True),
                              watson_frame(lc_df, lc_data, lc_sectors), star_df=star_df, score_table=score_table,
                              known_transits=known + signals, settings=settings, online=self.online, pixels=pixels,
                              known_events=events[at_known].reset_index(drop=True))
        return events
