import logging
import os
import sys

import pandas as pd

from sherlockpipe.single_transits.search import MoriartySearch


def object_id_of(object_dir, candidates):
    """The target name: ``Object Id`` of ``candidates.csv``, or the directory name (``TIC123_all`` -> ``TIC 123``)."""
    if candidates is not None and len(candidates) > 0 and 'Object Id' in candidates:
        return str(candidates.loc[0, 'Object Id'])
    dir_name = os.path.basename(object_dir.rstrip('/'))
    object_id = dir_name.split('_')[0].replace('TIC', 'TIC ').replace('KIC', 'KIC ').replace('EPIC', 'EPIC ')
    logging.info("No candidates in candidates.csv, using the directory name as object id: " + object_id)
    return object_id


def refine_from_fit(object_dir, candidates, numbers):
    """
    Replaces the period, epoch and duration (minutes) of each masked candidate by those of its Bayesian fit
    (``fit_[N]/main``) when it exists. A fit that cannot be read is logged and the search values are kept.
    """
    for index, number in zip(candidates.index, numbers):
        fit_results_dir = os.path.join(object_dir, f'fit_[{number}]', 'main')
        if not os.path.exists(fit_results_dir):
            continue
        try:
            import alexfitter
            from sherlockpipe.bayesian_fit.allesfitter_data_extractor import AllesfitterDataExtractor
            fit_results = pd.read_csv(os.path.join(fit_results_dir, 'results', 'ns_table.csv'))
            fit_derived_results = pd.read_csv(os.path.join(fit_results_dir, 'results', 'ns_derived_table.csv'))
            alles = alexfitter.allesclass(fit_results_dir)
            period, _, _ = AllesfitterDataExtractor.extract_period(0, fit_results, alles)
            t0, _, _ = AllesfitterDataExtractor.extract_epoch(0, fit_results, alles)
            duration, _, _ = AllesfitterDataExtractor.extract_duration(0, fit_derived_results)
            candidates.loc[index, ['period', 't0', 'duration']] = [period, t0, duration * 60]
            logging.info(f"Candidate {number}: ephemeris of the fit in {fit_results_dir}")
        except Exception:
            logging.exception(f"Candidate {number}: the fit in {fit_results_dir} could not be read; the search "
                              f"ephemeris is masked")
    return candidates


def configure_logging(log_file):
    """Logs to the standard output and to ``log_file`` (replaced)."""
    if os.path.exists(log_file):
        os.remove(log_file)
    if not isinstance(logging.root, logging.RootLogger):
        logging.root = logging.RootLogger(logging.INFO)
    formatter = logging.Formatter(fmt='%(asctime)s %(levelname)-8s %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    logger = logging.getLogger()
    while len(logger.handlers) > 0:
        logger.handlers.pop()
    logger.setLevel(logging.INFO)
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_file)):
        handler.setLevel(logging.INFO)
        handler.setFormatter(formatter)
        logger.addHandler(handler)


def run_moriarty(object_dir, mask_candidates=None, min_score=0.5, lc_file='lc_predetrends.csv', workers=1,
                 online=True, model_path=None, batch_size=1024, catalog_mask=True):
    """
    Runs the calibrated MORIARTY single-transit search on a SHERLOCK results directory.

    Parameters
    ----------
    object_dir : str or None
        Results directory of the target. Defaults to the current directory.
    mask_candidates : list of int, optional
        0-based rows of ``candidates.csv`` whose transits are masked as known (with the ephemeris of their fit,
        ``fit_[N]``, when it exists). The other rows are not masked: an event on one of their transits gets its signal
        number in the column ``sherlock_signal`` of ``events.csv`` and is listed with the known transits.
    min_score : float, optional
        Events whose network score is below it are not reported. Default 0.5.
    lc_file : str, optional
        Light curve of the results directory. Default ``lc_predetrends.csv``.
    workers : int, optional
        Processes for the characterization of the events. Default 1.
    online : bool, optional
        Whether the WATSON cards query the online services (TIC, TESScut, SkyBoT, ExoFOP). Default True.
    model_path : str, optional
        Fine-tuned SANTO model; by default ``EXOML_MORIARTY_MODEL`` or the copy downloaded to ``~/.exoml/models``.
    batch_size : int, optional
        Batch size of the network predictions. Default 1024.
    catalog_mask : bool, optional
        Whether the objects of interest of the target in SHERLOCK's TOI, CTOI, KOI and K2 catalogues are known
        transits too. Default True.

    Returns
    -------
    pandas.DataFrame
        The events of the search (``events.csv``).
    """
    object_dir = os.getcwd() if object_dir is None else object_dir
    candidates_file = os.path.join(object_dir, 'candidates.csv')
    candidates = pd.read_csv(candidates_file) if os.path.exists(candidates_file) else pd.DataFrame()
    object_id = object_id_of(object_dir, candidates)
    configure_logging(os.path.join(object_dir, 'moriarty.log'))
    logging.info("Starting the calibrated MORIARTY single-transit search")
    masked = None
    if mask_candidates:
        masked = candidates.iloc[list(mask_candidates)].copy()
        masked['number'] = [index + 1 for index in mask_candidates]
        masked = refine_from_fit(object_dir, masked, masked['number'].tolist())
        masked.reset_index(drop=True, inplace=True)
    # the other signals of the run are not masked: they only name the events that fall on their transits
    others = [index for index in range(len(candidates)) if index not in set(mask_candidates or [])]
    signals = None
    if others and {'period', 't0', 'duration'} <= set(candidates.columns):
        signals = candidates.iloc[others].copy()
        signals['number'] = [index + 1 for index in others]
        signals = refine_from_fit(object_dir, signals, signals['number'].tolist())
        signals.reset_index(drop=True, inplace=True)
    moriarty = MoriartySearch(object_dir, object_id, masked, min_score=min_score, lc_file=lc_file, workers=workers,
                              online=online, model_path=model_path, batch_size=batch_size, catalog_mask=catalog_mask,
                              signals_df=signals)
    return moriarty.run()
