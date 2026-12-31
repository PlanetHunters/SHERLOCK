import logging
import math
import multiprocessing
import pickle
import shutil
from typing import List

import pandas
import wotan
import matplotlib.pyplot as plt
import numpy as np
import os
import sys

from watson.watson import Watson

import transitleastsquares as tls

from lcbuilder.HarmonicSelector import HarmonicSelector
from lcbuilder.helper import LcbuilderHelper
from lcbuilder.lcbuilder_class import LcBuilder
from lcbuilder.curve_preparer.Flattener import Flattener
from lcbuilder.curve_preparer.Flattener import FlattenInput
from lcbuilder.objectinfo.MissionObjectInfo import MissionObjectInfo
from lcbuilder.objectinfo.InvalidNumberOfSectorsError import InvalidNumberOfSectorsError
from lcbuilder.objectinfo.preparer.mission_data_preparer import MissionDataPreparer
from sherlockpipe.ois.OisManager import OisManager
from lcbuilder.star.HabitabilityCalculator import HabitabilityCalculator

from sherlockpipe.search.phase_coverage.phase_coverage import PhaseCoverage
from sherlockpipe.search.sherlock_target import SherlockTarget
from sherlockpipe.search.transitresult import TransitResult
import multiprocessing
from multiprocessing import Pool
from scipy import stats

from sherlockpipe.update import Updater
from sherlockpipe.threads import one_blas_thread_per_worker


class Sherlock:
    """
    Main SHERLOCK PIPEline class to be used for loading input, setting up the running parameters and launch the
    analysis of the desired TESS, Kepler, K2 or csv objects light curves.
    """
    MASK_MODES = ['mask', 'subtract']
    RESULTS_DIR = './'
    VALID_DETREND_METHODS = ["biweight", "gp"]
    VALID_PERIODIC_DETREND_METHODS = ["biweight", "gp", "cosine", "cofiam"]
    NUM_CORES = multiprocessing.cpu_count() - 1
    OBJECT_ID_REGEX = "^(KIC|TIC|EPIC)[-_ ]([0-9]+)$"
    NUMBERS_REGEX = "[0-9]+$"
    transits_min_count = {}
    wl_min = {}
    wl_max = {}
    report = {}
    time_reports = {}
    ois = None
    run_ois = None
    config_step = 0
    use_ois = False

    def __init__(self, sherlock_targets: List[SherlockTarget], explore: bool = False, update_ois: bool = False,
                 update_force: bool = False, update_clean: bool = False, cache_dir: str = os.path.expanduser('~') + "/",
                 results_dir: str = None):
        """
        Initializes a Sherlock object, loading the OIs from the csvs, setting up the detrend and transit configurations,
        storing the provided object_infos list and initializing the builders to be used to prepare the light curves for
        the provided object_infos.

        :param bool update_ois: Flag to signal SHERLOCK for updating the TOIs, KOIs and EPICs
        :param List[SherlockTarget] sherlock_targets: a list of objects information to be analysed
        :param bool explore: whether to only run the prepare stage for all objects
        :param bool update_ois: whether ois files should be updated
        :param bool update_force: whether a complete update of metadata should be done
        :param bool update_clean: whether current metadata should be wiped-out before update
        :param str cache_dir: directory to store caches for sherlock.
        :param str results_dir: directory to store results
        """
        self.explore = explore
        self.cache_dir = cache_dir
        self.__setup_logging()
        self.ois_manager = OisManager(self.cache_dir)
        self.setup_files(update_ois, update_force, update_clean, results_dir)
        self.sherlock_targets = sherlock_targets
        self.habitability_calculator = HabitabilityCalculator()
        self.lcbuilder = LcBuilder()
        self.__fov_jobs = {}

    def setup_files(self, refresh_ois, refresh_force, refresh_clean, results_dir=None):
        """
        Loads the objects of interest data from the downloaded CSVs.

        :param refresh_ois: Flag update the TOIs, KOIs and EPICs
        :param results_dir: Stores the directory to be used for the execution.
        :return: the Sherlock object itself
        """
        self.results_dir = results_dir if results_dir is not None else self.RESULTS_DIR
        self.load_ois(refresh_ois, refresh_force, refresh_clean)
        return self

    def refresh_ois(self):
        """
        Downloads the TOIs, KOIs and EPIC OIs into csv files.

        :return: the Sherlock object itself
        """
        self.ois_manager.update_tic_csvs()
        self.ois_manager.update_kic_csvs()
        self.ois_manager.update_epic_csvs()
        return self

    def load_ois(self, refresh_ois, refresh_force, refresh_clean):
        """
        Loads the csv OIs files into memory

        :return: the Sherlock object itself
        """
        Updater(self.cache_dir).update(refresh_clean, refresh_ois, refresh_force)
        self.ois = self.ois_manager.load_ois()
        return self

    def filter_hj_ois(self):
        """
        Filters the in-memory OIs given some basic filters associated to hot jupiters properties. This method is added
        as an example

        :return: the Sherlock object itself
        """
        self.use_ois = True
        self.run_ois = self.ois[self.ois["Disposition"].notnull()]
        self.run_ois = self.run_ois[self.run_ois["Period (days)"].notnull()]
        self.run_ois = self.run_ois[self.run_ois["Planet Radius (R_Earth)"].notnull()]
        self.run_ois = self.run_ois[self.run_ois["Planet Insolation (Earth Flux)"].notnull()]
        self.run_ois = self.run_ois[self.run_ois["Depth (ppm)"].notnull()]
        self.run_ois = self.run_ois[(self.run_ois["Disposition"] == "KP") | (self.run_ois["Disposition"] == "CP")]
        self.run_ois = self.run_ois[self.run_ois["Period (days)"] < 10]
        self.run_ois = self.run_ois[self.run_ois["Planet Radius (R_Earth)"] > 5]
        self.run_ois = self.run_ois[self.run_ois["Planet Insolation (Earth Flux)"] > 4]
        self.run_ois.sort_values(by=['Object Id', 'OI'])
        return self

    def filter_multiplanet_ois(self):
        """
        Filters the in-memory OIs given some basic filters associated to multiplanet targets. This method is added
        as an example

        :return: the Sherlock object itself
        """
        self.use_ois = True
        self.run_ois = self.ois[self.ois["Disposition"].notnull()]
        self.run_ois = self.run_ois[self.run_ois["Period (days)"].notnull()]
        self.run_ois = self.run_ois[self.run_ois["Period (days)"] > 0]
        self.run_ois = self.run_ois[self.run_ois["Depth (ppm)"].notnull()]
        self.run_ois = self.run_ois[
            (self.run_ois["Disposition"] == "KP") | (self.run_ois["Disposition"] == "CP") | (self.run_ois["Disposition"] == "PC")]
        self.run_ois = self.run_ois[self.run_ois.duplicated(subset=['Object Id'], keep=False)]
        self.run_ois.sort_values(by=['Object Id', 'OI'])
        return self

    def filter_high_snr_long_period_ois(self):
        """
        Filters the in-memory OIs given some basic filters associated to big and long-period targets. This method is added
        as an example

        :return: the Sherlock object itself
        """
        self.use_ois = True
        self.run_ois = self.run_ois[self.run_ois["Disposition"].notnull()]
        self.run_ois = self.run_ois[self.run_ois["Period (days)"].notnull()]
        self.run_ois = self.run_ois[self.run_ois["Period (days)"] > 20]
        self.run_ois = self.run_ois[self.run_ois["Depth (ppm)"].notnull()]
        self.run_ois = self.run_ois[self.run_ois["Depth (ppm)"] > 7500]
        self.run_ois = self.run_ois[
            (self.run_ois["Disposition"] == "KP") | (self.run_ois["Disposition"] == "CP") | (self.run_ois["Disposition"] == "PC")]
        self.run_ois.sort_values(by=['Object Id', 'OI'])
        return self

    def filter_short_period_ois(self):
        """
        Filters the in-memory OIs given some basic filters associated to big and long-period targets. This method is added
        as an example

        :return: the Sherlock object itself
        """
        self.use_ois = True
        self.run_ois = self.ois[self.ois["Period (days)"].notnull()]
        self.run_ois = self.run_ois[self.run_ois["Period (days)"] < 10]
        self.run_ois = self.run_ois.loc[self.run_ois['OI'].str.startswith('TOI', na=False)]
        self.run_ois = self.run_ois[
            (self.run_ois["Disposition"] == "KP") | (self.run_ois["Disposition"] == "CP")]
        self.run_ois = self.run_ois[self.run_ois['Sectors'].apply(lambda x: len(str(x)) <= 2)]
        self.run_ois = self.run_ois.sort_values(by=['Object Id', 'OI'])
        self.run_ois = self.run_ois.drop_duplicates(['Object Id'], keep='first')
        self.run_ois = self.run_ois.sort_values(by=['TESS Mag'])
        return self

    def filter_ois(self, function):
        """Applies a function accepting the Sherlock objects of interests dataframe and stores the result into the
        Sherlock same ois dataframe.

        :param function: the function to be applied to filter the Sherlock OIs.
        :return: the Sherlock object itself
        """
        self.use_ois = True
        self.ois = function(self.ois)
        return self

    def limit_ois(self, offset=0, limit=0):
        """
        Limits the in-memory loaded OIs given an offset and a limit (like a pagination)

        :param offset: the position where the subset must start
        :param limit: maximum number of ois to be returned
        :return: the Sherlock object itself
        """
        if limit == 0:
            limit = len(self.run_ois.index)
        self.run_ois = self.run_ois[offset:limit]
        return self

    def run(self, all_targets_properties: dict = None):
        """
        Entrypoint of Sherlock which launches the main execution for all the input object_infos
        """
        if (self.sherlock_targets is None or len(self.sherlock_targets) == 0) and self.use_ois:
            self.sherlock_targets = []
            lcbuilder = LcBuilder()
            for object_id in self.run_ois["Object Id"].astype('string').unique():
                mission, _, _ = MissionDataPreparer.parse_object_id(object_id)
                cadences = [LcBuilder.DEFAULT_CADENCES_FOR_MISSION[mission]]
                authors = [lcbuilder.get_default_author(object_id, cadences[0])]
            self.sherlock_targets = self.sherlock_targets + [
                SherlockTarget(MissionObjectInfo('all', object_id, author=authors,
                                                 cadence=[LcBuilder.DEFAULT_CADENCES_FOR_MISSION[
                                                              MissionDataPreparer.parse_object_id(object_id)]]))
                ]
        for sherlock_target in self.sherlock_targets:
            if all_targets_properties is not None:
                for key, value in all_targets_properties.items():
                    if '.' in key:
                        keys = key.split('.')
                        object = getattr(sherlock_target, keys[0])
                        key = keys[1]
                        setattr(object, key, value)
                    else:
                        setattr(sherlock_target, key, value)
            self.__run_object(sherlock_target)

    def __write_target_info_report(self, object_dir, sherlock_id, sherlock_target, window_lengths):
        """
        Writes the target info report. It is a convenience for the user, so whatever goes wrong with it, even
        importing it, is logged and never stops the search.
        """
        try:
            from sherlockpipe.search.target_info_report import write_target_info_report
            write_target_info_report(object_dir, sherlock_id, sherlock_target, window_lengths)
        except (Exception, SystemExit):
            logging.exception("The target info report could not be written")

    def __write_search_report(self, object_dir, sherlock_id):
        """
        Writes the search report with the Runs done so far. It is a convenience for the user, so whatever goes wrong
        with it, even importing it, is logged and never stops the search.
        """
        try:
            from sherlockpipe.search.search_report import write_search_report
            write_search_report(object_dir, sherlock_id)
        except (Exception, SystemExit):
            logging.exception("The search report could not be written")

    def __fov_then_target_info_report(self, fov_job, object_dir, sherlock_id, sherlock_target, window_lengths):
        """
        Makes the field of view plots and then writes the target info report, which includes them. Both are a
        convenience for the user, so whatever goes wrong is logged and never stops anything.
        """
        try:
            if fov_job is not None:
                fov_job()
        except (Exception, SystemExit):
            logging.exception("The field of view plots could not be made")
        self.__write_target_info_report(object_dir, sherlock_id, sherlock_target, window_lengths)

    def __write_target_info_report_after_fov(self, object_dir, sherlock_id, sherlock_target, window_lengths):
        """
        Writes the target info report once the field of view plots exist. In a search both are made in a separate
        process while the signals are searched (the plots go one sector after the other, as ever: the archives
        refuse parallel requests), so the search does not wait for them. Returns that process, to be joined when the
        object is done, or None when everything was done here.
        """
        fov_job = self.__fov_jobs.pop(sherlock_id, None)
        if fov_job is not None and not self.explore and 'fork' in multiprocessing.get_all_start_methods():
            process = multiprocessing.get_context('fork').Process(
                target=self.__fov_then_target_info_report,
                args=(fov_job, object_dir, sherlock_id, sherlock_target, window_lengths))
            process.start()
            return process
        self.__fov_then_target_info_report(fov_job, object_dir, sherlock_id, sherlock_target, window_lengths)
        return None

    def __min_transits_count(self, lc_build, sherlock_target):
        return sherlock_target.min_transits_count \
                if sherlock_target.min_transits_count > 0 else lc_build.transits_min_count

    def __run_object(self, sherlock_target: SherlockTarget):
        """
        Performs the analysis for one object_info

        :param sherlock_target: The object to be analysed.
        """
        sherlock_id = sherlock_target.object_info.sherlock_id()
        mission_id = sherlock_target.object_info.mission_id()
        fov_process = None
        try:
            lc_build = self.__prepare(sherlock_target)
            object_dir = self.__init_object_dir(sherlock_id)
            if lc_build.lc_data is not None:
                lc_build.lc_data.to_csv(object_dir + "/lc_data.csv")
            self.__write_transit_masks(object_dir, sherlock_target.object_info, lc_build)
            time = lc_build.lc.time.value
            flux = lc_build.lc.flux.value
            flux_err = lc_build.lc.flux_err.value
            min_transits_count = self.__min_transits_count(lc_build, sherlock_target)
            period_grid, oversampling = LcbuilderHelper.calculate_period_grid(time, sherlock_target.period_min,
                                                                sherlock_target.period_max,
                                                                sherlock_target.oversampling,
                                                                lc_build.star_info,
                                                                min_transits_count)
            id_run = 1
            best_signal_score = 1
            self.report[sherlock_id] = []
            logging.info('================================================')
            logging.info('SEARCH RUNS with period grid: [%.2f - %.2f] and length %.0f', np.min(period_grid),
                         np.max(period_grid), len(period_grid))
            logging.info('================================================')
            object_dir = self.__init_object_dir(sherlock_target.object_info.sherlock_id())
            if sherlock_target.compute_phase_coverage:
                PhaseCoverage.compute_phase_coverage(object_dir, time, period_grid,
                                                     sherlock_target.cpu_cores)
            lcs, wl = self.__detrend(sherlock_target, time, flux, flux_err,
                                     lc_build.star_info)
            lcs = np.concatenate(([flux], lcs), axis=0)
            object_info = sherlock_target.object_info
            lc_df = pandas.DataFrame(columns=['time', 'flux', 'flux_err'])
            args = np.argwhere(~np.isnan(flux)).flatten()
            lc_df['time'] = time[args]
            lc_df['flux'] = flux[args]
            lc_df['flux_err'] = np.array(flux_err[args])
            lc_df.to_csv(object_dir + "/lc_predetrends.csv", index=False)
            i = 0
            for lc in lcs:
                lc_df = pandas.DataFrame(columns=['time', 'flux', 'flux_err'])
                args = np.argwhere(~np.isnan(lc)).flatten()
                lc_df['time'] = time[args]
                lc_df['flux'] = lc[args]
                lc_df['flux_err'] = np.array(flux_err[args])
                flux_err_mean = np.nanmean(lc_df['flux_err'])
                lc_df.loc[(lc_df['flux_err'] == 0) | np.isnan(lc_df['flux_err']), 'flux_err'] = flux_err_mean
                lc_df.to_csv(object_dir + "/lc_" + str(i) + ".csv", index=False)
                i = i + 1
            wl = np.concatenate(([0], wl), axis=0)
            fov_process = self.__write_target_info_report_after_fov(object_dir, sherlock_id, sherlock_target, wl)
            transits_stats_df = pandas.DataFrame(columns=['candidate', 't0', 'depth', 'depth_err'])
            if self.explore:
                candidates_df = pandas.DataFrame(columns=['curve', 'period', 'per_err', 'duration', 't0', 'depth',
                                                          'snr', 'sde', 'border_score', 'oi', 'rad_p', 'rp_rs',
                                                          'a', 'hz'])
                candidates_df.to_csv(object_dir + "candidates.csv", index=False)
            while not self.explore and best_signal_score == 1 and id_run <= sherlock_target.max_runs:
                self.__setup_object_logging(sherlock_id, False)
                object_report = {}
                logging.info("________________________________ run %s________________________________", id_run)
                transit_results, signal_selection = \
                    self.__analyse(sherlock_target, time, lcs, flux_err, lc_build.star_info, id_run,
                                   min_transits_count, lc_build.cadence, self.report[sherlock_id], wl,
                                   period_grid, lc_build.detrend_period)
                all_nan_results = len(np.argwhere(~np.isnan(signal_selection.transit_result.t0s)).flatten()) == 0
                if not all_nan_results:
                    for index in np.arange(len(signal_selection.transit_result.t0s)):
                        transits_stats_df = pandas.concat([transits_stats_df,
                                                      pandas.DataFrame([{'candidate': str(int(id_run - 1)),
                                                                     't0': signal_selection.transit_result.t0s[index],
                                                                     'depth': signal_selection.transit_result.depths[index],
                                                                     'depth_err': signal_selection.transit_result.depths_err[index]}])],
                                                     ignore_index=True)
                transits_stats_df = transits_stats_df.sort_values(by=['candidate', 't0'], ascending=True)
                transits_stats_df.to_csv(object_dir + "transits_stats.csv", index=False)
                best_signal_score = signal_selection.score
                object_report["Object Id"] = mission_id
                object_report["run"] = id_run
                object_report["score"] = best_signal_score
                object_report["curve"] = str(signal_selection.curve_index)
                object_report["snr"] = signal_selection.transit_result.snr
                object_report["sde"] = signal_selection.transit_result.sde
                object_report["fap"] = signal_selection.transit_result.fap
                object_report["border_score"] = signal_selection.transit_result.border_score
                object_report["harmonic"] = signal_selection.transit_result.harmonic
                object_report["period"] = signal_selection.transit_result.period
                object_report["per_err"] = signal_selection.transit_result.per_err
                object_report["duration"] = signal_selection.transit_result.duration * 60 * 24
                object_report["t0"] = signal_selection.transit_result.t0
                object_report["depth"] = signal_selection.transit_result.depth
                object_report["depth_err"] = signal_selection.transit_result.depth_err
                object_report["depth_sig"] = signal_selection.transit_result.depth / signal_selection.transit_result.depth_err
                if signal_selection.transit_result is not None and signal_selection.transit_result.results is not None\
                        and not all_nan_results:
                    object_report['rp_rs'] = signal_selection.transit_result.results.rp_rs
                    real_transit_args = np.argwhere(~np.isnan(signal_selection.transit_result
                                                              .results.transit_depths))
                    object_report["transits"] = np.array(signal_selection.transit_result
                                                         .results.transit_times)[real_transit_args.flatten()]
                    object_report["transits"] = ','.join(map(str, object_report["transits"]))
                else:
                    object_report['rp_rs'] = 0
                    object_report["transits"] = ""
                object_report["sectors"] = ','.join(map(str, lc_build.sectors)) \
                    if lc_build.sectors is not None and len(lc_build.sectors) > 0 else None
                object_report["oi"] = self.__find_matching_oi(sherlock_target.object_info, object_report["period"],
                                                              object_report['t0'])
                if best_signal_score == 1:
                    logging.info('New best signal is good enough to keep searching. Going to the next run.')
                    time, lcs = self.__apply_mask_from_transit_results(sherlock_target, time, lcs, transit_results,
                                                                        signal_selection.curve_index)
                    id_run += 1
                    if id_run > sherlock_target.max_runs:
                        logging.info("Max runs limit of %.0f is reached. Stopping.", sherlock_target.max_runs)
                else:
                    logging.info('New best signal does not look very promising. End')
                self.report[sherlock_id].append(object_report)
                self.__setup_object_report_logging(sherlock_id, True)
                logging.info("Listing most promising candidates for ID %s:", sherlock_id)
                logging.info("%-12s%-10s%-10s%-10s%-8s%-8s%-11s%-11s%-8s%-8s%-14s%-14s%-12s%-25s%-10s%-18s%-20s",
                             "Detrend no.", "Period", "Per_err", "Duration", "T0", "Depth", "Depth_err", "Depth_sig",
                             "SNR", "SDE", "Border_score", "Matching OI", "Harmonic",
                             "Planet radius (R_Earth)", "Rp/Rs", "Semi-major axis", "Habitability Zone")
                if sherlock_id in self.report:
                    candidates_df = pandas.DataFrame(columns=['curve', 'period', 'per_err', 'duration', 't0', 'depth',
                                                              'snr', 'sde', 'border_score', 'oi', 'rad_p', 'rp_rs',
                                                              'a', 'hz'])
                    i = 1
                    for report in self.report[sherlock_id]:
                        a, habitability_zone = self.habitability_calculator\
                            .calculate_hz_score(lc_build.star_info.teff, lc_build.star_info.mass,
                                                lc_build.star_info.lum, report["period"])
                        report['a'] = a
                        report['hz'] = habitability_zone
                        if lc_build.star_info.radius_assumed:
                            report['rad_p'] = np.nan
                        else:
                            report['rad_p'] = self.__calculate_planet_radius(lc_build.star_info, report["depth"])
                        logging.info("%-12s%-10.4f%-10.5f%-10.2f%-8.2f%-8.3f%-11.3f%-11.3f%-8.2f%-8.2f%-14.2f%-14s%-12s%-25.5f%-10.5f%-18.5f%-20s",
                                     report["curve"], report["period"], report["per_err"],
                                     report["duration"], report["t0"], report["depth"], report["depth_err"],
                                     report["depth_sig"], report["snr"], report["sde"],
                                     report["border_score"], report["oi"], report["harmonic"],
                                     report['rad_p'], report['rp_rs'], a, habitability_zone)
                        candidates_df = pandas.concat([candidates_df, pandas.DataFrame([report])], ignore_index=True)
                        i = i + 1
                    candidates_df.to_csv(object_dir + "candidates.csv", index=False)
                    self.__write_search_report(object_dir, sherlock_id)
        except InvalidNumberOfSectorsError:
            logging.exception("Invalid number of sectors exception")
            self.__remove_object_dir(sherlock_id)
        except Exception as e:
            logging.exception("Unexpected exception")
        finally:
            self.__fov_jobs.pop(sherlock_id, None)
            if fov_process is not None:
                fov_process.join()

    def noise(self, time, flux, signal_power):
        """
        Computes the signal-to-noise ratio from the periodogram and Welch power spectrum.

        Parameters
        ----------
        time : numpy.ndarray
            Time array (unused, retained for interface compatibility).
        flux : numpy.ndarray
            Flux measurements.
        signal_power : float
            The signal power to compare against.

        Returns
        -------
        float
            The SNR computed from the periodogram.
        """
        from scipy.signal import periodogram, welch
        f_p, psd_p = periodogram(flux)
        f_w, psd_w = welch(flux)
        power_p = np.trapz(psd_p, f_p)
        power_w = np.trapz(psd_w, f_w)
        snr_p = signal_power / power_p
        snr_w = signal_power / power_w
        return snr_p

    def __init_object_dir(self, object_id, clean_dir=False):
        dir = self.results_dir + str(object_id)
        dir = dir.replace(" ", "_")
        dir = dir if not self.explore else dir + '_explore'
        if clean_dir:
            self.__remove_object_dir(object_id)
        if not os.path.exists(dir):
            os.makedirs(dir)
        return dir + "/"

    def __remove_object_dir(self, object_id):
        dir = self.results_dir + str(object_id)
        dir = dir.replace(" ", "_")
        if os.path.exists(dir) and os.path.isdir(dir):
            shutil.rmtree(dir, ignore_errors=True)

    def __init_object_run_dir(self, object_id, run_no, clean_dir=False):
        dir = self.results_dir + str(object_id) + "/" + str(run_no)
        dir = dir.replace(" ", "_")
        if clean_dir and os.path.exists(dir) and os.path.isdir(dir):
            shutil.rmtree(dir, ignore_errors=True)
        if not os.path.exists(dir):
            os.makedirs(dir)
        return dir + "/"

    def __setup_logging(self):
        if not isinstance(logging.root, logging.RootLogger):
            logging.root = logging.RootLogger(logging.INFO)
        logging.captureWarnings(True)
        formatter = logging.Formatter(fmt='%(asctime)s %(levelname)-8s %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        logger = logging.getLogger()
        while len(logger.handlers) > 0:
            logger.handlers.pop()
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.INFO)
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    def __setup_object_logging(self, object_id, clean_dir=True):
        if not isinstance(logging.root, logging.RootLogger):
            logging.root = logging.RootLogger(logging.INFO)
        object_dir = self.__init_object_dir(object_id, clean_dir)
        logger = logging.getLogger()
        while len(logger.handlers) > 1:
            logger.handlers.pop()
        formatter = logging.Formatter()
        handler = logging.FileHandler(object_dir + str(object_id) + "_report.log")
        handler.setLevel(logging.INFO)
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        return object_dir

    def __setup_object_report_logging(self, object_id, clean=False):
        if not isinstance(logging.root, logging.RootLogger):
            logging.root = logging.RootLogger(logging.INFO)
        object_dir = self.__setup_object_logging(object_id, False)
        logger = logging.getLogger()
        logger.handlers.pop()
        formatter = logging.Formatter()
        file = object_dir + str(object_id) + "_candidates.log"
        if clean and os.path.exists(file):
            os.remove(file)
        handler = logging.FileHandler(file)
        handler.setLevel(logging.INFO)
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    def __prepare(self, sherlock_target):
        object_info = sherlock_target.object_info
        sherlock_id = object_info.sherlock_id()
        object_dir = self.__setup_object_logging(sherlock_id)
        logging.info('SHERLOCK (Searching for Hints of Exoplanets fRom Lightcurves Of spaCe-base seeKers)')
        logging.info('Version %s', sys.modules["sherlockpipe"].__version__)
        logging.info('MODE: %s', "ANALYSE" if not self.explore else "EXPLORE")
        logging.info('ID: %s', sherlock_id)
        if sherlock_target.source_properties_file is not None:
            logging.info("Storing properties file %s", sherlock_target.source_properties_file)
            shutil.copy(sherlock_target.source_properties_file, object_dir + "/properties.yaml")
        logging.info('================================================')
        logging.info('USER DEFINITIONS')
        logging.info('================================================')
        if sherlock_target.detrend_method == "gp":
            logging.info('Detrend method: Gaussian Process Matern 2/3')
        else:
            logging.info('Detrend method: Bi-Weight')
        logging.info('No of detrend models applied: %s', sherlock_target.detrends_number)
        logging.info('Period planet protected: %.1f', sherlock_target.period_protect)
        logging.info('Minimum Period (d): %.1f', sherlock_target.period_min)
        logging.info('Maximum Period (d): %.1f', sherlock_target.period_max)
        logging.info('Binning size (min): %.1f', sherlock_target.bin_minutes)
        if object_info.initial_mask is not None:
            logging.info('Mask: yes')
        else:
            logging.info('Mask: no')
        if object_info.initial_transit_mask is not None:
            logging.info('Transit Mask: yes')
        else:
            logging.info('Transit Mask: no')
        logging.info('Threshold limit for SNR: %.1f', sherlock_target.snr_min)
        logging.info('Threshold limit for SDE: %.1f', sherlock_target.sde_min)
        if object_info.outliers_sigma:
            logging.info('Sigma threshold for upper outliers clipping: %.1f', object_info.outliers_sigma)
        if object_info.lower_outliers_sigma:
            logging.info('Sigma threshold for lower outliers clipping: %.1f', object_info.lower_outliers_sigma)
        logging.info("Fit method: %s", sherlock_target.fit_method)
        if sherlock_target.oversampling is not None:
            logging.info('Oversampling: %.3f', sherlock_target.oversampling)
        if sherlock_target.duration_grid_step is not None:
            logging.info('Duration step: %.3f', sherlock_target.duration_grid_step)
        if sherlock_target.t0_fit_margin is not None:
            logging.info('T0 Fit Margin: %.3f', sherlock_target.t0_fit_margin)
        logging.info('Signal scoring algorithm: %s', sherlock_target.best_signal_algorithm)
        if sherlock_target.best_signal_algorithm == sherlock_target.VALID_SIGNAL_SELECTORS[2]:
            logging.info('Quorum algorithm vote strength: %.2f',
                         sherlock_target.signal_score_selectors[sherlock_target.VALID_SIGNAL_SELECTORS[2]].strength)
        elif sherlock_target.best_signal_algorithm == sherlock_target.VALID_SIGNAL_SELECTORS[5]:
            logging.info('Quorum algorithm vote strength: %.2f',
                         sherlock_target.signal_score_selectors[sherlock_target.VALID_SIGNAL_SELECTORS[5]].strength)
        mission, mission_prefix, object_num = self.lcbuilder.parse_object_info(object_info.mission_id())
        if object_info.reduce_simple_oscillations and \
                object_info.oscillation_max_period < object_info.oscillation_min_period:
            logging.info("Stellar oscillation period has been set to empty. Defaulting to 1/3 the minimum search period")
            object_info.oscillation_max_period = sherlock_target.period_min / 3
        # Listing everything the archives have for the target costs 10 to 35 s and is only information: it is what
        # an explore is for, and not worth the wait in a search.
        lc_build = self.lcbuilder.build(object_info, object_dir, cpus=sherlock_target.cpu_cores,
                                        log_available_data=self.explore)
        min_transits_count = self.__min_transits_count(lc_build, sherlock_target)
        logging.info('Minimum number of transits: %s', min_transits_count)
        lightcurve_timespan = lc_build.lc.time[len(lc_build.lc.time) - 1] - lc_build.lc.time[0]
        if sherlock_target.search_zone is not None and not (lc_build.star_info.mass_assumed or
                                                            lc_build.star_info.radius_assumed):
            logging.info("Selected search zone: %s. Minimum and maximum periods will be calculated.",
                         sherlock_target.search_zone)
            min_and_max_period = sherlock_target.search_zones_resolvers[
                sherlock_target.search_zone].calculate_period_range(lc_build.star_info)
            if min_and_max_period is None:
                logging.info("Selected search zone was %s but cannot be calculated. Defaulting to minimum and " +
                             "maximum input periods", sherlock_target.search_zone)
            else:
                logging.info("Selected search zone periods are [%.2f, %.2f] days", min_and_max_period[0],
                             min_and_max_period[1])
                if min_and_max_period[0] > lightcurve_timespan or min_and_max_period[1] > lightcurve_timespan:
                    logging.info("Selected search zone period values are greater than lightcurve dataset. " +
                                 "Defaulting to minimum and maximum input periods.")
                else:
                    sherlock_target.period_min = min_and_max_period[0]
                    sherlock_target.period_max = min_and_max_period[1]
        elif sherlock_target.search_zone is not None:
            logging.info("Selected search zone was %s but star catalog info was not found or wasn't complete. " +
                         "Defaulting to minimum and maximum input periods.", sherlock_target.search_zone)
        if lc_build.sectors is not None:
            sectors_count = len(lc_build.sectors)
            logging.info('================================================')
            logging.info('SECTORS/QUARTERS/CAMPAIGNS INFO')
            logging.info('================================================')
            logging.info('Sectors/Quarters/Campaigns : %s', lc_build.sectors)
            if sectors_count < sherlock_target.min_sectors or sectors_count > sherlock_target.max_sectors:
                raise InvalidNumberOfSectorsError("The object " + sherlock_id + " contains " + str(sectors_count) +
                                                  " sectors/quarters/campaigns and the min and max selected are [" +
                                                  str(sherlock_target.min_sectors) + ", " + str(
                    sherlock_target.max_sectors) + "].")
        logging.info('================================================')
        logging.info("Detrend Window length / Kernel size")
        logging.info('================================================')
        if sherlock_target.detrend_l_min is not None and sherlock_target.detrend_l_max is not None:
            logging.info("Using user input WL / KS")
            self.wl_min[sherlock_id] = sherlock_target.detrend_l_min
            self.wl_max[sherlock_id] = sherlock_target.detrend_l_max
        else:
            logging.info("Using transit duration based WL or fixed KS")
            min_transit_duration = wotan.t14(R_s=lc_build.star_info.radius, M_s=lc_build.star_info.mass,
                                             P=sherlock_target.period_min, small_planet=True)
            max_transit_duration = wotan.t14(R_s=lc_build.star_info.radius, M_s=lc_build.star_info.mass,
                                             P=sherlock_target.period_max, small_planet=False)
            self.wl_min[sherlock_id] = 4 * min_transit_duration
            self.wl_max[sherlock_id] = 8 * max_transit_duration
        logging.info("wl/ks_min: %.2f", self.wl_min[sherlock_id])
        logging.info("wl/ks_max: %.2f", self.wl_max[sherlock_id])
        logging.info('================================================')
        if not sherlock_target.period_min:
            sherlock_target.period_min = lc_build.detrend_period * 4
            logging.info("Setting Min Period to %.3f due to auto_detrend period", sherlock_target.period_min)
        if lc_build.sectors is not None:
            logging.info("======================================")
            logging.info("Field Of View Plots")
            logging.info("======================================")
            fov_dir = object_dir + "/fov"
            fov_sectors = lc_build.sectors if isinstance(lc_build.sectors, (list, np.ndarray)) \
                else list(lc_build.sectors)

            def fov_job(fov_dir=fov_dir, mission=mission, object_num=object_num, cadence=lc_build.cadence,
                        ra=lc_build.star_info.ra, dec=lc_build.star_info.dec, sectors=fov_sectors,
                        apertures=lc_build.tpf_apertures):
                Watson.vetting_field_of_view(fov_dir, mission, object_num, cadence, ra, dec, sectors, None, apertures)
            if self.explore:
                fov_job()
            else:
                # Nothing is searched in explore mode, so there is nothing to overlap with. In a search the field
                # of view is made while the signals are being looked for.
                self.__fov_jobs[sherlock_id] = fov_job
        if sherlock_target.ois_mask and self.ois is not None:
            logging.info("Masking OIS")
            target_ois = self.ois[self.ois["Object Id"] == object_info.mission_id()]
            target_ois = target_ois[target_ois["OI"].notnull()]
            transits_dict = Sherlock.ois_transit_masks(target_ois, mission)
            lc_build.lc = LcbuilderHelper.mask_transits_dict(lc_build.lc, transits_dict)
            lc_build.ois_transit_masks = transits_dict
        return lc_build

    @staticmethod
    def __write_transit_masks(object_dir, object_info, lc_build):
        """
        Writes ``transit_masks.csv``: the transits removed from the light curve before the search (the user's
        ``INITIAL_TRANSIT_MASK`` and the objects of interest of ``INITIAL_OIS_MASK``), with columns ``source``,
        ``name``, ``P`` (d), ``T0`` and ``D`` (min). MORIARTY reads it to name an event at one of them a known transit.
        Never raises: a run must not stop for it.
        """
        try:
            rows = [{'source': 'INITIAL_TRANSIT_MASK', 'name': f"user mask {number}", 'P': mask['P'],
                     'T0': mask['T0'], 'D': mask['D']}
                    for number, mask in enumerate(object_info.initial_transit_mask or [], start=1)]
            rows += [{'source': 'INITIAL_OIS_MASK', 'name': mask['name'], 'P': mask['P'], 'T0': mask['T0'],
                      'D': mask['D']} for mask in getattr(lc_build, 'ois_transit_masks', None) or []]
            path = os.path.join(object_dir, "transit_masks.csv")
            if not rows:
                if os.path.exists(path):
                    os.remove(path)
                return
            temporary = path + ".tmp"
            pandas.DataFrame(rows, columns=['source', 'name', 'P', 'T0', 'D']).to_csv(temporary, index=False)
            os.replace(temporary, path)
        except Exception:
            logging.exception("transit_masks.csv could not be written")

    def __analyse(self, sherlock_target, time, lcs, flux_err, star_info, id_run, transits_min_count, cadence, report,
                  wl, period_grid, detrend_source_period):
        logging.info('=================================')
        logging.info('SEARCH OF SIGNALS - Run %s', id_run)
        logging.info('=================================')
        transit_results = self.__identify_signals(sherlock_target, time, lcs, flux_err, star_info, transits_min_count,
                                                  wl, id_run, cadence, report, period_grid, detrend_source_period)
        run_dir = self.__init_object_dir(star_info.object_id) + '/' + str(id_run) + '/'
        signal_selection = sherlock_target.signal_score_selectors[sherlock_target.best_signal_algorithm]\
            .select(id_run, sherlock_target, star_info, transits_min_count, time, lcs, transit_results, wl, cadence)
        _, selected_label = self.__run_sheet_name(id_run, signal_selection.curve_index, wl,
                                                    sherlock_target.detrend_method, star_info.object_id)
        self.__save_run_sheet(star_info.object_id, run_dir, 'Run_' + str(id_run) + '_SELECTED_' +
                              str(signal_selection.curve_index) + '_' + str(star_info.object_id) + '.png', id_run, time,
                              lcs[signal_selection.curve_index], flux_err, signal_selection.transit_result, cadence,
                              'SELECTED (' + selected_label + ')', sherlock_target)
        if sherlock_target.pickle_mode == 'all':
            with open(run_dir + 'search_results.pickle', 'wb') as search_results_file:
                pickle.dump(transit_results, search_results_file, protocol=pickle.HIGHEST_PROTOCOL)
        elif sherlock_target.pickle_mode == 'selected':
            with open(run_dir + 'search_results.pickle', 'wb') as search_results_file:
                pickle.dump(transit_results[signal_selection.curve_index], search_results_file,
                            protocol=pickle.HIGHEST_PROTOCOL)
        logging.info(signal_selection.get_message())
        return transit_results, signal_selection

    @staticmethod
    def __run_sheet_name(id_run, curve_index, wl, detrend_method, object_id):
        """File name and label of the run sheet of a curve: 0 is the PDCSAP flux, the rest are the detrends."""
        if curve_index == 0:
            return 'Run_' + str(id_run) + '_PDCSAP-FLUX_' + str(object_id) + '.png', 'PDCSAP flux'
        short, long = ('ks', 'ker_size') if detrend_method == 'gp' else ('ws', 'win_size')
        return ('Run_' + str(id_run) + '_' + short + '=' + str(format(wl[curve_index], '.4f')) + '_' + str(object_id)
                + '.png', long + ' ' + str(format(wl[curve_index], '.4f')))

    def __save_run_sheet(self, object_id, plot_dir, file, id_run, time, flux, flux_err, transit_result, cadence,
                         curve_label, sherlock_target):
        """
        Writes the run sheet of a curve. It is a convenience for the user, so whatever goes wrong with it, even
        importing it, is logged and never stops the search.
        """
        try:
            from sherlockpipe.plot.run_sheet import save_run_sheet
            save_run_sheet(object_id, plot_dir, file, time, flux, flux_err, transit_result, cadence, id_run,
                           curve_label, sherlock_target.use_harmonics_spectra, sherlock_target.snr_min,
                           sherlock_target.sde_min)
        except (Exception, SystemExit):
            logging.exception("The run sheet could not be written")

    def __detrend(self, sherlock_target, time, lc, flux_err, star_info):
        wl_min = self.wl_min[star_info.object_id]
        wl_max = self.wl_max[star_info.object_id]
        bins = len(time) * 2 / sherlock_target.bin_minutes
        bin_means, bin_edges, binnumber = stats.binned_statistic(time, lc, statistic='mean', bins=bins)
        logging.info('=================================')
        logging.info('MODELS IN THE DETRENDING')
        logging.info('=================================')
        logging.info("%-25s%-17s%-15s%-11s%-15s", "light_curve", "Detrend_method", "win/ker_size", "RMS (ppm)",
                     "RMS_10min (ppm)")
        logging.info("%-25s%-17s%-15s%-11.2f%-15.2f", "PDCSAP_FLUX", "---", "---", np.std(lc) * 1e6,
                     np.std(bin_means[~np.isnan(bin_means)]) * 1e6)
        # all the window lengths that we apply (np.arange could return one more because of the rounding)
        wl = np.linspace(wl_min, wl_max, sherlock_target.detrends_number, endpoint=False)
        final_lcs = np.zeros((len(wl), len(lc)))
        flatten_inputs = []
        flattener = Flattener()
        if sherlock_target.detrend_cores > 1:
            for i in range(0, len(wl)):
                flatten_inputs.append(FlattenInput(time, lc, wl[i], sherlock_target.bin_minutes))
            if sherlock_target.detrend_method == 'gp':
                flatten_results = self.run_multiprocessing(sherlock_target.cpu_cores, flattener.flatten_gp, flatten_inputs)
            else:
                flatten_results = self.run_multiprocessing(sherlock_target.cpu_cores, flattener.flatten_bw, flatten_inputs)
        else:
            flatten_results = []
            for i in range(0, len(wl)):
                if sherlock_target.detrend_method == 'gp':
                    flatten_results.append(flattener.flatten_gp(FlattenInput(time, lc, wl[i], sherlock_target.bin_minutes)))
                else:
                    flatten_results.append(flattener.flatten_bw(FlattenInput(time, lc, wl[i], sherlock_target.bin_minutes)))
        i = 0
        # Plot entire curve detrends
        for flatten_lc_detrended, lc_trend, bin_centers, bin_means, flatten_wl in flatten_results:
            final_lcs[i] = flatten_lc_detrended
            logging.info("%-25s%-17s%-15.4f%-11.2f%-15.2f", 'flatten_lc & trend_lc ' + str(i),
                         sherlock_target.detrend_method,
                         flatten_wl, np.std(flatten_lc_detrended) * 1e6, np.std(bin_means[~np.isnan(bin_means)]) * 1e6)
            i = i + 1
        # The figure holds every detrend, so it is drawn once, not once per detrend
        if len(flatten_results) > 0:
            self.__plot_detrends(star_info.object_id, sherlock_target.detrends_number,
                                 sherlock_target.detrend_method, wl, time, lc, flatten_results, 0, len(time) - 1,
                                 'Detrends_' + str(star_info.object_id) + '.png')
        # Plot tokenized curve detrends
        dif = time[1:] - time[:-1]
        jumps = np.where(dif > 3)[0]
        jumps = np.append(jumps, len(time))
        previous_jump_index = 0
        for jumpIndex in jumps:
            self.__plot_detrends(star_info.object_id, sherlock_target.detrends_number, sherlock_target.detrend_method,
                                 wl, time, lc, flatten_results, previous_jump_index, jumpIndex)
            previous_jump_index = jumpIndex
        return final_lcs, wl

    def __plot_detrends(self, object_id, detrends_number, detrend_method, window_lengths, time, original_lc,
                        flatten_results, low_index, high_index, filename=None):
        plot_dir = self.__init_object_dir(object_id) + "/detrends/"
        if not os.path.exists(plot_dir):
            os.mkdir(plot_dir)
        figsize = (12, 4 * detrends_number)  # x,y
        rows = detrends_number
        cols = 1
        min_original = np.min(original_lc[low_index:high_index])
        shift = 2 * (1.0 - (np.min(original_lc)))  # shift in the between the raw and detrended data
        fig, axs = plt.subplots(rows, cols, figsize=figsize, constrained_layout=True)
        if detrends_number > 1:
            axs = self.__trim_axs(axs, len(window_lengths))
        plot_axs = axs
        i = 0
        time_partial = time[low_index:high_index]
        original_lc_partial = original_lc[low_index:high_index]
        for flatten_lc_detrended, lc_trend, bin_centers, bin_means, flatten_wl in flatten_results:
            lc_trend_partial = lc_trend[low_index:high_index]
            dist = 1.3 * ((1 - min_original) + (np.max(flatten_lc_detrended) - 1))
            if detrends_number > 1:
                plot_axs = axs[i]
            if detrend_method == 'gp':
                plot_axs.set_title('ks=%s' % str(np.around(flatten_wl, decimals=4)))
            else:
                plot_axs.set_title('ws=%s d' % str(np.around(flatten_wl, decimals=4)))
            plot_axs.scatter(time_partial[1:], original_lc_partial[1:], color='black', s=1, alpha=0.25, rasterized=True)
            plot_axs.plot(time_partial[1:], lc_trend_partial[1:], linewidth=2, color='firebrick', alpha=1.)
            plot_axs.scatter(time_partial[1:], flatten_lc_detrended[low_index:high_index][1:] - dist, color='black', s=1, alpha=0.75, rasterized=True)
            plot_axs.set_ylabel("Flux norm.")
            plot_axs.set_xlabel("Time (d)")
            i = i + 1
        filename = filename if filename is not None else 'Detrends_' + str(object_id) + '_time_' + \
                                                         str(time_partial[1]) + '_' + str(time_partial[-1]) + '.png'
        plt.savefig(plot_dir + filename, dpi=200)
        fig.clf()
        plt.close(fig)

    def __identify_signals(self, sherlock_target, time, lcs, flux_err, star_info, transits_min_count, wl, id_run,
                           cadence, report, period_grid, detrend_source_period):
        object_info = sherlock_target.object_info
        detrend_logging_customs = 'ker_size' if sherlock_target.detrend_method == 'gp' else "win_size"
        logging.info("%-12s%-12s%-10s%-8s%-18s%-12s%-12s%-14s%-14s%-12s%-12s%-16s%-14s%-12s%-25s%-10s%-18s%-20s",
                     detrend_logging_customs, "Period", "Per_err", "N.Tran", "Mean Depth (ppt)", 'Depth_err',
                     'Depth_sig', "T. dur (min)", "T0", "SNR", "SDE", "Border_score", "Matching OI", "Harmonic",
                     "Planet radius (R_Earth)", "Rp/Rs", "Semi-major axis", "Habitability Zone")
        transit_results = {}
        plot_dir = self.__init_object_run_dir(star_info.object_id, id_run)
        if not sherlock_target.ignore_original:
            transit_result = self.__adjust_transit(sherlock_target, time, lcs[0], star_info, transits_min_count,
                                                   transit_results, report, cadence, period_grid, detrend_source_period)
            r_planet = self.__calculate_planet_radius(star_info, transit_result.depth)
            rp_rs = transit_result.results.rp_rs
            a, habitability_zone = self.habitability_calculator \
                .calculate_hz_score(star_info.teff, star_info.mass, star_info.lum, transit_result.period)
            oi = self.__find_matching_oi(object_info, transit_result.period, transit_result.t0)
            logging.info('%-12s%-12.5f%-10.6f%-8s%-18.3f%-12.3f%-12.3f%-14.1f%-14.4f%-12.3f%-12.3f%-16.2f%-14s%-12s%-25.5f%-10.5f%-18.5f%-20s',
                         "PDCSAP_FLUX", transit_result.period,
                         transit_result.per_err, transit_result.count, transit_result.depth, transit_result.depth_err,
                         transit_result.depth / transit_result.depth_err,
                         transit_result.duration * 24 * 60, transit_result.t0, transit_result.snr, transit_result.sde,
                         transit_result.border_score, oi, transit_result.harmonic, r_planet, rp_rs, a,
                         habitability_zone)
            file, label = self.__run_sheet_name(id_run, 0, wl, sherlock_target.detrend_method, star_info.object_id)
            self.__save_run_sheet(star_info.object_id, plot_dir, file, id_run, time, lcs[0], flux_err, transit_result,
                                  cadence, label, sherlock_target)
        else:
            transit_result = TransitResult(None, None, 0, 0, 0, 0, [], [], 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, [])
        transit_results[0] = transit_result
        for i in range(1, len(wl)):
            transit_result = self.__adjust_transit(sherlock_target, time, lcs[i], star_info, transits_min_count,
                                                   transit_results, report, cadence, period_grid, detrend_source_period)
            transit_results[i] = transit_result
            r_planet = self.__calculate_planet_radius(star_info, transit_result.depth)
            rp_rs = transit_result.results.rp_rs
            a, habitability_zone = self.habitability_calculator \
                .calculate_hz_score(star_info.teff, star_info.mass, star_info.lum, transit_result.period)
            oi = self.__find_matching_oi(object_info, transit_result.period, transit_result.t0)
            logging.info('%-12.4f%-12.5f%-10.6f%-8s%-18.3f%-12.3f%-12.3f%-14.1f%-14.4f%-12.3f%-12.3f%-16.2f%-14s%-12s%-25.5f%-10.5f%-18.5f%-20s',
                         wl[i], transit_result.period,
                     transit_result.per_err, transit_result.count, transit_result.depth, transit_result.depth_err,
                         transit_result.depth / transit_result.depth_err,
                     transit_result.duration * 24 * 60, transit_result.t0, transit_result.snr, transit_result.sde,
                         transit_result.border_score, oi, transit_result.harmonic, r_planet, rp_rs, a,
                     habitability_zone)
            file, label = self.__run_sheet_name(id_run, i, wl, sherlock_target.detrend_method, star_info.object_id)
            self.__save_run_sheet(star_info.object_id, plot_dir, file, id_run, time, lcs[i], flux_err, transit_result,
                                  cadence, label, sherlock_target)
        return transit_results

    @staticmethod
    def ois_transit_masks(target_ois, mission):
        """
        Transit masks (``P`` in days, ``T0`` in the mission time, ``D`` in minutes: twice the transit duration) of the
        objects of interest of a target for ``INITIAL_OIS_MASK``. The epoch is read from ``Epoch (BJD)`` (TOIs, KOIs,
        K2) or ``Transit Epoch (BJD)`` (CTOIs) and moved to the time of the mission (BTJD for TESS, BKJD for Kepler and
        K2). Objects without a finite period, epoch or duration, or whose epoch is not a time of the mission (a typo in
        the catalogue), are skipped and logged.

        :param pandas.DataFrame target_ois: rows of the objects of interest of the target
        :param str mission: the lcbuilder mission of the target
        :return list: one dict per masked object, with its ``name`` (the ``OI`` column)
        """
        def first_finite(row, columns):
            for column in columns:
                value = pandas.to_numeric(row.get(column, np.nan), errors='coerce')
                if np.isfinite(value):
                    return float(value)
            return np.nan
        masks = []
        for _, oi_row in target_ois.iterrows():
            epoch = first_finite(oi_row, ('Epoch (BJD)', 'Transit Epoch (BJD)'))
            period = first_finite(oi_row, ('Period (days)',))
            duration = first_finite(oi_row, ('Duration (hours)',))
            if not (np.isfinite(epoch) and np.isfinite(period) and period > 0 and np.isfinite(duration)
                    and duration > 0):
                logging.info("OI %s not masked: no finite epoch, period and duration", oi_row.get('OI'))
                continue
            epoch = LcbuilderHelper.correct_epoch(mission, epoch)
            if not -1e4 < epoch < 1e5:
                logging.warning("OI %s not masked: its epoch is not a time of the mission", oi_row.get('OI'))
                continue
            masks.append({'P': period, 'T0': epoch, 'D': duration * 60 * 2, 'name': str(oi_row.get('OI'))})
        return masks

    def __find_matching_oi(self, object_info, period, epoch):
        oi = ""
        if self.ois is not None:
            mission, mission_id, target_id = LcBuilder().parse_object_info(object_info.mission_id())
            corrected_epoch = LcbuilderHelper.normalize_mission_epoch(mission, epoch)
            existing_period_in_object = self.ois[(self.ois["Object Id"] == object_info.mission_id())]
            for index, row in existing_period_in_object.iterrows():
                oi_period = row["Period (days)"]
                # CTOIs have their epoch in its own column
                oi_epoch = row['Epoch (BJD)'] if pandas.notna(row['Epoch (BJD)']) else row.get('Transit Epoch (BJD)', np.nan)
                # signed distance to the closest transit of the OI, between -P/2 and P/2
                phase = (corrected_epoch - oi_epoch + oi_period / 2) % oi_period - oi_period / 2
                if HarmonicSelector.is_harmonic(0, phase, period, oi_period):
                    oi = row["OI"]
                    break
        return oi

    def __adjust_transit(self, sherlock_target, time, lc, star_info, transits_min_count, run_results, report, cadence,
                         period_grid, detrend_source_period):
        if sherlock_target.fit_method in sherlock_target.searchers:
            searcher = sherlock_target.searchers[sherlock_target.fit_method]
        else:
            searcher = sherlock_target.searchers['default']
        return searcher.search(sherlock_target, time, lc, star_info, transits_min_count, run_results, report, cadence,
                        period_grid, detrend_source_period)

    def __calculate_planet_radius(self, star_info, depth):
        rp = np.nan
        try:
            rp = star_info.radius * math.sqrt(depth / 1000) / 0.0091577
        except ValueError as e:
            logging.error("Planet radius could not be calculated: depth=%s, star_radius=%s", depth, star_info.radius)
            logging.exception("Planet radius could not be calculated")
            print(e)
        return rp

    def __trim_axs(self, axs, N):
        [axis.remove() for axis in axs.flat[N:]]
        return axs.flat[:N]

    def __apply_mask_from_transit_results(self, sherlock_target, time, lcs, transit_results, best_signal_index):
        intransit = tls.transit_mask(time, transit_results[best_signal_index].period,
                                     2 * transit_results[best_signal_index].duration, transit_results[best_signal_index].t0)
        if sherlock_target.mask_mode == 'subtract':
            model_flux, model_flux_edges, model_flux_binnumber = stats.binned_statistic(
                transit_results[best_signal_index].results.model_lightcurve_time,
                transit_results[best_signal_index].results.model_lightcurve_model, statistic='mean', bins=len(intransit))
            for flux in lcs:
                flux[intransit] = flux[intransit] + np.full(len(flux[intransit]), 1) - model_flux[intransit]
                flux[intransit] = np.full(len(flux[intransit]), 1)
            clean_time = time
            clean_lcs = lcs
        else:
            clean_lcs = []
            for key, flux in enumerate(lcs):
                flux[intransit] = np.nan
                clean_time = time
                clean_lcs.append(flux)
        return clean_time, np.array(clean_lcs)

    def run_multiprocessing(self, n_processors, func, func_input):
        """
        Helper to execute a function over a list of inputs using a multiprocessing pool.

        Parameters
        ----------
        n_processors : int
            Number of worker processes.
        func : callable
            The function to map over inputs.
        func_input : list
            List of inputs for the function.

        Returns
        -------
        list
            Results of ``func`` applied to each input element.
        """
        with Pool(processes=n_processors, initializer=one_blas_thread_per_worker) as pool:
            return pool.map(func, func_input)

    class KoiInput:
        """
        Input container for a Kepler Object of Interest (KOI) to be processed by SHERLOCK.
        """
        def __init__(self, star_id, kic_id):
            """
            Parameters
            ----------
            star_id : str
                The star identifier.
            kic_id : str
                The Kepler Input Catalog identifier.
            """
            self.star_id = star_id
            self.kic_id = kic_id
