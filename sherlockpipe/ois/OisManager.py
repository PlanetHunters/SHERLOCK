import io
import logging
import os
import tempfile
from pathlib import Path
import pandas as pd
import requests


class OisManager:
    """
    Handles the tois, kois and epic ois for the different missions. Updates them from the proper web services.
    """
    TOIS_CSV_URL = 'https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv'
    """Url to download the TOIs"""
    CTOIS_CSV_URL = 'https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv'
    """Url to download the CTOIs"""
    KOIS_LIST_URL = 'https://exofop.ipac.caltech.edu/kepler/targets.php?sort=num-pc&page1=1&ipp1=100000&koi1=&koi2='
    """Url to get the entire list of KOIs"""
    KIC_STAR_URL = 'https://exoplanetarchive.ipac.caltech.edu/cgi-bin/nstedAPI/nph-nstedAPI?table=keplerstellar&select=kepid,dist'
    """Url to download the KICs"""
    KOI_CSV_URL = 'https://exoplanetarchive.ipac.caltech.edu/cgi-bin/nstedAPI/nph-nstedAPI?table=cumulative'
    """Url to download the KOIs"""
    EPIC_CSV_URL = 'https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+epic_hostname,pl_name,' \
                   'disposition,pl_orbper,sy_dist,st_teff,st_logg,st_metratio,st_metratio,st_vsin,sy_kepmag,' \
                   'pl_trandep,pl_trandur,pl_rade,pl_eqt,pl_orbincl,ra,dec,pl_tranmid+from+k2pandc&format=csv'
    """Url to download the EPICs"""
    TOIS_CSV = 'tois.csv'
    """Final name of TOIs csv"""
    CTOIS_CSV = 'ctois.csv'
    """Final name of CTOIs csv"""
    KOIS_CSV = 'kois.csv'
    """Final name of KOIs csv"""
    EPIC_CSV = 'epic_ois.csv'
    """Final name of EPIC OIs csv"""
    KIC_STAR_CSV = 'kic_star.csv'
    """Final name of KICs csv"""
    ois = None
    """OIS DataFrame"""

    def __init__(self, cache_dir):
        """Initialize the OisManager.

        Parameters
        ----------
        cache_dir : str
            The parent directory for the OI cache (``.sherlockpipe/`` will be
            created inside it).
        """
        self.cache_dir = cache_dir
        home = self.cache_dir + "/.sherlockpipe/"
        if not os.path.exists(home):
            os.mkdir(home)
        self.tois_csv = home + self.TOIS_CSV
        self.ctois_csv = home + self.CTOIS_CSV
        self.kois_csv = home + self.KOIS_CSV
        self.epic_csv = home + self.EPIC_CSV
        self.kic_star_csv = home + self.KIC_STAR_CSV

    def load_ois(self):
        """
        Loads all the ois in an in-memory dataframe.

        :return: the ois dataframe
        """
        if not os.path.isfile(self.tois_csv) or not os.path.isfile(self.ctois_csv):
            print("TOIs files are not found. Downloading...")
            self.update_tic_csvs()
            print("TOIs files download is finished!")
        if not os.path.isfile(self.kois_csv):
            print("KOIs files are not found. Downloading...")
            self.update_kic_csvs()
            print("KOIs files download is finished!")
        if not os.path.isfile(self.epic_csv):
            print("EPIC IDs files are not found. Downloading...")
            self.update_epic_csvs()
            print("EPIC IDs files download is finished!")
        ois = None
        toi_data = None
        if os.path.exists(self.tois_csv):
            toi_data = pd.read_csv(self.tois_csv)
            ois = toi_data
        if os.path.exists(self.ctois_csv):
            ctoi_data = pd.read_csv(self.ctois_csv)
            ois = pd.concat([ois, ctoi_data]) if ois is not None else ctoi_data
        if os.path.exists(self.kois_csv):
            koi_data = pd.read_csv(self.kois_csv)
            ois = pd.concat([ois, koi_data]) if ois is not None else koi_data
        if os.path.exists(self.epic_csv):
            epic_data = pd.read_csv(self.epic_csv)
            ois = pd.concat([ois, epic_data]) if ois is not None else epic_data
        if toi_data is not None and "Sectors" in toi_data:
            toi_data["Sectors"] = toi_data["Sectors"].apply(self._parse_sectors)
        return ois

    @staticmethod
    def _parse_sectors(value):
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return []
        if isinstance(value, (list, tuple)):
            return [int(sector) for sector in value]
        return [int(sector) for sector in str(value).strip("()").split(",") if sector.strip()]

    @staticmethod
    def _download(url, columns):
        """
        Downloads a csv table and checks it before anything is written, because the services answer some failures with
        an error page.

        :param url: the url of the table
        :param columns: columns that the table must have
        :return: the content of the answer and its dataframe
        """
        request = requests.get(url)
        request.raise_for_status()
        data = pd.read_csv(io.BytesIO(request.content))
        missing = [column for column in columns if column not in data.columns]
        if missing or data.empty:
            raise ValueError(f"The answer of {url.split('?')[0]} is not the expected table (rows: {len(data)}, "
                             f"missing columns: {missing})")
        return request.content, data

    @staticmethod
    def _store(path, content):
        """Replaces the file in one step, so the previous one stays if anything fails."""
        descriptor, temporary = tempfile.mkstemp(suffix=".tmp", dir=os.path.dirname(path))
        try:
            with os.fdopen(descriptor, 'wb') as file:
                file.write(content)
            os.chmod(temporary, 0o644)
            os.replace(temporary, path)
        except BaseException:
            os.remove(temporary)
            raise

    def update_tic_csvs(self):
        """
        Reloads the TESS Objects of Interest.

        :return OisManager: the OisManager class to be used as a fluent API.
        """
        try:
            _, toi_data = self._download(self.TOIS_CSV_URL, ['TIC ID', 'TOI'])
            toi_data['TIC ID'] = 'TIC ' + toi_data['TIC ID'].astype(str)
            toi_data['TOI'] = 'TOI ' + toi_data['TOI'].astype(str)
            toi_data = toi_data.rename(columns={'TOI': 'OI', 'TIC ID': 'Object Id', 'TFOPWG Disposition': 'Disposition'})
            self._store(self.tois_csv, toi_data.to_csv(index=False).encode('utf-8'))
            _, ctoi_data = self._download(self.CTOIS_CSV_URL, ['TIC ID', 'CTOI'])
            ctoi_data['TIC ID'] = 'TIC ' + ctoi_data['TIC ID'].astype(str)
            ctoi_data['CTOI'] = 'CTOI ' + ctoi_data['CTOI'].astype(str)
            ctoi_data = ctoi_data.rename(columns={'CTOI': 'OI', 'TIC ID': 'Object Id', 'TFOPWG Disposition': 'Disposition',
                                     'Duration (hrs)': 'Duration (hours)', 'Duration (hrs) Err': 'Duration (hours) err',
                                     'Period (days) Err': 'Period (days) err', 'Radius (R_Earth)': 'Planet Radius (R_Earth)',
                                     'Depth mmag': 'Depth (mmag)', 'Depth mmag Err': 'Depth (mmag) err',
                                     'Depth ppm': 'Depth (ppm)', 'Depth ppm Err': 'Depth (ppm) err',
                                     'Insolation (Earth Flux)': 'Planet Insolation (Earth Flux)',
                                     'Equilibrium Temp (K)': 'Planet Equil Temp (K)'})
            self._store(self.ctois_csv, ctoi_data.to_csv(index=False).encode('utf-8'))
        except Exception:
            logging.exception("Some error happened when updating TIC csvs. The previous ones, if any, are kept.")
        return self

    def update_kic_csvs(self):
        """
        Reloads the Kepler Objects of Interest.

        :return OisManager: the OisManager class to be used as a fluent API.
        """
        try:
            _, koi_data = self._download(self.KOI_CSV_URL, ['kepid', 'kepoi_name'])
            kic_star_content, kic_star_data = self._download(self.KIC_STAR_URL, ['kepid', 'dist'])
            self._store(self.kic_star_csv, kic_star_content)
            koi_data['kepid'] = 'KIC ' + koi_data['kepid'].astype(str)
            koi_data['ra_str'] = koi_data['ra_str'].astype(str).replace("h", ":").replace("m", ":").replace("s", "")
            koi_data['dec_str'] = koi_data['dec_str'].astype(str).replace("d", ":").replace("m", ":").replace("s", "")
            koi_data['koi_time0bk'] = koi_data['koi_time0bk'].astype(float) + 2454833.0
            kic_star_data['dist'] = kic_star_data['dist'].astype(float)
            kic_star_data['kepid'] = 'KIC ' + kic_star_data['kepid'].astype(str)
            kic_star_data = kic_star_data[kic_star_data['dist'].notnull()]
            kic_star_data = kic_star_data.groupby(['kepid'])['dist'].mean()
            koi_data = pd.merge(koi_data, kic_star_data, on='kepid', how='left')
            koi_data = koi_data.rename(columns={'kepoi_name': 'OI', 'kepid': 'Object Id',
                                                'koi_disposition': 'Disposition', 'koi_duration': 'Duration (hours)',
                                                'koi_duration_err1': 'Duration (hours) err',
                                                'koi_period': 'Period (days)', 'koi_period_err1': 'Period (days) err',
                                                'koi_time0bk': 'Epoch (BJD)', 'koi_time0bk_err1': 'Epoch (BJD) err',
                                                'koi_depth': 'Depth (ppm)', 'koi_depth_err1': 'Depth (ppm) err',
                                                'koi_insol': 'Planet Insolation (Earth Flux)',
                                                'koi_insol_err1': 'Planet Insolation (Earth Flux) err',
                                                'koi_teq': 'Planet Equil Temp (K)',
                                                'koi_teq_err1': 'Planet Equil Temp (K) err',
                                                'ra_str': 'RA', 'dec_str': 'Dec',
                                                'koi_slogg': 'Stellar log(g) (cm/s^2)',
                                                'koi_slogg_err1': 'Stellar log(g) (cm/s^2) err',
                                                'koi_steff': 'Stellar Eff Temp (K)',
                                                'koi_steff_err1': 'Stellar Eff Temp (K) err',
                                                'koi_prad': 'Planet Radius (R_Earth)',
                                                'koi_kepmag': 'Kepler Mag',
                                                'dist': 'Stellar Distance (pc)'})
            self._store(self.kois_csv, koi_data.to_csv(index=False).encode('utf-8'))
        except Exception:
            logging.exception("Some error happened when updating KIC csvs. The previous ones, if any, are kept.")
        return self

    def update_epic_csvs(self):
        """
        Reloads the K2 Objects of Interest.

        :return OisManager: the OisManager class to be used as a fluent API.
        """
        try:
            _, epic_data = self._download(self.EPIC_CSV_URL, ['pl_name', 'disposition'])
            epic_data['pl_trandep'] = epic_data['pl_trandep'].astype(float) * 10000  # percent to ppm
            epic_data['ra'] = epic_data['ra'].astype(str).replace("h", ":").replace("m", ":").replace("s", "")
            epic_data['dec'] = epic_data['dec'].astype(str).replace("d", ":").replace("m", ":").replace("s", "")
            epic_data.loc[epic_data['disposition'] == "CANDIDATE", ['disposition']] = "PC"
            epic_data.loc[epic_data['disposition'] == "CONFIRMED", ['disposition']] = "CP"
            epic_data.loc[epic_data['disposition'] == "FALSE POSITIVE", ['disposition']] = "FP"
            epic_data = epic_data.rename(columns={'pl_name': 'OI', 'epic_hostname': 'Object Id',
                                                'disposition': 'Disposition', 'pl_trandur': 'Duration (hours)',
                                                'pl_orbper': 'Period (days)',
                                                'pl_tranmid': 'Epoch (BJD)',
                                                'pl_trandep': 'Depth (ppm)',
                                                'pl_eqt': 'Planet Equil Temp (K)',
                                                'ra': 'RA', 'dec': 'Dec',
                                                'st_logg': 'Stellar log(g) (cm/s^2)',
                                                'st_teff': 'Stellar Eff Temp (K)',
                                                'pl_rade': 'Planet Radius (R_Earth)',
                                                'sy_dist': 'Stellar Distance (pc)',
                                                'st_metratio': 'Stellar Metallicity'})
            self._store(self.epic_csv, epic_data.to_csv(index=False).encode('utf-8'))
        except Exception:
            logging.exception("Some error happened when updating EPIC csvs. The previous ones, if any, are kept.")
        return self
