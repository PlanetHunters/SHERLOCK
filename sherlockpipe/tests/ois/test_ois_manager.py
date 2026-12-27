"""The catalogs in the cache survive a failure of the service that they come from."""
import os

import pandas as pd
import pytest
import requests

from sherlockpipe.ois.OisManager import OisManager

TABLES = {
    OisManager.TOIS_CSV_URL: "TIC ID,TOI,TFOPWG Disposition,Sectors\n25155310,114.01,CP,\"1,2\"\n",
    OisManager.CTOIS_CSV_URL: "TIC ID,CTOI,Depth ppm\n25155310,25155310.01,7000\n",
    OisManager.KOI_CSV_URL: "kepid,kepoi_name,koi_disposition,koi_time0bk,ra_str,dec_str\n757450,K00889.01,CONFIRMED,1.0,1,2\n",
    OisManager.KIC_STAR_URL: "kepid,dist\n757450,800.0\n",
    OisManager.EPIC_CSV_URL: "epic_hostname,pl_name,disposition,pl_trandep,ra,dec\nEPIC 1,K2-1 b,CONFIRMED,0.001,1,2\n",
}
ERROR_PAGE = "<html>\n<body>\nThe service failed, please try again later\n</body>\n</html>\n"
UPDATES = [("update_tic_csvs", OisManager.TOIS_CSV_URL, "tois_csv"),
           ("update_tic_csvs", OisManager.CTOIS_CSV_URL, "ctois_csv"),
           ("update_kic_csvs", OisManager.KOI_CSV_URL, "kois_csv"),
           ("update_kic_csvs", OisManager.KIC_STAR_URL, "kic_star_csv"),
           ("update_epic_csvs", OisManager.EPIC_CSV_URL, "epic_csv")]


@pytest.fixture
def service(monkeypatch):
    """The answers of the services by url: (status, text), or an exception to raise."""
    answers = {url: (200, text) for url, text in TABLES.items()}

    def get(url, *args, **kwargs):
        answer = answers[url]
        if isinstance(answer, Exception):
            raise answer
        response = requests.Response()
        response.status_code, response._content = answer[0], answer[1].encode()
        return response

    monkeypatch.setattr(requests, "get", get)
    return answers


def test_the_catalogs_are_downloaded_and_loaded(service, tmp_path):
    ois = OisManager(str(tmp_path)).load_ois()
    assert {"TOI 114.01", "CTOI 25155310.01", "K00889.01", "K2-1 b"} == set(ois["OI"])


@pytest.mark.parametrize("failure", [(200, ERROR_PAGE), (200, "ERROR,message\n1,down\n"), (200, ""), (503, "down"),
                                     requests.ConnectionError("down")],
                         ids=["error-page", "other-table", "empty", "http-error", "no-connection"])
@pytest.mark.parametrize("update,url,name", UPDATES, ids=[name for _, _, name in UPDATES])
def test_a_failed_update_keeps_the_previous_catalog(service, tmp_path, update, url, name, failure):
    manager = OisManager(str(tmp_path))
    expected = manager.load_ois()
    path = getattr(manager, name)
    before = open(path, "rb").read()
    service[url] = failure
    getattr(manager, update)()
    assert open(path, "rb").read() == before
    pd.testing.assert_frame_equal(expected, manager.load_ois())
    assert not [file for file in os.listdir(os.path.dirname(path)) if file.endswith(".tmp")]


@pytest.mark.parametrize("update,url,name", UPDATES, ids=[name for _, _, name in UPDATES])
def test_a_first_download_that_fails_leaves_no_file_and_the_other_catalogs_load(service, tmp_path, update, url, name):
    service[url] = (200, ERROR_PAGE)
    manager = OisManager(str(tmp_path))
    ois = manager.load_ois()
    assert not os.path.exists(getattr(manager, name))
    assert len(ois) > 0
    # and the next load asks for it again
    service[url] = (200, TABLES[url])
    if name != "kic_star_csv":
        assert len(manager.load_ois()) > len(ois)
