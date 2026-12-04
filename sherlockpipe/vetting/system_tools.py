import logging
import shutil

POPPLER_TOOLS = ("pdfinfo", "pdftoppm")

POPPLER_MESSAGE = (
    "The Poppler commands %s were not found. The vetting report converts the TRICERATOPS figures and the mission "
    "Data Validation Report PDFs with them, so the report will fail when it reaches that step. Installing the "
    "Python package pdf2image is not enough. Install Poppler (Debian or Ubuntu: 'sudo apt install poppler-utils'; "
    "conda: 'conda install -c conda-forge poppler') and launch the vetting again."
)


def missing_poppler_tools():
    """The Poppler commands that the vetting report needs and that cannot be found in the PATH."""
    return [tool for tool in POPPLER_TOOLS if shutil.which(tool) is None]


def warn_if_poppler_missing():
    """
    Tells the user at the start of a vetting that the report will fail without Poppler, instead of letting it fail
    hours later. It only warns: the checks before the report do not need Poppler and must still run.

    :return: the list of missing commands, empty if there is none.
    """
    missing = missing_poppler_tools()
    if missing:
        logging.warning(POPPLER_MESSAGE, " and ".join(missing))
    return missing
