"""The commands and the options that the documents show must exist.

README.md, AGENTS.md, the guide for users and the pages of the documentation tell people to run
``python -m sherlockpipe.<module> --option``. A module that is renamed or an option that is dropped leaves those documents
lying; this test reads them and runs ``--help`` of every command they mention. It found ``sherlockpipe.validate`` and
``stability --bodies``, which the README still described long after they were gone.
"""
import os
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
DOCUMENTS = [ROOT / "README.md", ROOT / "AGENTS.md", ROOT / "docs" / "AGENTS_USER.md"] + \
    sorted((ROOT / "docs" / "source").glob("*.rst"))
COMMAND = re.compile(r"python3?\s+-m\s+(sherlockpipe(?:\.\w+)*)([^\n`]*)")
OPTION = re.compile(r"(?<![\w-])(--[A-Za-z][\w-]*)")
# Modules whose dependencies are optional: when they are not installed the command is documented but cannot run here.
OPTIONAL_DEPENDENCIES = ("apscheduler",)

pytestmark = pytest.mark.smoke


def documented_commands():
    """{module: {option: [documents that show it]}} of every command of the documents."""
    found = {}
    for document in DOCUMENTS:
        if not document.exists():
            continue
        for module, rest in COMMAND.findall(document.read_text(encoding="utf-8")):
            options = found.setdefault(module, {})
            for option in OPTION.findall(rest):
                options.setdefault(option, set()).add(document.name)
    return found


COMMANDS = documented_commands()
_help_cache = {}


def help_of(module):
    if module not in _help_cache:
        environment = dict(os.environ, MPLBACKEND="Agg", CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="3")
        _help_cache[module] = subprocess.run([sys.executable, "-W", "ignore", "-m", module, "--help"],
                                             capture_output=True, text=True, timeout=300, env=environment, cwd=str(ROOT))
    return _help_cache[module]


def test_the_documents_show_the_main_commands():
    """If the pattern stops matching, the test below would pass with nothing to check."""
    assert {"sherlockpipe", "sherlockpipe.fit", "sherlockpipe.vet"} <= set(COMMANDS), sorted(COMMANDS)


@pytest.mark.parametrize("module", sorted(COMMANDS))
def test_the_documented_command_runs_and_has_its_options(module):
    result = help_of(module)
    if result.returncode != 0:
        for dependency in OPTIONAL_DEPENDENCIES:
            if f"No module named '{dependency}'" in result.stderr:
                pytest.skip(f"{module} needs the optional package {dependency}")
    assert result.returncode == 0, f"python -m {module} --help failed:\n{result.stderr[-1500:]}"
    missing = {option: sorted(documents) for option, documents in COMMANDS[module].items()
               if option not in result.stdout and option != "--help"}
    assert not missing, f"{module} has no option {sorted(missing)}, which the documents show: {missing}"
