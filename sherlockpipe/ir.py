"""Injection and recovery with MATRIX (``tkmatrix``), launched as it is.

``python3 -m sherlockpipe.ir --properties properties.yaml`` is ``python3 -m tkmatrix --properties properties.yaml``: the options,
the properties file and the results are the ones of tkmatrix. It does not read the results directory of a SHERLOCK run.
"""
import runpy


if __name__ == '__main__':
    # As the main module, with its own name in sys.modules, so that its worker processes and its custom classes work as always.
    runpy.run_module('tkmatrix', run_name='__main__', alter_sys=True)
