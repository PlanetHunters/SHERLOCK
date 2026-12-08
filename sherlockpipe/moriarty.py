"""
``python -m sherlockpipe.moriarty``: the calibrated MORIARTY single-transit search of a SHERLOCK results directory.
See ``docs/source/single-transits-module.rst``.
"""
import logging
from argparse import ArgumentParser


def parse_mask_candidates(text):
    """``'1,3'`` -> ``[0, 2]`` (0-based rows of ``candidates.csv``); empty -> ``[]``."""
    return [int(candidate) - 1 for candidate in text.split(',') if candidate.strip()] if text else []


def build_parser():
    ap = ArgumentParser(description='Calibrated MORIARTY single-transit search of a SHERLOCK results directory')
    ap.add_argument('--object_dir', help="If the object directory is not your current one you need to provide the "
                                         "ABSOLUTE path", required=False)
    ap.add_argument('--candidates', '--mask_candidate', dest='mask_candidate', type=str, default='',
                    help="Signals of the SHERLOCK search (rows of candidates.csv, 1-based, comma separated, e.g. 1,2,3) "
                         "whose transits are masked: MORIARTY looks for single transits on the light curve without "
                         "them. The other signals are not masked: they only name the events on their transits "
                         "(sherlock_signal in events.csv). --mask_candidate is the old name.", required=False)
    ap.add_argument('--no_catalog_mask', action='store_true', default=False,
                    help="Do not take the objects of interest of the target in SHERLOCK's TOI, CTOI, KOI and K2 "
                         "catalogues (~/.sherlockpipe) as known transits.", required=False)
    ap.add_argument('--lc_file', type=str, default='lc_predetrends.csv', help="The light curve csv to use.",
                    required=False)
    ap.add_argument('--min_score', '--threshold', dest='min_score', type=float, default=0.5,
                    help="Events whose network score is below it are not reported (default 0.5). --threshold is a "
                         "deprecated alias.", required=False)
    ap.add_argument('--cpus', type=int, default=1, help="Processes for the characterization of the events.",
                    required=False)
    ap.add_argument('--offline', action='store_true', default=False,
                    help="Do not query the online services (TIC, TESScut, SkyBoT, ExoFOP) for the vetting cards.",
                    required=False)
    ap.add_argument('--model', type=str, default=None,
                    help="Path of the fine-tuned SANTO model. By default EXOML_MORIARTY_MODEL or the copy that is "
                         "downloaded to ~/.exoml/models the first time.", required=False)
    ap.add_argument('--batch_size', type=int, default=1024,
                    help="Batch size of the network predictions (speed and memory only).", required=False)
    ap.add_argument('--disable_snr_projected', action='store_true', default=False,
                    help="Deprecated and ignored: the calibrated search has no projected S/N filter.", required=False)
    return ap


def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else argv
    args = build_parser().parse_args(argv)
    from sherlockpipe.single_transits.run import run_moriarty
    if '--threshold' in argv:
        logging.warning("--threshold is deprecated: use --min_score")
    if args.disable_snr_projected:
        logging.warning("--disable_snr_projected is ignored: the calibrated search has no projected S/N filter")
    return run_moriarty(args.object_dir, parse_mask_candidates(args.mask_candidate), min_score=args.min_score,
                        lc_file=args.lc_file, workers=args.cpus, online=not args.offline, model_path=args.model,
                        batch_size=args.batch_size, catalog_mask=not args.no_catalog_mask)


if __name__ == '__main__':
    main()
