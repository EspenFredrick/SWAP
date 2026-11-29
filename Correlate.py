"""
Correlate ARTEMIS against OMNI, ballistic and/or MHD solar wind for every event.

For each event, 1-hour windows (moved 1 minute at a time) of the chosen dataset are
compared with ARTEMIS shifted 1-30 minutes earlier; the lag with the largest Pearson r
is kept. See Functions/doCorrelate.py.

Inputs (per event date):
  Data/Interpolated/<date>/artemis.csv, omni.csv    (GetEvents.py)
  Data/Downstream/Ballistic/<date>.csv              (GenerateDownstream.py)
  Data/Downstream/MHD/<date>.sat                    (BATS-R-US satellite output)
Outputs:
  Data/Correlations/<source>/<variable>/<date>.csv  one row per window
  Data/Correlations/<source>/<variable>/merged.csv  all events together

Usage:
  python Correlate.py EventList.csv --source omni ballistic mhd --vars BZ_GSM
"""
import os
import warnings
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from multiprocessing import Pool

import pandas as pd

from Functions.doCorrelate import SOURCES, correlate, read_artemis, read_target

warnings.filterwarnings('ignore', category=RuntimeWarning)

parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
parser.add_argument('input', type=str, help='The list of events in the required .CSV format.')
parser.add_argument('--source', nargs='+', choices=SOURCES, default=['omni'],
                    help='Which dataset(s) to correlate with ARTEMIS.')
parser.add_argument('--vars', nargs='+', default=['BZ_GSM'], help='Variables to correlate.')
parser.add_argument('--step', type=int, default=1, help='Minutes between window starts (60 = separate hours).')
parser.add_argument('--no-pe', action='store_true', help='Skip prediction efficiencies.')
parser.add_argument('--force', action='store_true', help='Redo events whose output already exists.')
args = parser.parse_args()

OUT = './Data/Correlations'
events = pd.read_csv(args.input, delimiter=',', header=0)


def process_event(e):
    date_string = pd.to_datetime(events['Date_Start'][e]).strftime('%Y-%m-%d')
    try:
        artemis = read_artemis(date_string)
    except FileNotFoundError as ex:
        print(f'Skipping {date_string}: no ARTEMIS file ({ex.filename})', flush=True)
        return
    for source in args.source:
        outputs = {v: os.path.join(OUT, source, v, f'{date_string}.csv') for v in args.vars}
        if not args.force and all(os.path.exists(p) for p in outputs.values()):
            print(f'Skipping {date_string} {source}: already done', flush=True)
            continue
        try:
            target = read_target(source, date_string)
        except FileNotFoundError as ex:
            print(f'Skipping {date_string} {source}: missing {ex.filename}', flush=True)
            continue
        for v, path in outputs.items():
            if v not in target.columns or v not in artemis.columns:
                print(f'Skipping {date_string} {source} {v}: column not in both files', flush=True)
                continue
            result = correlate(artemis, target, variable=v, step=args.step, compute_pe=not args.no_pe)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            result.to_csv(path, index=False)
            print(f'{date_string} {source} {v}: median r {result["Pearson"].median():.2f}, '
                  f'median lag {result["best-lag"].median():.0f} min', flush=True)


def merge():
    for source in args.source:
        for v in args.vars:
            folder = os.path.join(OUT, source, v)
            if not os.path.isdir(folder):
                continue
            files = sorted(f for f in os.listdir(folder) if f[:4].isdigit() and f.endswith('.csv'))
            if files:
                df = pd.concat([pd.read_csv(os.path.join(folder, f)) for f in files], ignore_index=True)
                df.to_csv(os.path.join(folder, 'merged.csv'), index=False)
                print(f'Merged {len(files)} events into {folder}/merged.csv')


if __name__ == '__main__':
    with Pool(processes=min(os.cpu_count() or 1, len(events))) as pool:
        pool.map(process_event, range(len(events)))
    merge()
