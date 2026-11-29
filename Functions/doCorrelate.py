"""
Sliding-window lagged correlation between ARTEMIS (upstream, lunar orbit) and a
solar wind dataset at the bow shock nose: OMNI, ballistic or MHD.

Readers for each dataset put them in the same form: a 'Time' column on a 1-minute
grid, the variables (BX_GSM, BY_GSM, BZ_GSM, VX, VY, VZ, N, T) and 'BSN', the X
position (RE) of the point the data are valid at.
"""
import os

import numpy as np
import pandas as pd

RE_KM = 6371.0
SOURCES = ('omni', 'ballistic', 'mhd')


# --------------------------------------------------------------------------- readers

def read_artemis(date_string, root='.'):
    """ARTEMIS from GetEvents.py. XPOS is GSM X in km."""
    return pd.read_csv(os.path.join(root, 'Data/Interpolated', date_string, 'artemis.csv'),
                       parse_dates=['Time'])


def read_omni(date_string, root='.'):
    """OMNI from GetEvents.py. Already time-shifted to the BSN; 'BSN' is in RE.
    Note: OMNI's 'XPOS' is the L1 source spacecraft position, not the BSN."""
    return pd.read_csv(os.path.join(root, 'Data/Interpolated', date_string, 'omni.csv'),
                       parse_dates=['Time'])


def read_ballistic(date_string, root='.'):
    """Ballistic file from GenerateDownstream.py. If it has no 'BSN' column, OMNI's
    BSN is used (GenerateDownstream converges toward OMNI's BSN)."""
    df = pd.read_csv(os.path.join(root, 'Data/Downstream/Ballistic', f'{date_string}.csv'),
                     parse_dates=['Time'])
    if 'BSN' not in df.columns:
        omni = read_omni(date_string, root)[['Time', 'BSN']]
        df = df.merge(omni, on='Time', how='left')
    return df


def read_sat(path):
    """BATS-R-US satellite file (.sat). Columns are read from the file's second line.
    Positions are GSM in RE, so X is used as 'BSN'. Interpolated onto whole minutes."""
    with open(path) as f:
        f.readline()
        names = f.readline().split()
    raw = pd.read_csv(path, sep=r'\s+', skiprows=2, names=names)
    time = pd.to_datetime(dict(year=raw['year'], month=raw['mo'], day=raw['dy'],
                               hour=raw['hr'], minute=raw['mn'], second=raw['sc'])) \
        + pd.to_timedelta(raw['msc'], unit='ms')
    rename = {'bx': 'BX_GSM', 'by': 'BY_GSM', 'bz': 'BZ_GSM', 'ux': 'VX', 'uy': 'VY',
              'uz': 'VZ', 'n': 'N', 't': 'T', 'p': 'P', 'X': 'BSN'}
    df = raw[[c for c in rename if c in raw.columns]].rename(columns=rename)
    df.index = time
    df = df[~df.index.duplicated()].sort_index()

    grid = pd.date_range(df.index[0].ceil('min'), df.index[-1].floor('min'), freq='min')
    df = df.reindex(df.index.union(grid)).interpolate(method='time').reindex(grid)
    return df.rename_axis('Time').reset_index()


def read_mhd(date_string, root='.'):
    """MHD satellite output, copied to Data/Downstream/MHD/<date>.sat"""
    return read_sat(os.path.join(root, 'Data/Downstream/MHD', f'{date_string}.sat'))


READERS = {'omni': read_omni, 'ballistic': read_ballistic, 'mhd': read_mhd}


def read_target(source, date_string, root='.'):
    return READERS[source](date_string, root)


# --------------------------------------------------------------------------- correlation

def prediction_efficiency(model, reference):
    """PE = 1 - sum((model - reference)^2) / sum((reference - mean(reference))^2)"""
    return 1 - np.sum((model - reference) ** 2) / np.sum((reference - np.mean(reference)) ** 2)


def _x_km(df, column, units):
    if column not in df.columns:
        return np.full(len(df), np.nan)
    x = df[column].to_numpy(dtype=float)
    return x * RE_KM if units == 'RE' else x


def correlate(artemis, target, variable='BZ_GSM', window=60, max_lag=30, min_lag=1,
              step=1, compute_pe=True, min_valid_fraction=0.9,
              target_x_column='BSN', target_x_units='RE', artemis_x_column='XPOS'):
    """
    For each `window`-minute interval of `target` (advanced by `step` minutes), ARTEMIS
    is taken over the same interval shifted earlier by each lag in [min_lag, max_lag]
    minutes. The lag with the largest Pearson r is kept, with the prediction
    efficiencies at that lag.

    ARTEMIS is matched to the target by timestamp. A (window, lag) pair is used only if
    at least `min_valid_fraction` of its points are non-NaN in both; otherwise NaN.
    Assumes the target has one row per minute. ARTEMIS X is in km.

    Returns one DataFrame, one row per window:
      Start, Stop            first and last minute of the target window
      Pearson, best-lag      largest r and its lag (min)
      PE_Artemis, PE_Omni    PE at that lag, with ARTEMIS / target as reference
      hourly-position        actual X separation ARTEMIS - target (km)
      hourly-velocity        mean target Vx (km/s)
      expected-arrival       flat-front travel time, separation / |Vx| (min)
      implied-separation     |Vx| * best lag (km)
      separation-difference  implied - actual (km, and in RE)
      lag-resolution-RE      distance the wind moves in one minute (RE)
    """
    target = target.reset_index(drop=True)
    t_time = pd.to_datetime(target['Time'])
    t_var = target[variable].to_numpy(dtype=float)
    t_x = _x_km(target, target_x_column, target_x_units)
    t_vx = target['VX'].to_numpy(dtype=float)

    a = artemis.drop_duplicates(subset='Time').set_index('Time')
    lags = np.arange(min_lag, max_lag + 1)
    # a_var[k, j] = ARTEMIS value at (target time j) - (lag k) minutes; NaN if absent
    a_var = np.vstack([a[variable].reindex(t_time - pd.Timedelta(minutes=int(L))).to_numpy(dtype=float)
                       for L in lags])
    a_x = a[artemis_x_column].reindex(t_time).to_numpy(dtype=float)

    rows = []
    for n in range(0, len(target) - window + 1, step):
        sl = slice(n, n + window)
        o = t_var[sl]
        r = np.full(len(lags), np.nan)
        pe_a = np.full(len(lags), np.nan)
        pe_o = np.full(len(lags), np.nan)
        for k in range(len(lags)):
            x = a_var[k, sl]
            good = np.isfinite(o) & np.isfinite(x)
            if good.sum() < min_valid_fraction * window:
                continue
            og, xg = o[good], x[good]
            if np.std(og) == 0 or np.std(xg) == 0:
                continue
            r[k] = np.corrcoef(og, xg)[0, 1]
            if compute_pe:
                pe_a[k] = prediction_efficiency(og, xg)
                pe_o[k] = prediction_efficiency(xg, og)

        if np.all(np.isnan(r)):
            best_r = best_lag = best_pe_a = best_pe_o = np.nan
        else:
            k = np.nanargmax(r)
            best_r, best_lag, best_pe_a, best_pe_o = r[k], lags[k], pe_a[k], pe_o[k]

        dx = np.nanmean(a_x[sl]) - np.nanmean(t_x[sl])
        vx = np.nanmean(t_vx[sl])
        expected = np.round(dx / abs(vx) / 60) if np.isfinite(dx) and np.isfinite(vx) else np.nan
        implied = abs(vx) * best_lag * 60
        rows.append([t_time[n], t_time[n + window - 1], best_r, best_lag, best_pe_a, best_pe_o,
                     dx, vx, expected, implied, implied - dx, (implied - dx) / RE_KM,
                     abs(vx) * 60 / RE_KM])

    cols = ['Start', 'Stop', 'Pearson', 'best-lag', 'PE_Artemis', 'PE_Omni',
            'hourly-position', 'hourly-velocity', 'expected-arrival', 'implied-separation',
            'separation-difference', 'separation-difference-RE', 'lag-resolution-RE']
    out = pd.DataFrame(rows, columns=cols)
    if not compute_pe:
        out = out.drop(columns=['PE_Artemis', 'PE_Omni'])
    return out
