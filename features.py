"""
hmm_overlay.features
====================
Compute the four screened HMM input features from base-strategy inputs.

All features are causal (known at or before the signal-date close).

    breadth_mean_13w               13-week mean of cross-sectional breadth
                                   (fraction of universe with positive ctc return)
    drawdown_26w                   benchmark 26-week peak-to-trough drawdown
    realized_ic_mean_52w           52-week mean of weekly Spearman IC between
                                   prior-week scores and this-week ctc returns
    bottom_turnover_top3_mean_13w  13-week mean of bottom-3 (lowest score)
                                   week-over-week turnover

The functions accept generic per-stock score / return panels and a benchmark
close series, so they remain valid even if the underlying strategy's rebalance
cadence, top-N, ADV filter, etc. change — as long as the per-stock scoring
rule and the benchmark are unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

FEATURE_COLUMNS: list[str] = [
    "bottom_turnover_top3_mean_13w",
    "realized_ic_mean_52w",
    "drawdown_26w",
    "breadth_mean_13w",
]

_MIN_IC_COMMON = 20


def _bottom_n_turnover(score: pd.DataFrame, n: int, dates: pd.DatetimeIndex) -> pd.Series:
    """Week-over-week one-sided turnover of the bottom-N (lowest-score) set.

    Matches the original screening notebook: turnover = 1 - overlap,
    where overlap = |prev ∩ curr| / n.  For constant-N sets this equals
    |curr - prev| / n (additions only), i.e. half the symmetric difference.
    """
    prev: set[str] = set()
    out: list[tuple[pd.Timestamp, float]] = []
    for t in dates:
        if t not in score.index:
            out.append((t, np.nan))
            continue
        sc = score.loc[t].replace([np.inf, -np.inf], np.nan).dropna()
        if len(sc) < n:
            out.append((t, np.nan))
            prev = set()
            continue
        curr = set(sc.nsmallest(n).index)
        if prev:
            overlap = len(prev & curr) / n
            out.append((t, 1.0 - overlap))
        else:
            out.append((t, np.nan))
        prev = curr
    return pd.Series(
        [v for _, v in out],
        index=pd.DatetimeIndex([d for d, _ in out]),
        name=f"bottom{n}_turnover",
    )


def _realized_ic(
    score: pd.DataFrame,
    ctc_rets: pd.DataFrame,
    dates: pd.DatetimeIndex,
    min_common: int = _MIN_IC_COMMON,
) -> pd.Series:
    """Weekly Spearman IC between score_{t-1} ranks and ctc_ret_t.

    Causal: at signal-date t we only use score from t-1 and the ctc return that
    accrued between t-1 and t (already observed by t's close).
    """
    sorted_dates = pd.DatetimeIndex(dates).sort_values()
    out: list[float] = []
    for i, t in enumerate(sorted_dates):
        if i == 0:
            out.append(np.nan)
            continue
        t_prev = sorted_dates[i - 1]
        if t_prev not in score.index or t not in ctc_rets.index:
            out.append(np.nan)
            continue
        x = score.loc[t_prev].replace([np.inf, -np.inf], np.nan).dropna()
        y = ctc_rets.loc[t].replace([np.inf, -np.inf], np.nan).dropna()
        xy = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
        if len(xy) < min_common or xy["x"].nunique() < 3:
            out.append(np.nan)
            continue
        ic, _ = scipy_stats.spearmanr(xy["x"], xy["y"])
        out.append(float(ic))
    return pd.Series(out, index=sorted_dates, name="realized_ic")


def _drawdown_26w(benchmark_close: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """26-week rolling peak-to-trough drawdown of the benchmark close series.

    Matches the original screening notebook: benchmark close is reindexed to
    the (weekly) signal-date index with forward-fill, then a 26-row rolling
    max defines the peak.  Min 13 observations.
    """
    bench_w = benchmark_close.reindex(
        benchmark_close.index.union(dates)
    ).sort_index().ffill().reindex(dates)
    rolling_high = bench_w.rolling(26, min_periods=13).max()
    return (bench_w / rolling_high - 1.0).rename("drawdown_26w")


def _breadth_mean_13w(ctc_rets: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.Series:
    """Fraction of names with positive ctc return, 13-week rolling mean."""
    breadth = (ctc_rets > 0).astype(float).where(ctc_rets.notna()).mean(axis=1)
    return breadth.reindex(dates).rolling(13, min_periods=7).mean().rename("breadth_mean_13w")


def compute_features(
    score: pd.DataFrame,
    ctc_rets: pd.DataFrame,
    benchmark_close: pd.Series,
    signal_dates: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Return the four screened HMM features on `signal_dates`.

    Parameters
    ----------
    score
        Per-stock momentum score panel, indexed by signal date (Friday close),
        columns = tickers.  Same scoring rule as the base strategy.
    ctc_rets
        Per-stock close-to-close weekly returns panel, indexed by signal date,
        columns = tickers (same universe as `score`).
    benchmark_close
        Benchmark (e.g. SPY) close series, indexed by date.  Used to compute
        `drawdown_26w`.  Daily or weekly is fine; the series is forward-filled
        and sampled at the signal dates.
    signal_dates
        Index of signal dates at which features should be evaluated.  Defaults
        to the intersection of `score`, `ctc_rets`, and `benchmark_close`.

    Returns
    -------
    DataFrame
        Columns exactly `FEATURE_COLUMNS`, indexed by `signal_dates`.
        Rows with any feature still NaN (warm-up period) are kept; the caller
        is expected to drop them before fitting / predicting.
    """
    if signal_dates is None:
        signal_dates = (
            pd.DatetimeIndex(score.index)
            .intersection(ctc_rets.index)
            .intersection(benchmark_close.index)
            .sort_values()
        )
    else:
        signal_dates = pd.DatetimeIndex(signal_dates).sort_values()

    feats = pd.DataFrame(index=signal_dates)
    feats["breadth_mean_13w"]             = _breadth_mean_13w(ctc_rets, signal_dates)
    feats["drawdown_26w"]                 = _drawdown_26w(benchmark_close, signal_dates)
    feats["realized_ic_mean_52w"]         = (
        _realized_ic(score, ctc_rets, signal_dates).rolling(52, min_periods=26).mean()
    )
    feats["bottom_turnover_top3_mean_13w"] = (
        _bottom_n_turnover(score, n=3, dates=signal_dates).rolling(13, min_periods=7).mean()
    )
    feats = feats[FEATURE_COLUMNS]
    feats.index.name = "signal_date"
    feats.replace([np.inf, -np.inf], np.nan, inplace=True)
    return feats
