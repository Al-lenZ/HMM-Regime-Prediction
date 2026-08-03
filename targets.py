"""
hmm_overlay.targets
===================
Build the Target B forward momentum-strength composite.

Used ONLY at fit time, for labelling the HMM's raw states (weak / choppy /
strong).  Target B is forward-looking (next 4 weeks) and therefore must never
be evaluated at predict time on rows whose forward window leaks past the
research cutoff — the model fit step embargoes the last `EMBARGO_WEEKS` rows
of the train slice for exactly this reason.

Target B = mean of four z-scored forward stats over a 4-week horizon:

    +z(fwd_spread_mean_4w)        spread = top10 − bot10 weekly return
    +z(fwd_spread_sharpe_4w)
    -z(fwd_spread_std_4w)
    +z(fwd_top_alpha_sum_4w)      top alpha = top10 − benchmark

Higher Target B = stronger momentum environment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON_WEEKS = 4


def _zscore(s: pd.Series) -> pd.Series:
    denom = s.std(skipna=True)
    if pd.isna(denom) or denom <= 1e-12:
        return pd.Series(np.nan, index=s.index)
    return (s - s.mean(skipna=True)) / denom


def _future_window(s: pd.Series, horizon: int) -> pd.DataFrame:
    return pd.concat([s.shift(-i) for i in range(horizon)], axis=1)


def _fwd_mean(s: pd.Series, h: int) -> pd.Series:
    return _future_window(s, h).mean(axis=1, skipna=True)


def _fwd_std(s: pd.Series, h: int) -> pd.Series:
    return _future_window(s, h).std(axis=1, ddof=0, skipna=True)


def _fwd_sum(s: pd.Series, h: int) -> pd.Series:
    return _future_window(s, h).sum(axis=1, skipna=True, min_count=1)


def _fwd_sharpe(s: pd.Series, h: int) -> pd.Series:
    m = _fwd_mean(s, h)
    sd = _fwd_std(s, h).replace(0, np.nan)
    return (m / sd).replace([np.inf, -np.inf], np.nan)


def build_target_b(
    top_ret: pd.Series,
    bot_ret: pd.Series,
    bench_ret: pd.Series,
    horizon: int = HORIZON_WEEKS,
) -> pd.Series:
    """Build the Target B forward composite from weekly portfolio returns.

    Parameters
    ----------
    top_ret, bot_ret, bench_ret
        Weekly returns of the top sleeve, bottom sleeve, and benchmark.
        All three should be indexed by signal date with the same convention
        (return earned in the week ending at the next signal date).
    horizon
        Forward window length in weeks (default 4).

    Returns
    -------
    Series indexed by signal_date with name `tb_mom_strength_{horizon}w`.
    """
    idx = (
        pd.DatetimeIndex(top_ret.index)
        .intersection(bot_ret.index)
        .intersection(bench_ret.index)
        .sort_values()
    )
    top = top_ret.reindex(idx)
    bot = bot_ret.reindex(idx)
    bench = bench_ret.reindex(idx)

    spread = top - bot
    top_alpha = top - bench

    z_spread_mean    =  _zscore(_fwd_mean(spread, horizon))
    z_spread_sharpe  =  _zscore(_fwd_sharpe(spread, horizon))
    z_neg_spread_vol = -_zscore(_fwd_std(spread, horizon))
    z_top_alpha_sum  =  _zscore(_fwd_sum(top_alpha, horizon))

    composite = pd.concat(
        [z_spread_mean, z_spread_sharpe, z_neg_spread_vol, z_top_alpha_sum],
        axis=1,
    ).mean(axis=1, skipna=True)
    composite.name = f"tb_mom_strength_{horizon}w"
    composite.index.name = "signal_date"
    return composite.replace([np.inf, -np.inf], np.nan)
