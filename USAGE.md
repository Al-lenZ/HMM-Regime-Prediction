# `hmm_overlay` — usage guide

A pre-trainable 3-state Gaussian HMM that classifies the small-cap momentum
environment as **weak / choppy / strong**, designed to sit on top of the base
momentum strategy without coupling to its rebalance cadence, top-N, or ADV
filter. The model is trained against the **Target B** forward
momentum-strength composite using the four screened features
(`bottom_turnover_top3_mean_13w`, `realized_ic_mean_52w`, `drawdown_26w`,
`breadth_mean_13w`).

---

## TL;DR

```python
from hmm_overlay import RegimeOverlay

overlay = RegimeOverlay.load("hmm_overlay/artifacts/regime_target_b_v1.joblib")
regime = overlay.predict(
    score=score_df,                 # per-stock momentum score panel
    ctc_rets=ctc_rets_df,           # per-stock weekly close-to-close returns
    benchmark_close=spy_close,      # SPY close series
)
# regime: weak_momentum_prob, choppy_momentum_prob, strong_momentum_prob,
#         regime_int, regime  (only rows strictly after the artifact's train_end)
```

---

## Files

| Path | Role |
|---|---|
| `hmm_overlay/__init__.py` | Public API: `RegimeOverlay`, `compute_features`, `build_target_b`, `FEATURE_COLUMNS`, `STATE_NAMES`. |
| `hmm_overlay/features.py` | Causal computation of the four screened HMM features. |
| `hmm_overlay/targets.py` | Target B forward composite. Used **only at fit time** for state labelling. |
| `hmm_overlay/model.py` | `RegimeOverlay` class — fit / save / load / predict, scaler + HMM + locked state-label map. |
| `hmm_overlay/artifacts/regime_target_b_v1.joblib` | Pretrained model through `RESEARCH_CUTOFF` (2024-12-31). |
| `hmm_overlay/artifacts/regime_target_b_v1.joblib.json` | Human-readable metadata sidecar (train window, log-likelihood, feature list, version). |
| `fit_hmm_overlay.py` | CLI that trains the artifact from the project's canonical CSVs. |

---

## Inputs

The features are recomputed inside the module, so callers supply raw panels —
not features.

### For `predict()` — at inference time

| Argument | Type | Shape / Convention |
|---|---|---|
| `score` | `pd.DataFrame` | rows = signal date (Friday close), cols = ticker. Same scoring rule as the base strategy (`combine_score(compute_signals(close), ["mom20", "price_ma20"])`). |
| `ctc_rets` | `pd.DataFrame` | rows = signal date, cols = ticker. Friday-to-Friday close-to-close returns: `close[t] / close[t-1] - 1`, computed from the cleaned close panel reindexed to signal dates. |
| `benchmark_close` | `pd.Series` | Daily or weekly SPY closes, date-indexed. Used to compute `drawdown_26w`. Forward-filled internally to the signal-date grid. |

Optional:

| Argument | Default | Effect |
|---|---|---|
| `features` | `None` | If supplied (must contain `FEATURE_COLUMNS`), the raw panels are ignored and these features are used directly. Handy when features are already cached. |
| `allow_inside_train` | `False` | If `True`, also returns rows on or before `train_end_date`. Diagnostic only — those rows were used to fit the model and the in-sample probabilities will be optimistic. |

### Additionally for `fit()` — at training time only

| Argument | Type | Convention |
|---|---|---|
| `top_ret` | `pd.Series` | Weekly top-sleeve returns (e.g. `weekly_portfolio_returns["top_10"]`). |
| `bot_ret` | `pd.Series` | Weekly bottom-sleeve returns (e.g. `weekly_portfolio_returns["bot_10"]`). |
| `bench_ret` | `pd.Series` | Weekly benchmark returns (e.g. `weekly_portfolio_returns["spy"]`). |
| `train_end` | `Timestamp` or `str` | Last signal date (inclusive) included in the fit. Must be ≤ `RESEARCH_CUTOFF`. |
| `embargo_weeks` | `int` (default 8) | Trailing train rows excluded from state labelling, so the 4-week forward composite never reaches past `train_end`. |
| `n_init_restarts` | `int` (default 15) | HMM EM restarts; best log-likelihood is kept. |
| `random_seed` | `int` (default 42) | Seed for restart selection. |

**Index convention.** All signal-date indices follow the existing project
convention from the memory notes:
`features.index[t]` = Friday close at date `t`; `returns.index[t]` = return
earned **after** `t` (entry at next open). So a regime label at index `t` is
known *before* the trade — no `shift(1)` is needed.

### How much history does `predict()` need?

The module **does not fetch data** — it just consumes whatever you pass and
silently drops rows where any feature is still NaN. The artifact already
carries the full scaled training sequence internally, so the causal forward
filter has continuity from the train window for free; you only need to supply
enough trailing rows to *compute the four features* for the new week(s) you
want to score.

Per-feature rolling windows and their `min_periods` (matches the original
screening notebook):

| Feature | Window | `min_periods` | Trailing rows needed to emit a value at week *T* |
|---|---|---|---|
| `breadth_mean_13w` | 13 | 7 | 7 |
| `bottom_turnover_top3_mean_13w` | 13 | 7 | 7 |
| `drawdown_26w` | 26 | 13 | 13 |
| `realized_ic_mean_52w` | 52 | 26 | ~27 (weekly IC at *t* uses `score[t-1]` and `ctc_rets[t]`, plus 26 prior IC values for the rolling mean) |

So **`realized_ic_mean_52w` is the binding constraint**: with fewer than ~27
trailing weeks of `score`/`ctc_rets`, the new row will have NaN for that
feature and `predict()` will drop it. Pandas' `min_periods < window` is why
7 weeks of data is enough to *emit* the 13-week features at all — but those
early values are partial-window approximations.

Practical guidance:

- **Minimum to get any prediction:** ~27 trailing weeks (≈ 6 months).
- **Recommended for production scoring:** ~53 trailing weeks (≈ 1 year), so
  every feature has its full rolling window populated and matches the
  steady-state distribution the HMM was trained on.
- **No upper limit** — passing all your history is harmless; the module
  only uses rows strictly after `train_end_date`.
- **Skip feature recomputation entirely:** pass `features=` directly with
  pre-computed feature rows. In that case only one post-train row is needed.

---

## Outputs

`predict()` returns a `DataFrame` indexed by signal date with columns:

| Column | Meaning |
|---|---|
| `weak_momentum_prob` | Causal filtered `P(state = weak  \| obs_0…obs_t)`. |
| `choppy_momentum_prob` | Causal filtered `P(state = choppy \| obs_0…obs_t)`. |
| `strong_momentum_prob` | Causal filtered `P(state = strong \| obs_0…obs_t)`. |
| `regime_int` | `0` (weak), `1` (choppy), `2` (strong). |
| `regime` | String label: `"weak_momentum"`, `"choppy_momentum"`, `"strong_momentum"`. |

Probabilities sum to 1 per row.

`predict()` returns only rows strictly after `overlay.train_end_date` by
default. If your input has no such rows you get an empty (correctly-shaped)
frame back.

---

## End-to-end example: load + predict + apply an exposure overlay

```python
import pandas as pd
from hmm_overlay import RegimeOverlay

# 1. Load the pretrained artifact
overlay = RegimeOverlay.load("hmm_overlay/artifacts/regime_target_b_v1.joblib")
print(f"train window: {overlay.metadata.train_start.date()} → {overlay.train_end_date.date()}")
print(f"n_train_rows: {overlay.metadata.n_train_rows}")

# 2. Bring in the inputs the base strategy already produces.
#    Easiest: re-use the loader from fit_hmm_overlay.py
from fit_hmm_overlay import build_inputs, DEFAULT_HISTORY, DEFAULT_TICKERS, DEFAULT_PORTFOLIO
b = build_inputs(DEFAULT_HISTORY, DEFAULT_TICKERS, DEFAULT_PORTFOLIO,
                 train_end=pd.Timestamp("2024-12-31"))

# 3. Predict — features computed under the hood
regime = overlay.predict(
    score=b["score"],
    ctc_rets=b["ctc_rets"],
    benchmark_close=b["benchmark_close"],
)
print(regime.tail())

# 4. Apply your overlay rule. Example: weak → 50% exposure, else full.
top_ret = b["top_ret"]                              # weekly top-10 returns
exposure_map = {"weak_momentum": 0.50,
                "choppy_momentum": 1.00,
                "strong_momentum": 1.00}
joined = pd.concat([top_ret.rename("r"), regime["regime"].rename("g")],
                   axis=1, join="inner").dropna()
overlay_returns = joined["r"] * joined["g"].map(exposure_map)
```

Other overlay flavours from the OOS work for the same regime labels:

| Strategy | Rule |
|---|---|
| `exposure_weak_50pct` | `r * 0.5` when weak, else `r`. |
| `exposure_weak_25pct` | `r * 0.25` when weak, else `r`. |
| `soft_exposure` | `r * (1 − weak_prob)`. |
| `blend_weak_25pct` | `0.75 * top + 0.25 * bot` when weak, else top. |
| `combined_50exp_25blend` | Both, multiplicatively. |

---

## (Re)training

The shipped artifact is fit through `RESEARCH_CUTOFF = 2024-12-31`. Retrain when:

- the cleaned daily panel is refreshed,
- the base strategy's scoring rule changes,
- the universe (`Tickers.csv`) changes meaningfully,
- you unlock additional research data and want to roll the train window forward.

```bash
# Default: trains through RESEARCH_CUTOFF and overwrites the production artifact
python fit_hmm_overlay.py

# Earlier train cutoff (e.g. to reproduce an OOS fold)
python fit_hmm_overlay.py --train-end 2021-12-31 \
    --artifact hmm_overlay/artifacts/regime_target_b_v1_fold3.joblib

# Other knobs (see --help): --embargo-weeks, --n-init, --seed,
# --history, --tickers, --portfolio
```

The CLI refuses any `--train-end` past `RESEARCH_CUTOFF`.

---

## Anti-look-ahead contract

1. **Scaler + HMM** are fit on the train slice only. `predict()` never re-fits.
2. **State-label map** (raw state → weak/choppy/strong) is locked at fit time
   by sorting raw HMM states on the mean Target-B composite over the
   **embargoed** train slice. The embargo (default 8 weeks) keeps the
   4-week forward target inside the train window — no leakage from the test
   period into the label assignment.
3. **Causal forward filter** only. At each step `t`, `P(state_t | obs_0…obs_t)`
   is computed via the HMM forward pass — no backward smoother, no Viterbi.
4. **Train sequence is cached** inside the artifact and re-used at predict
   time so the forward filter sees the full prefix `obs_0…obs_train_end` before
   processing new rows. Without this, `P(state_t)` for the first few post-train
   weeks would depend on uninformative initialization.
5. `predict()` drops rows on or before `train_end_date` by default. Set
   `allow_inside_train=True` only for diagnostic plots.
6. `fit_hmm_overlay.py` calls `data_config.assert_no_leakage` on every input
   and refuses any `--train-end` past `RESEARCH_CUTOFF`.

---

## What's in the artifact

```python
overlay = RegimeOverlay.load("hmm_overlay/artifacts/regime_target_b_v1.joblib")
overlay.metadata.to_dict()
# {
#   "train_start":          "2006-08-04",
#   "train_end":            "2024-12-31",
#   "n_train_rows":         962,
#   "embargo_weeks":        8,
#   "n_init_restarts":      15,
#   "train_log_likelihood": -2698.05,
#   "feature_columns":      [...4 features...],
#   "state_names":          {0: "weak_momentum", 1: "choppy_momentum", 2: "strong_momentum"},
#   "version":              "1.0"
# }
```

Internally the bundle carries: the fitted `RobustScaler`, the fitted
`GaussianHMM`, the raw→ordered state permutation, and the cached scaled train
feature matrix (needed for causal continuity at predict time).

`ARTIFACT_VERSION = "1.0"`. `load()` refuses a version mismatch — bump it
and retrain when feature definitions change.

---

## Performance reference (cached OOS, 2016–2024)

For the same Target-B HMM evaluated under expanding-window OOS in
`hmm_oos_new_targets.py` (see `outputs_hmm_oos_new_targets/`):

| Metric | Value |
|---|---|
| OOS Spearman IC `strong_prob` vs `tb_mom_strength_4w` (same row) | +0.20 |
| Aggregate OOS Sharpe — `top_unscaled` baseline | +0.84 |
| Aggregate OOS Sharpe — `exposure_weak_50pct` | +0.79 |
| Aggregate OOS Sharpe — `combined_50exp_25blend` | +0.82 |
| Max DD — `combined_50exp_25blend` | −61% |
| SPY benchmark Sharpe / DD | +0.83 / −32% |

The overlay's value is principally in drawdown reduction; raw Sharpe is
comparable to the unscaled top-10 sleeve.

---

## Troubleshooting

- **`predict()` returns an empty frame.** All your input rows are on or before
  `overlay.train_end_date`. Pass `allow_inside_train=True` for diagnostics, or
  feed signal dates past the train end.
- **`AssertionError: DATA LEAKAGE`.** An input panel extends past
  `RESEARCH_CUTOFF`. Clip with `data_config.enforce_cutoff` (the CLI does this
  automatically).
- **`RuntimeError: All HMM fits failed.`** Usually too few train rows. The fit
  requires ≥ 80 non-NaN feature rows.
- **`RuntimeError: State labelling underdetermined`.** Fewer than 3 distinct
  HMM states observed in the embargoed train slice. Either lengthen the train
  window or shrink `embargo_weeks`.
- **`ValueError: Artifact version mismatch`.** The shipped artifact was
  produced by an older code version. Re-run `python fit_hmm_overlay.py`.
