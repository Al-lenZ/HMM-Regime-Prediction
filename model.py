"""
hmm_overlay.model
=================
RegimeOverlay — pre-trainable HMM regime classifier intended to ride on top
of a small-cap momentum strategy.  Predict-time inputs are limited to data
the base strategy already produces (per-stock score, weekly close-to-close
returns, benchmark close); the model itself carries its own scaler, HMM,
and locked state-label map in a single cached artifact.

Anti-look-ahead contract
------------------------
1. Scaler and HMM parameters are fit on the train slice only.
2. State labels (weak / choppy / strong) are assigned by ordering raw HMM
   states on the mean Target-B composite over the train slice, EMBARGOED
   by `embargo_weeks` (default 8) to keep the forward target inside the
   train window.  The label permutation is locked into the artifact.
3. At predict time, the causal forward filter is run on the cached train
   feature sequence concatenated with the new rows; only the new rows are
   returned.  No backward smoother is used.
4. `predict()` refuses to score rows on or before `train_end_date` unless
   `allow_inside_train=True` (intended for diagnostics only).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.preprocessing import RobustScaler

try:
    from hmmlearn.hmm import GaussianHMM
except ImportError as exc:  # pragma: no cover
    raise ImportError("hmmlearn is required: pip install hmmlearn") from exc

from .features import FEATURE_COLUMNS, compute_features
from .targets import build_target_b

ARTIFACT_VERSION = "1.0"

STATE_NAMES: dict[int, str] = {
    0: "weak_momentum",
    1: "choppy_momentum",
    2: "strong_momentum",
}
N_STATES = 3
DEFAULT_HMM_KWARGS = dict(covariance_type="full", n_iter=300, tol=1e-5, verbose=False)


def _causal_filtered_probs(model: GaussianHMM, X: np.ndarray) -> np.ndarray:
    """P(state_t | obs_0 … obs_t) via the HMM forward pass only."""
    from hmmlearn import _hmmc

    log_fp = model._compute_log_likelihood(X)
    _, log_alpha = _hmmc.forward_log(model.startprob_, model.transmat_, log_fp)
    log_norm = logsumexp(log_alpha, axis=1, keepdims=True)
    return np.exp(log_alpha - log_norm)


def _fit_hmm(X: np.ndarray, n_init: int, random_seed: int) -> tuple[GaussianHMM, float]:
    rng = np.random.RandomState(random_seed)
    best_model, best_ll = None, -np.inf
    for _ in range(max(1, n_init)):
        seed_i = int(rng.randint(0, 2**31 - 1))
        m = GaussianHMM(n_components=N_STATES, random_state=seed_i, **DEFAULT_HMM_KWARGS)
        m.fit(X)
        try:
            ll = float(m.score(X))
        except Exception:
            continue
        if ll > best_ll:
            best_ll, best_model = ll, m
    if best_model is None:
        raise RuntimeError("All HMM fits failed.")
    return best_model, best_ll


@dataclass
class FitMetadata:
    """Provenance recorded alongside the fitted model."""

    train_start: pd.Timestamp
    train_end: pd.Timestamp
    n_train_rows: int
    embargo_weeks: int
    n_init_restarts: int
    train_log_likelihood: float
    feature_columns: list[str] = field(default_factory=lambda: list(FEATURE_COLUMNS))
    state_names: dict[int, str] = field(default_factory=lambda: dict(STATE_NAMES))
    version: str = ARTIFACT_VERSION

    def to_dict(self) -> dict:
        return {
            "train_start":          str(pd.Timestamp(self.train_start).date()),
            "train_end":            str(pd.Timestamp(self.train_end).date()),
            "n_train_rows":         int(self.n_train_rows),
            "embargo_weeks":        int(self.embargo_weeks),
            "n_init_restarts":      int(self.n_init_restarts),
            "train_log_likelihood": float(self.train_log_likelihood),
            "feature_columns":      list(self.feature_columns),
            "state_names":          {int(k): v for k, v in self.state_names.items()},
            "version":              self.version,
        }


class RegimeOverlay:
    """Pre-trainable HMM regime overlay for the momentum strategy.

    Use::

        overlay = RegimeOverlay()
        overlay.fit(score, ctc_rets, benchmark_close,
                    top_ret, bot_ret, bench_ret,
                    train_end="2024-12-31")
        overlay.save("hmm_overlay/artifacts/regime_target_b_v1.joblib")

        # Later, in a research or live notebook
        overlay = RegimeOverlay.load("hmm_overlay/artifacts/regime_target_b_v1.joblib")
        regime_df = overlay.predict(score_new, ctc_rets_new, benchmark_close_new)
    """

    def __init__(self) -> None:
        self._scaler: RobustScaler | None = None
        self._hmm: GaussianHMM | None = None
        self._raw_to_ordered: dict[int, int] = {}
        self._train_features: pd.DataFrame | None = None  # cached SCALED train rows
        self._meta: FitMetadata | None = None

    # ── Properties ────────────────────────────────────────────────────────────
    @property
    def is_fitted(self) -> bool:
        return self._hmm is not None and self._scaler is not None and self._train_features is not None

    @property
    def metadata(self) -> FitMetadata:
        self._require_fitted()
        return self._meta  # type: ignore[return-value]

    @property
    def train_end_date(self) -> pd.Timestamp:
        return self.metadata.train_end

    # ── Fit ───────────────────────────────────────────────────────────────────
    def fit(
        self,
        score: pd.DataFrame,
        ctc_rets: pd.DataFrame,
        benchmark_close: pd.Series,
        top_ret: pd.Series,
        bot_ret: pd.Series,
        bench_ret: pd.Series,
        train_end: pd.Timestamp | str,
        *,
        embargo_weeks: int = 8,
        n_init_restarts: int = 15,
        random_seed: int = 42,
        feature_overrides: pd.DataFrame | None = None,
    ) -> "RegimeOverlay":
        """Train scaler + HMM + state-label map; cache scaled train features.

        Parameters
        ----------
        score, ctc_rets, benchmark_close
            Inputs for `compute_features` (per-stock score panel, per-stock
            close-to-close weekly returns, benchmark close series).
        top_ret, bot_ret, bench_ret
            Weekly returns of the top sleeve, bottom sleeve, and benchmark.
            Used only to build the Target B composite for state labelling.
        train_end
            Last signal date (inclusive) included in the fit.  Rows beyond
            this date are ignored at fit time.
        embargo_weeks
            Number of trailing train rows excluded from state labelling, so
            the 4-week forward composite never reaches outside the train
            window.  Default 8 (= 4-week horizon + 4-week buffer).
        n_init_restarts
            Random restarts of the HMM EM; the highest-LL fit is kept.
        feature_overrides
            Pre-computed feature DataFrame matching FEATURE_COLUMNS.  If
            provided, `score`/`ctc_rets`/`benchmark_close` are still used as
            the canonical signal-date index but feature computation is
            skipped.  Useful when caller already has features cached.
        """
        train_end = pd.Timestamp(train_end)

        feats = (
            feature_overrides[FEATURE_COLUMNS]
            if feature_overrides is not None
            else compute_features(score, ctc_rets, benchmark_close)
        )
        feats = feats.loc[feats.index <= train_end].dropna()
        if len(feats) < 80:
            raise ValueError(
                f"Need at least 80 fit-eligible feature rows; got {len(feats)} "
                f"with train_end={train_end.date()}."
            )

        target_b = build_target_b(top_ret, bot_ret, bench_ret)
        target_b = target_b.loc[target_b.index <= train_end]

        scaler = RobustScaler().fit(feats.values)
        X_train = scaler.transform(feats.values)

        hmm, best_ll = _fit_hmm(X_train, n_init=n_init_restarts, random_seed=random_seed)
        filtered = _causal_filtered_probs(hmm, X_train)
        raw_states = np.argmax(filtered, axis=1)

        train_idx = feats.index
        if embargo_weeks > 0 and len(train_idx) > embargo_weeks:
            embargoed_idx = train_idx[:-embargo_weeks]
        else:
            embargoed_idx = train_idx

        state_series = pd.Series(raw_states, index=train_idx, name="raw_state")
        joined = state_series.loc[state_series.index.isin(embargoed_idx)].to_frame()
        joined = joined.join(target_b.rename("tgt"), how="inner").dropna()
        if joined["raw_state"].nunique() < N_STATES:
            raise RuntimeError(
                "State labelling underdetermined: not all HMM states observed "
                "in the embargoed train slice.  Increase training data or "
                "reduce embargo_weeks."
            )
        mean_by_state = joined.groupby("raw_state")["tgt"].mean().sort_values()
        raw_to_ordered = {int(raw): ordered for ordered, raw in enumerate(mean_by_state.index)}

        self._scaler = scaler
        self._hmm = hmm
        self._raw_to_ordered = raw_to_ordered
        self._train_features = pd.DataFrame(
            X_train, index=train_idx, columns=FEATURE_COLUMNS
        )
        self._meta = FitMetadata(
            train_start=train_idx.min(),
            train_end=train_end,
            n_train_rows=len(train_idx),
            embargo_weeks=embargo_weeks,
            n_init_restarts=n_init_restarts,
            train_log_likelihood=best_ll,
        )
        return self

    # ── Predict ───────────────────────────────────────────────────────────────
    def predict(
        self,
        score: pd.DataFrame | None = None,
        ctc_rets: pd.DataFrame | None = None,
        benchmark_close: pd.Series | None = None,
        *,
        features: pd.DataFrame | None = None,
        allow_inside_train: bool = False,
    ) -> pd.DataFrame:
        """Return causal regime probs + hard regime for post-train signal dates.

        Either supply the raw inputs (`score`, `ctc_rets`, `benchmark_close`)
        and let the overlay compute features, or pass a pre-computed
        `features` DataFrame directly.

        Returns
        -------
        DataFrame indexed by signal date with columns:
            weak_momentum_prob, choppy_momentum_prob, strong_momentum_prob,
            regime_int, regime
        Only rows strictly after `train_end_date` are returned by default;
        set `allow_inside_train=True` to include train-period rows (diagnostic
        only — these were used to fit the model).
        """
        self._require_fitted()

        if features is None:
            if score is None or ctc_rets is None or benchmark_close is None:
                raise ValueError("Provide either `features` or all of "
                                 "`score`, `ctc_rets`, `benchmark_close`.")
            features = compute_features(score, ctc_rets, benchmark_close)

        missing = [c for c in FEATURE_COLUMNS if c not in features.columns]
        if missing:
            raise ValueError(f"`features` is missing required columns: {missing}")

        features = features[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).dropna()
        if len(features) == 0:
            return self._empty_prediction_frame()

        scaled_new = pd.DataFrame(
            self._scaler.transform(features.values),
            index=features.index,
            columns=FEATURE_COLUMNS,
        )

        train_end = self.train_end_date
        if allow_inside_train:
            new_rows = scaled_new
        else:
            new_rows = scaled_new.loc[scaled_new.index > train_end]
        if len(new_rows) == 0:
            return self._empty_prediction_frame()

        train_scaled = self._train_features  # type: ignore[union-attr]
        # Drop any new rows that overlap the train index to avoid duplicate
        # timestamps in the combined sequence.
        new_rows = new_rows.loc[~new_rows.index.isin(train_scaled.index)]
        full = pd.concat([train_scaled, new_rows]).sort_index()

        filtered = _causal_filtered_probs(self._hmm, full.values)  # type: ignore[arg-type]

        out = pd.DataFrame(index=full.index)
        for raw_s, ordered in self._raw_to_ordered.items():
            out[f"{STATE_NAMES[ordered]}_prob"] = filtered[:, raw_s]
        # Guard against any state missing from the label map.
        for name in STATE_NAMES.values():
            col = f"{name}_prob"
            if col not in out.columns:
                out[col] = 0.0

        prob_cols = [f"{STATE_NAMES[i]}_prob" for i in range(N_STATES)]
        out = out[prob_cols]
        out["regime_int"] = out[prob_cols].values.argmax(axis=1).astype(int)
        out["regime"] = out["regime_int"].map(STATE_NAMES)

        if allow_inside_train:
            return out
        return out.loc[out.index > train_end]

    # ── Persistence ───────────────────────────────────────────────────────────
    def save(self, path: str | Path) -> Path:
        self._require_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "version":         ARTIFACT_VERSION,
            "scaler":          self._scaler,
            "hmm":             self._hmm,
            "raw_to_ordered":  self._raw_to_ordered,
            "train_features":  self._train_features,
            "metadata":        self._meta.to_dict() if self._meta else {},
        }
        joblib.dump(bundle, path)
        sidecar = path.with_suffix(path.suffix + ".json")
        with open(sidecar, "w") as f:
            json.dump(bundle["metadata"], f, indent=2)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "RegimeOverlay":
        bundle = joblib.load(path)
        version = bundle.get("version", "unknown")
        if version != ARTIFACT_VERSION:
            raise ValueError(
                f"Artifact version mismatch: expected {ARTIFACT_VERSION}, got {version}. "
                f"Re-train the overlay with this codebase before using."
            )
        obj = cls()
        obj._scaler = bundle["scaler"]
        obj._hmm = bundle["hmm"]
        obj._raw_to_ordered = {int(k): int(v) for k, v in bundle["raw_to_ordered"].items()}
        obj._train_features = bundle["train_features"]
        m = bundle["metadata"]
        obj._meta = FitMetadata(
            train_start          = pd.Timestamp(m["train_start"]),
            train_end            = pd.Timestamp(m["train_end"]),
            n_train_rows         = int(m["n_train_rows"]),
            embargo_weeks        = int(m["embargo_weeks"]),
            n_init_restarts      = int(m["n_init_restarts"]),
            train_log_likelihood = float(m["train_log_likelihood"]),
            feature_columns      = list(m.get("feature_columns", FEATURE_COLUMNS)),
            state_names          = {int(k): v for k, v in m.get("state_names", STATE_NAMES).items()},
            version              = m.get("version", ARTIFACT_VERSION),
        )
        return obj

    # ── Internal ──────────────────────────────────────────────────────────────
    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("RegimeOverlay is not fitted.  Call fit() or load() first.")

    @staticmethod
    def _empty_prediction_frame() -> pd.DataFrame:
        cols = [f"{STATE_NAMES[i]}_prob" for i in range(N_STATES)] + ["regime_int", "regime"]
        return pd.DataFrame(columns=cols)
