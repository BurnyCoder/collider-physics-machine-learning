"""Physical interpretability diagnostics, mass-sculpting audit, linear probes, and boost tests.

Global context:
    Implements local variants of diagnostics in `reports/preregistration.md` §§2–3:
      1. Jet kinematic observables (`m_J`, `p_T`, `eta`, multiplicity `N`, and N-subjettiness
         `tau_1, tau_2, tau_3, tau_21, tau_32` per Thaler & Van Tilburg 2011, arXiv:1011.2268).
      2. Final-layer `h_s` Ridge linear probes (`arXiv:2606.21790` Table 3) fitted on `val`
         and evaluated on `test` to measure physical substructure encoding.
      3. Three-part mass-sculpting audit (Top settings below, QG uses a separate range):
           - Block estimate of distance correlation from U-centered covariance terms
             computed over the label-zero subset. Its interpretation depends on the control.
           - `eps_S = 0.50` Jensen-Shannon Divergence `JSD` on 20 bins over `[0, 300]` GeV.
           - Mass-windowed (`m_J in [140, 210]` GeV) `R_50` and `R_30`.
      4. Numerical Lorentz-boost stress test (`gamma in {1.0, 1.5, 2.0, 3.0, 5.0}`).

References:
    - Thaler & Van Tilburg (2011), Identifying Boosted Objects with N-subjettiness, arXiv:1011.2268
    - Szekely & Rizzo (2014), Partial distance correlation with methods for dissimilarities, Ann. Stat.
    - Kasieczka & Shih (2020), Robust Jet Classifiers through Distance Correlation,
      https://doi.org/10.1103/PhysRevLett.125.122001
    - Agarwal, Khare, Kumar (2026), What Do Lorentz-Equivariant Jet Taggers Learn?, https://arxiv.org/abs/2606.21790
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.distance import cdist, jensenshannon
from scipy.special import log_expit
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import column_or_1d

from collider_ml.evaluation.metrics import (
    _observed,
    background_rejection_at_tpr,
    logits_to_log_odds_np,
    logits_to_probs_np,
)


def _compute_tau_n_single_jet(pt: np.ndarray, eta: np.ndarray, phi: np.ndarray, r0: float = 0.8) -> tuple[float, float, float]:
    """Compute approximate 1-, 2-, and 3-subjettiness (`tau_1, tau_2, tau_3`) for one jet.

    Local explanation:
        Finds 1, 2, and 3 axes via local pT-weighted k-means in eta and centered phi
        (greedy pT times separation seeding, then 5 Lloyd refinement iterations),
        then evaluates `tau_N = sum_i p_{T,i} min_k DeltaR(i, k) / (sum_i p_{T,i} * R0)`.
    Ref: Thaler & Van Tilburg, https://arxiv.org/pdf/1011.2268#page=4,
    Eqs. (2.1)–(2.2). The local axes differ from their exclusive kT prescription.
    """
    n_part = len(pt)
    denom = float(np.sum(pt) * r0)
    if n_part == 0 or denom <= 1e-12:
        return 0.0, 0.0, 0.0

    # Center phi relative to pT-weighted mean to avoid branch-cut wraparound inside a jet
    phi0 = float(np.arctan2(np.sum(pt * np.sin(phi)), np.sum(pt * np.cos(phi))))
    dphi = (phi - phi0 + np.pi) % (2.0 * np.pi) - np.pi
    coords = np.stack([eta, dphi], axis=-1)  # (N, 2)
    order = np.argsort(-pt)

    taus: list[float] = []
    for k in (1, 2, 3):
        if n_part <= k:
            taus.append(0.0)
            continue
        # Greedy farthest-pT initialization for reproducible, high-pT subjet axes
        seeds = [int(order[0])]
        while len(seeds) < k:
            d_min = np.min(cdist(coords, coords[seeds]), axis=1)
            scores = pt * d_min
            scores[seeds] = -1.0
            seeds.append(int(np.argmax(scores)))
        centers = coords[seeds].copy()

        # 5 iterations of pT-weighted Lloyd refinement
        for _ in range(5):
            dists = cdist(coords, centers)  # (N, k)
            assign = np.argmin(dists, axis=1)
            for c_idx in range(k):
                members = assign == c_idx
                if np.any(members):
                    w = pt[members]
                    w_sum = float(np.sum(w))
                    if w_sum > 1e-12:
                        centers[c_idx] = np.sum(coords[members] * w[:, None], axis=0) / w_sum

        min_dr = np.min(cdist(coords, centers), axis=1)
        taus.append(float(np.sum(pt * min_dr) / denom))

    return taus[0], taus[1], taus[2]


def compute_jet_observables(
    fourmomenta: np.ndarray,
    valid_mask: np.ndarray,
    compute_nsubjettiness: bool = True,
    max_jets_nsub: int | None = None,
    r0: float = 0.8,
) -> dict[str, np.ndarray]:
    """Compute jet-level physical observables from constituent 4-momenta `(N_jets, N_part, 4)`.

    Local explanation:
        Uses anti-kT clustering radius `r0` (`0.8` for Top Tagging / JetClass; `0.4` for QG_exp)
        in the N-subjettiness denominator `sum_i p_{T,i} * r0`.
    Returns dict with `jet_mass`, `jet_pt`, `jet_eta`, `multiplicity`, and optionally
    `tau1`, `tau2`, `tau3`, `tau21`, `tau32`.
    """
    p = np.asarray(fourmomenta, dtype=np.float64)
    m = np.asarray(valid_mask, dtype=bool)
    p_masked = p * m[..., None]

    jet_p4 = np.sum(p_masked, axis=1)  # (N_jets, 4)
    e = jet_p4[:, 0]
    px, py, pz = jet_p4[:, 1], jet_p4[:, 2], jet_p4[:, 3]
    jet_m2 = np.maximum(e * e - (px * px + py * py + pz * pz), 0.0)
    jet_mass = np.sqrt(jet_m2)
    jet_pt = np.sqrt(np.maximum(px * px + py * py, 1e-12))
    jet_p = np.sqrt(np.maximum(px * px + py * py + pz * pz, 1e-12))
    jet_eta = 0.5 * np.log(np.clip(jet_p + pz, 1e-9, None) / np.clip(jet_p - pz, 1e-9, None))
    multiplicity = np.sum(m, axis=1).astype(np.float64)

    out: dict[str, np.ndarray] = {
        "jet_mass": jet_mass,
        "jet_pt": jet_pt,
        "jet_eta": jet_eta,
        "multiplicity": multiplicity,
    }

    if compute_nsubjettiness:
        n_jets = len(jet_mass) if max_jets_nsub is None else min(len(jet_mass), max_jets_nsub)
        tau1 = np.zeros(n_jets, dtype=np.float64)
        tau2 = np.zeros(n_jets, dtype=np.float64)
        tau3 = np.zeros(n_jets, dtype=np.float64)
        for i in range(n_jets):
            vi = m[i]
            pi = p[i, vi]
            pt_i = np.sqrt(np.maximum(pi[:, 1] ** 2 + pi[:, 2] ** 2, 1e-12))
            p_abs = np.sqrt(np.maximum(pi[:, 1] ** 2 + pi[:, 2] ** 2 + pi[:, 3] ** 2, 1e-12))
            eta_i = 0.5 * np.log(np.clip(p_abs + pi[:, 3], 1e-9, None) / np.clip(p_abs - pi[:, 3], 1e-9, None))
            phi_i = np.arctan2(pi[:, 2], pi[:, 1])
            tau1[i], tau2[i], tau3[i] = _compute_tau_n_single_jet(pt_i, eta_i, phi_i, r0=r0)
        out["tau1"] = tau1
        out["tau2"] = tau2
        out["tau3"] = tau3
        out["tau21"] = tau2 / np.maximum(tau1, 1e-6)
        out["tau32"] = tau3 / np.maximum(tau2, 1e-6)
    return out


def block_distance_correlation(
    x: np.ndarray,
    y: np.ndarray,
    block_size: int = 2000,
    max_blocks: int = 25,
    seed: int = 42,
) -> dict[str, float | None]:
    """Estimate distance correlation from unbiased squared covariance terms.

    Only the squared covariance terms are unbiased. Clipping, normalization
    and the square root are nonlinear. Dispersion requires multiple blocks.
    https://dcor.readthedocs.io/en/latest/theory.html

    Global context:
        Measures nonlinear statistical dependence between classifier score `s` and QCD jet mass
        `m_J` across large QCD samples (`N = 200k`) without O(N^2) memory overflow by averaging
        the unbiased U-statistic `dCov^2_U` over disjoint random blocks of size `block_size`.

    Ref: Székely & Rizzo (2014), https://arxiv.org/pdf/1310.2926#page=5,
    Definition 2 and Proposition 1, Eqs. (3.1)–(3.2).
    """
    x_arr = column_or_1d(_observed(x), dtype=np.float64)
    y_arr = column_or_1d(_observed(y), dtype=np.float64)
    n = len(x_arr)
    if n != len(y_arr) or not np.isfinite(x_arr).all() or not np.isfinite(y_arr).all():
        raise ValueError("Distance correlation requires finite paired samples")
    if (
        not isinstance(block_size, (int, np.integer)) or block_size < 4
        or not isinstance(max_blocks, (int, np.integer)) or max_blocks < 1
    ):
        raise ValueError("U-centering requires blocks of at least four observations")
    if n < 10:
        return {"dcorr": None, "dcorr_se": None, "n_used": 0, "n_blocks": 0}

    def safe_scale(v):
        # Distance correlation is scale invariant. Rescale numerical extremes before
        # squaring distances, keeping ordinary input arithmetic unchanged.
        scale = np.max(np.abs(v))
        return v / scale if 0 < scale < 1e-10 or scale > 1e50 else v

    x_arr, y_arr = safe_scale(x_arr), safe_scale(y_arr)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    eff_block = min(block_size, n)
    n_blocks = min(max_blocks, max(1, n // eff_block))

    xy_list: list[float] = []
    xx_list: list[float] = []
    yy_list: list[float] = []
    for b in range(n_blocks):
        idx = perm[b * eff_block : (b + 1) * eff_block]
        xb = x_arr[idx]
        yb = y_arr[idx]
        m = len(xb)
        a = np.abs(xb[:, None] - xb[None, :])
        bm = np.abs(yb[:, None] - yb[None, :])

        # U-centering (zero diagonal, unbiased finite-sample distance covariance)
        a_row = a.sum(axis=1, keepdims=True)
        a_tot = a.sum()
        A = a - a_row / (m - 2) - a_row.T / (m - 2) + a_tot / ((m - 1) * (m - 2))
        np.fill_diagonal(A, 0.0)

        b_row = bm.sum(axis=1, keepdims=True)
        b_tot = bm.sum()
        B = bm - b_row / (m - 2) - b_row.T / (m - 2) + b_tot / ((m - 1) * (m - 2))
        np.fill_diagonal(B, 0.0)

        denom_u = m * (m - 3)
        xy_list.append(float(np.sum(A * B) / denom_u))
        xx_list.append(float(np.sum(A * A) / denom_u))
        yy_list.append(float(np.sum(B * B) / denom_u))

    # Pool squared covariance estimates before taking a clipped square root.
    xy_arr = np.asarray(xy_list, dtype=np.float64)
    xx_arr = np.asarray(xx_list, dtype=np.float64)
    yy_arr = np.asarray(yy_list, dtype=np.float64)

    def _dcorr_from_means(m_xy: float, m_xx: float, m_yy: float) -> float:
        if m_xx > 0 and m_yy > 0:
            return float(np.sqrt(np.clip(max(m_xy, 0.0) / np.sqrt(m_xx * m_yy), 0.0, 1.0)))
        return 0.0

    point_est = _dcorr_from_means(float(xy_arr.mean()), float(xx_arr.mean()), float(yy_arr.mean()))
    if len(xy_arr) > 1:
        # Leave-one-block-out jackknife standard error
        k = len(xy_arr)
        jk = np.array(
            [
                _dcorr_from_means(
                    float((xy_arr.sum() - xy_arr[i]) / (k - 1)),
                    float((xx_arr.sum() - xx_arr[i]) / (k - 1)),
                    float((yy_arr.sum() - yy_arr[i]) / (k - 1)),
                )
                for i in range(k)
            ]
        )
        se = float(np.sqrt(((k - 1) / float(k)) * np.sum((jk - jk.mean()) ** 2)))
    else:
        se = None
    return {
        "dcorr": point_est,
        "dcorr_se": se,
        "n_used": int(n_blocks * eff_block),
        "n_blocks": int(n_blocks),
    }


# Backward-compatible import for archived scripts. The name describes only U-centering.
unbiased_distance_correlation = block_distance_correlation


def _median_probability_logit(z):
    """Represent the median probability in log odds even when a sigmoid rounds to one.

    For two central probabilities p and q, the odds of their average equal
    (p+q)/((1-p)+(1-q)). Compute each sum in log space before subtraction.
    https://numpy.org/doc/stable/reference/generated/numpy.logaddexp.html
    """
    left, right = (len(z) - 1) // 2, len(z) // 2
    middle = np.partition(z, (left, right))[[left, right]]
    if middle[0] == middle[1]:
        return float(middle[0])
    log_pos = -np.logaddexp(0.0, -middle)
    log_neg = -np.logaddexp(0.0, middle)
    return float(np.logaddexp.reduce(log_pos) - np.logaddexp.reduce(log_neg))


def _probability_coordinates(z, probability):
    """Preserve pairwise probability distances up to a common scale near saturation.

    Distance correlation is unchanged by translation and nonzero rescaling.
    For a = min(z), b = max(z), sigmoid s, use the identity
    (s(z) - s(a)) / (s(-a) s(b)) = s(z) / s(b) * (1 - exp(a-z)).
    log_expit and expm1 avoid a rounded probability difference of zero.
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_expit.html
    https://numpy.org/doc/stable/reference/generated/numpy.expm1.html
    """
    if np.ptp(probability) > np.sqrt(np.finfo(float).eps):
        return probability
    return np.exp(log_expit(z) - log_expit(z.max())) * -np.expm1(z.min() - z)


def compute_mass_sculpting_audit(
    y_true: np.ndarray,
    logits: np.ndarray,
    jet_mass: np.ndarray,
    mass_window: tuple[float, float] | None = (140.0, 210.0),
    jsd_bins: int = 20,
    jsd_range: tuple[float, float] = (0.0, 300.0),
) -> dict[str, Any]:
    """Measure score dependence, inclusive-to-passing mass distortion and in-window ranking.

    Local explanation:
        1. `qcd_dcorr`: Block estimate of dependence between raw signal probability and background mass.
        2. `qcd_jsd_eps50`: Base-2 Jensen-Shannon Divergence (`[0, 1]`) between background jets passing
           the `eps_S = 0.50` signal cut and inclusive background jets across `jsd_bins` over `jsd_range`.
        3. `mass_window_r50` / `mass_window_r30`: Background rejection restricted strictly to `mass_window`
           (`[140, 210]` GeV for Top, exploratory `[25, 55]` GeV for QG_exp), returning `None` (never bare
           JSON `NaN`) when fewer than 21 jets or only one class falls inside the window.
    """
    y = column_or_1d(_observed(y_true))
    z = logits_to_log_odds_np(logits)
    mass = column_or_1d(_observed(jet_mass), dtype=np.float64)
    if (
        y.shape != z.shape or y.shape != mass.shape
        or not np.isin(y, [0, 1]).all() or not np.isfinite(z).all() or not np.isfinite(mass).all()
        or jsd_bins < 1 or not np.isfinite(jsd_range).all() or jsd_range[1] <= jsd_range[0]
        or (mass_window is not None and (
            not np.isfinite(mass_window).all() or mass_window[1] <= mass_window[0]
        ))
    ):
        raise ValueError("Invalid binary mass audit inputs or histogram settings")
    probs = logits_to_probs_np(logits)
    score = probs if probs.ndim == 1 else probs[:, 1]

    qcd_mask = y == 0
    sig_mask = y == 1
    # Window membership is observable even when only one class is present.
    in_win = None if mass_window is None else (mass >= mass_window[0]) & (mass <= mass_window[1])
    n_win = 0 if in_win is None else int(in_win.sum())
    if not np.any(qcd_mask) or not np.any(sig_mask):
        return {
            "qcd_dcorr": None,
            "qcd_dcorr_se": None,
            "qcd_jsd_eps50": None,
            "qcd_pass_count_eps50": 0,
            "mass_window_gev": list(mass_window) if mass_window is not None else None,
            "mass_window_n_jets": n_win,
            "mass_window_r50": None,
            "mass_window_r30": None,
        }
    coordinates = _probability_coordinates(z[qcd_mask], score[qcd_mask])
    dcorr_res = block_distance_correlation(coordinates, mass[qcd_mask])

    # Determine signal-efficiency = 0.50 score threshold on signal jets
    thr_50 = _median_probability_logit(z[sig_mask])
    qcd_pass = qcd_mask & (z >= thr_50)
    hist_all, _ = np.histogram(mass[qcd_mask], bins=jsd_bins, range=jsd_range)
    hist_pass, _ = np.histogram(mass[qcd_pass], bins=jsd_bins, range=jsd_range)
    if int(np.sum(hist_pass)) == 0 or int(np.sum(hist_all)) == 0:
        jsd_eps50: float | None = None
    else:
        p_all = (hist_all.astype(np.float64) + 1e-12) / float(np.sum(hist_all))
        p_pass = (hist_pass.astype(np.float64) + 1e-12) / float(np.sum(hist_pass))
        # scipy.spatial.distance.jensenshannon returns sqrt(JSD); square it for standard JSD in [0, 1]
        jsd_eps50 = float(jensenshannon(p_pass, p_all, base=2.0) ** 2)

    # Mass-windowed discrimination inside the dataset-appropriate core mass band
    if in_win is not None:
        has_both = n_win > 20 and np.any(y[in_win] == 0) and np.any(y[in_win] == 1)
        r50_win: float | None = background_rejection_at_tpr(y[in_win], z[in_win], 0.50) if has_both else None
        r30_win: float | None = background_rejection_at_tpr(y[in_win], z[in_win], 0.30) if has_both else None
    else:
        r50_win = None
        r30_win = None

    return {
        "qcd_dcorr": dcorr_res["dcorr"],
        "qcd_dcorr_se": dcorr_res["dcorr_se"],
        "qcd_jsd_eps50": jsd_eps50,
        "qcd_pass_count_eps50": int(np.sum(qcd_pass)),
        "mass_window_gev": list(mass_window) if mass_window is not None else None,
        "mass_window_n_jets": n_win,
        "mass_window_r50": r50_win,
        "mass_window_r30": r30_win,
    }


def probe_targets(ds, limit: int, r0: float) -> dict[str, np.ndarray]:
    """Pad only the same canonical rows that contribute frozen representations."""
    slices = [ds.get_p4_slice(i) for i in range(min(len(ds), limit))]
    width = max((len(a) for a in slices), default=1)
    p4 = np.zeros((len(slices), width, 4), dtype=np.float32)
    mask = np.zeros((len(slices), width), dtype=bool)
    for i, particles in enumerate(slices):
        p4[i, :len(particles)] = particles
        mask[i, :len(particles)] = True
    return compute_jet_observables(p4, mask, max_jets_nsub=min(2000, limit), r0=r0)


def run_linear_probes(
    val_features: np.ndarray,
    val_observables: dict[str, np.ndarray],
    test_features: np.ndarray,
    test_observables: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Fit Ridge linear probes on frozen `val` `h_s` embeddings and score `R^2` on `test` observables.

    Global context:
        Inspired by Agarwal, Khare, Kumar (2026, arXiv:2606.21790 Table 3), with local axes and subsets, to test
        whether coupled vector-scalar MLPs and rest-frame Lund biases raise final-layer scalar
        encoding of `m_J`, `N`, `tau_1/2/3`, `tau_21`, `tau_32`, and `eta`.
    """
    scaler = StandardScaler()
    x_val = scaler.fit_transform(np.asarray(val_features, dtype=np.float64))
    x_test = scaler.transform(np.asarray(test_features, dtype=np.float64))

    alphas = np.logspace(-3, 4, 15)
    results: dict[str, dict[str, float]] = {}
    for name, y_val_raw in val_observables.items():
        if name not in test_observables:
            continue
        y_val = np.asarray(y_val_raw, dtype=np.float64)
        y_test = np.asarray(test_observables[name], dtype=np.float64)
        n_v = min(len(x_val), len(y_val))
        n_t = min(len(x_test), len(y_test))
        if n_v < 20 or n_t < 20:
            continue
        reg = RidgeCV(alphas=alphas)
        reg.fit(x_val[:n_v], y_val[:n_v])
        pred = reg.predict(x_test[:n_t])
        results[name] = {
            "r2": float(r2_score(y_test[:n_t], pred)),
            "best_alpha": float(reg.alpha_),
            "n_val": int(n_v),
            "n_test": int(n_t),
        }
    return results
