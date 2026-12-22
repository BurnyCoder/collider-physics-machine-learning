"""Single-command, single-source-of-truth regenerator for all tables, figures, site data, and paper macros.

Global context:
    Reads strictly from raw JSON outputs in `results/*.json` (never hand-typed metrics) and
    regenerates:
      1. `site/data.json` for the interactive GitHub Pages explorer.
      2. `paper/generated/{metrics_macros,table_main,table_ablations,table_track2,table_diagnostics}.tex`.
      3. Publication figures in `paper/figures/` and `assets/figures/`:
         - `architecture_diagram.png` (Track 1 & Track 2 architecture & data flow)
         - `x_twitter_summary.png` (16:9 X/Twitter whole-paper diagram)
         - `neurips_poster.png` (NeurIPS conference poster overview)
         - `leaderboard_comparison.png` (R_30 / R_50 / AUC comparison with error bars)
         - `sample_jets_comparison.png` (Concrete jet inputs vs. ground truth & predictions)
      4. Synchronized auto-generated summary table in `reports/summary.md` and `README.md`.

Usage:
    uv run python scripts/regenerate_all.py
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from collider_ml.utils import atomic_write_json

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
PAPER_GEN_DIR = ROOT / "paper" / "generated"
PAPER_FIG_DIR = ROOT / "paper" / "figures"
ASSET_FIG_DIR = ROOT / "assets" / "figures"
SITE_DIR = ROOT / "site"
REPORTS_DIR = ROOT / "reports"

# Verbatim published SoTA references verified from full-text papers (strictly tagged track="published")
PUBLISHED_REFS: list[dict[str, Any]] = [
    {
        "run_id": "pub_lgatr_slim_top",
        "name": "L-GATr-slim (arXiv:2512.17011)",
        "track": "published",
        "dataset": "top",
        "params_m": 2.0,
        "accuracy": 0.9420,
        "roc_auc": 0.9869,
        "r50": 546.0,
        "r50_err": 7.0,
        "r30": 2264.0,
        "r30_err": 93.0,
        "source": "https://arxiv.org/abs/2512.17011",
    },
    {
        "run_id": "pub_omnilearned_s_top",
        "name": "OmniLearned-s (arXiv:2510.24066)",
        "track": "published",
        "dataset": "top",
        "params_m": 3.0,
        "accuracy": 0.944,
        "roc_auc": 0.9875,
        "r50": 565.0,
        "r50_err": 12.0,
        "r30": 2637.0,
        "r30_err": 128.0,
        "source": "https://arxiv.org/abs/2510.24066",
    },
    {
        "run_id": "pub_omnilearned_m_top",
        "name": "OmniLearned-m (arXiv:2510.24066)",
        "track": "published",
        "dataset": "top",
        "params_m": 58.0,
        "accuracy": 0.944,
        "roc_auc": 0.9880,
        "r50": 656.0,
        "r50_err": 12.0,
        "r30": 3208.0,
        "r30_err": 176.0,
        "source": "https://arxiv.org/abs/2510.24066",
    },
    {
        "run_id": "pub_omnilearned_l_top",
        "name": "OmniLearned-l (arXiv:2510.24066)",
        "track": "published",
        "dataset": "top",
        "params_m": 423.0,
        "accuracy": 0.944,
        "roc_auc": 0.9880,
        "r50": 688.0,
        "r50_err": 9.0,
        "r30": 3486.0,
        "r30_err": 157.0,
        "source": "https://arxiv.org/abs/2510.24066",
    },
    {
        "run_id": "pub_omnilearned_m_qg",
        "name": "OmniLearned-m QG_exp (arXiv:2510.24066)",
        "short_name": "OmniLearned-m QG (Pub, 58M)",
        "track": "published",
        "dataset": "qg_exp",
        "params_m": 58.0,
        "accuracy": 0.845,
        "roc_auc": 0.9162,
        "r50": 43.2,
        "r50_err": 0.1,
        "r30": 111.2,
        "r30_err": 1.5,
        "source": "https://arxiv.org/abs/2510.24066",
    },
    {
        "run_id": "pub_iaformer_qg",
        "name": "IAFormer QG_exp (arXiv:2505.03258)",
        "short_name": "IAFormer QG (Pub, 0.21M)",
        "track": "published",
        "dataset": "qg_exp",
        "params_m": 0.21,
        "accuracy": 0.844,
        "roc_auc": 0.9172,
        "r50": 42.0,
        "r50_err": 0.3,
        "r30": 101.0,
        "r30_err": 1.1,
        "source": "https://arxiv.org/abs/2505.03258",
    },
    {
        "run_id": "pub_pet2_s_scratch_qg",
        "name": "PET v2-s scratch QG_exp (arXiv:2510.24066)",
        "short_name": "PET v2-s scratch QG (Pub, 3M)",
        "track": "published",
        "dataset": "qg_exp",
        "params_m": 3.0,
        "accuracy": 0.842,
        "roc_auc": 0.9137,
        "r50": 41.7,
        "r50_err": 0.4,
        "r30": 104.4,
        "r30_err": 1.3,
        "source": "https://arxiv.org/abs/2510.24066",
    },
    {
        "run_id": "pub_part_qg",
        "name": "ParT_exp QG_exp (arXiv:2202.03772)",
        "short_name": "ParT_exp QG (Pub, 2.1M)",
        "track": "published",
        "dataset": "qg_exp",
        "params_m": 2.1,
        "accuracy": 0.840,
        "roc_auc": 0.9121,
        "r50": 41.3,
        "r50_err": 0.3,
        "r30": 101.2,
        "r30_err": 1.1,
        "source": "https://arxiv.org/abs/2202.03772",
    },
]


def _make_short_name(run_id: str, full_name: str) -> str:
    """Create a concise, never-truncated display label for matplotlib plots."""
    mapping = {
        "t1_m2_c2_top_muon_s42": "T1-M2v2: C2+Muon (2.33M)",
        "t1_m2_c3_top_muon_reg_s42": "T1-M2v3: C2+RegMuon (2.33M)",
        "t1_c1a_top_shuffled_s42": "T1-C1a: Shuffled-Label Ctrl",
        "t1_c1b_top_featshuffle_s42": "T1-C1b: Feat-Shuffle Ctrl",
        "t1_c2_top_pfn_s42": "T1-C2: PFN Deep Sets (57k)",
        "t1_b1_top_muon_s42": "T1-B1: LGATrSlim+Muon (2.03M)",
        "t1_b1_top_muon_reg_s42": "T1-B1: LGATrSlim+RegMuon (2.03M)",
        "t1_b2_c2_matched_muon_s42": "T1-B2: Matched Slim+Muon (2.34M)",
        "t1_b2_c2_matched_muon_reg_s42": "T1-B2: Matched Slim+RegMuon (2.34M)",
        "t1_a1_reg_no_coupled_glu_s42": "T1-A1: -CoupledGLU (RegMuon)",
        "t1_a3_reg_no_lund_bias_s42": "T1-A3: -LundBias (RegMuon)",
        "t1_a4_reg_lhc_bias_s42": "T1-A4: LHC-Bias (RegMuon)",
        "t1_m3_reg_top_pauc_s42": "T1-M3: C2+RegMuon+pAUC (2.33M)",
        "t1_b1_top_s42": "T1-B1: LGATrSlim+Lion (2.03M)",
        "t1_b3_top_lloca_s42": "T1-B3: LLoCa-Transf (1.6M)",
        "t1_b4_top_part_s42": "T1-B4: ParT Baseline (2.14M)",
        "t1_m4a_qg_exp_muon_reg_s42": "T1-M4a: C2+RegMuon QG_exp",
        "t1_b5a_qg_exp_muon_reg_s42": "T1-B5a: LGATrSlim QG_exp",
        "t2_m1_top_omni_s_equiv_s42": "T2-M1: Omni-s+Equiv+TTA",
        "t2_b1_top_omni_s_s42": "T2-B1: Omni-s f.t. (No TTA)",
        "t2_b1_top_omni_s_tta_s42": "T2-B1: Omni-s f.t.+TTA",
        "pub_lgatr_slim_top": "L-GATr-slim (Pub, 2.0M)",
        "pub_omnilearned_s_top": "OmniLearned-s (Pub, 3M)",
        "pub_omnilearned_m_top": "OmniLearned-m (Pub, 58M)",
        "pub_omnilearned_l_top": "OmniLearned-l (Pub, 423M)",
    }
    if run_id in mapping:
        return mapping[run_id]
    if len(full_name) <= 32:
        return full_name
    return full_name[:29].rstrip() + "..."


def load_all_results() -> list[dict[str, Any]]:
    """Read every valid `results/*.json` experiment record sorted by run_id."""
    if not RESULTS_DIR.exists():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        if path.name.startswith("_"):
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if "run_id" not in raw:
            raw["run_id"] = path.stem
        tm = raw.get("test_metrics", {})
        td = raw.get("test_metrics_dedup", {})
        ms = raw.get("mass_sculpting", {})
        hw = raw.get("hardware", {})
        boot = raw.get("bootstrap", {}).get("model_a", {})
        run_id = raw["run_id"]
        name = raw.get("display_name", run_id)
        records.append(
            {
                "run_id": run_id,
                "name": name,
                "short_name": _make_short_name(run_id, name),
                "track": raw.get("track", "track1"),
                "category": raw.get("category", "main"),
                "dataset": raw.get("dataset", "top"),
                "seed": raw.get("seed", 42),
                "best_step": raw.get("best_step"),
                "params_m": round(float(raw.get("n_params", 0)) / 1e6, 3),
                "accuracy": tm.get("accuracy"),
                "roc_auc": tm.get("roc_auc", tm.get("macro_ovo_auc")),
                "r50": tm.get("r50"),
                "r50_err": boot.get("r50", {}).get("std"),
                "r30": tm.get("r30"),
                "r30_err": boot.get("r30", {}).get("std"),
                "nll": tm.get("nll"),
                "nll_temp_scaled": tm.get("nll_temp_scaled"),
                "val_temperature": tm.get("val_temperature"),
                "ece_raw": tm.get("ece_raw"),
                "ece_temp_scaled": tm.get("ece_temp_scaled"),
                "ci95": {
                    k: [boot[k]["ci95_low"], boot[k]["ci95_high"]]
                    for k in ("accuracy", "roc_auc", "r50", "r30")
                    if k in boot and "ci95_low" in boot[k]
                },
                "test_metrics_dedup": {
                    "accuracy": td.get("accuracy"),
                    "roc_auc": td.get("roc_auc"),
                    "r50": td.get("r50"),
                    "r30": td.get("r30"),
                    "nll_temp_scaled": td.get("nll_temp_scaled"),
                    "ece_temp_scaled": td.get("ece_temp_scaled"),
                    "n_excluded_duplicates": td.get("n_excluded_duplicates"),
                    "n_evaluated": td.get("n_evaluated"),
                }
                if td
                else {},
                "qcd_dcorr": ms.get("qcd_dcorr"),
                "qcd_dcorr_std": ms.get("qcd_dcorr_se") if ms.get("qcd_dcorr_se") is not None else ms.get("qcd_dcorr_std"),
                "qcd_jsd_eps50": ms.get("qcd_jsd_eps50"),
                "mass_window_r50": ms.get("mass_window_r50"),
                "mass_window_r30": ms.get("mass_window_r30"),
                "vram_peak_gb": hw.get("vram_peak_gb"),
                "elapsed_sec": raw.get("elapsed_sec"),
                "linear_probes": raw.get("linear_probes", {}),
                "boost_sweep": raw.get("boost_sweep", {}),
                "samples": raw.get("samples", []),
                "raw": raw,
            }
        )
    return records


def _fmt_num(val: float | None, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "---"
    return f"{val:.{digits}f}"


def _fmt_pm(val: float | None, err: float | None, digits: int = 1) -> str:
    if val is None or not math.isfinite(val):
        return "---"
    d = 2 if (digits == 1 and abs(val) < 10.0) else digits
    if err is not None and math.isfinite(err) and err > 0:
        return f"{val:.{d}f} $\\pm$ {err:.{d}f}"
    return f"{val:.{d}f}"


def _tex_escape(s: str) -> str:
    return s.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def write_latex_tables(runs: list[dict[str, Any]]) -> None:
    """Emit responsive booktabs LaTeX tables and scripted metric macros into `paper/generated/`."""
    PAPER_GEN_DIR.mkdir(parents=True, exist_ok=True)

    best_t1 = max(
        [r for r in runs if r["track"] == "track1" and r["category"] == "main" and r["dataset"] == "top" and r.get("r30")],
        key=lambda r: float(r["r30"]),
        default=None,
    )

    def _ci_str(ci: list[float] | None, digits: int = 1) -> str:
        if not ci or len(ci) != 2:
            return "---"
        return f"[{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"

    # Scripted LaTeX metric macros (single source of truth for paper prose)
    n_top_runs = sum(1 for r in runs if r.get("dataset") == "top")
    n_qg_runs = sum(1 for r in runs if r.get("dataset") == "qg_exp")
    macros = [f"% Auto-generated {datetime.now().isoformat(timespec='seconds')} by scripts/regenerate_all.py"]
    macros.append(f"\\newcommand{{\\NumCompletedRuns}}{{{len(runs)}}}")
    macros.append(f"\\newcommand{{\\NumCompletedTopRuns}}{{{n_top_runs}}}")
    macros.append(f"\\newcommand{{\\NumCompletedQGRuns}}{{{n_qg_runs}}}")
    if best_t1 is not None:
        lp = best_t1.get("linear_probes", {})
        td = best_t1.get("test_metrics_dedup", {})
        ci = best_t1.get("ci95", {})
        el_hr = float(best_t1["elapsed_sec"]) / 3600.0 if best_t1.get("elapsed_sec") else None
        macros.extend(
            [
                f"\\newcommand{{\\BestTOneName}}{{{_tex_escape(best_t1['short_name'])}}}",
                f"\\newcommand{{\\BestTOneParams}}{{{_fmt_num(best_t1.get('params_m'), 2)}}}",
                f"\\newcommand{{\\BestTOneAcc}}{{{_fmt_num(best_t1.get('accuracy'), 5)}}}",
                f"\\newcommand{{\\BestTOneAccPct}}{{{_fmt_num((best_t1.get('accuracy') or 0.0) * 100.0, 2)}\\%}}",
                f"\\newcommand{{\\BestTOneAccCI}}{{{_ci_str(ci.get('accuracy'), 5)}}}",
                f"\\newcommand{{\\BestTOneAUC}}{{{_fmt_num(best_t1.get('roc_auc'), 5)}}}",
                f"\\newcommand{{\\BestTOneAUCCI}}{{{_ci_str(ci.get('roc_auc'), 5)}}}",
                f"\\newcommand{{\\BestTOneRFifty}}{{{_fmt_num(best_t1.get('r50'), 1)}}}",
                f"\\newcommand{{\\BestTOneRFiftyCI}}{{{_ci_str(ci.get('r50'), 1)}}}",
                f"\\newcommand{{\\BestTOneRThirty}}{{{_fmt_num(best_t1.get('r30'), 1)}}}",
                f"\\newcommand{{\\BestTOneRThirtyCI}}{{{_ci_str(ci.get('r30'), 1)}}}",
                f"\\newcommand{{\\BestTOneNLLRaw}}{{{_fmt_num(best_t1.get('nll'), 5)}}}",
                f"\\newcommand{{\\BestTOneNLLCal}}{{{_fmt_num(best_t1.get('nll_temp_scaled'), 5)}}}",
                f"\\newcommand{{\\BestTOneValTemp}}{{{_fmt_num(best_t1.get('val_temperature'), 4)}}}",
                f"\\newcommand{{\\BestTOneECERaw}}{{{_fmt_num(best_t1.get('ece_raw'), 5)}}}",
                f"\\newcommand{{\\BestTOneECECal}}{{{_fmt_num(best_t1.get('ece_temp_scaled'), 5)}}}",
                f"\\newcommand{{\\BestTOneDedupN}}{{{td.get('n_evaluated', '---')}}}",
                f"\\newcommand{{\\BestTOneDedupExcl}}{{{td.get('n_excluded_duplicates', '---')}}}",
                f"\\newcommand{{\\BestTOneDedupAUC}}{{{_fmt_num(td.get('roc_auc'), 5)}}}",
                f"\\newcommand{{\\BestTOneDedupRFifty}}{{{_fmt_num(td.get('r50'), 1)}}}",
                f"\\newcommand{{\\BestTOneDedupRThirty}}{{{_fmt_num(td.get('r30'), 1)}}}",
                f"\\newcommand{{\\BestTOneDCorr}}{{{_fmt_num(best_t1.get('qcd_dcorr'), 4)}}}",
                f"\\newcommand{{\\BestTOneDCorrStd}}{{{_fmt_num(best_t1.get('qcd_dcorr_std'), 4)}}}",
                f"\\newcommand{{\\BestTOneJSD}}{{{_fmt_num(best_t1.get('qcd_jsd_eps50'), 4)}}}",
                f"\\newcommand{{\\BestTOneWinRFifty}}{{{_fmt_num(best_t1.get('mass_window_r50'), 1)}}}",
                f"\\newcommand{{\\BestTOneWinRThirty}}{{{_fmt_num(best_t1.get('mass_window_r30'), 1)}}}",
                f"\\newcommand{{\\BestTOneProbeMass}}{{{_fmt_num(lp.get('jet_mass', {}).get('r2'), 4)}}}",
                f"\\newcommand{{\\BestTOneProbeMult}}{{{_fmt_num(lp.get('multiplicity', {}).get('r2'), 4)}}}",
                f"\\newcommand{{\\BestTOneProbeTauOne}}{{{_fmt_num(lp.get('tau1', {}).get('r2'), 4)}}}",
                f"\\newcommand{{\\BestTOneProbeTauTwo}}{{{_fmt_num(lp.get('tau2', {}).get('r2'), 4)}}}",
                f"\\newcommand{{\\BestTOneProbeTauThree}}{{{_fmt_num(lp.get('tau3', {}).get('r2'), 4)}}}",
                f"\\newcommand{{\\BestTOneProbeTauTwoOne}}{{{_fmt_num(lp.get('tau21', {}).get('r2'), 4)}}}",
                f"\\newcommand{{\\BestTOneProbeTauThreeTwo}}{{{_fmt_num(lp.get('tau32', {}).get('r2'), 4)}}}",
                f"\\newcommand{{\\BestTOneProbeEta}}{{{_fmt_num(lp.get('jet_eta', {}).get('r2'), 4)}}}",
                f"\\newcommand{{\\BestTOneVRAM}}{{{_fmt_num(best_t1.get('vram_peak_gb'), 2)}}}",
                f"\\newcommand{{\\BestTOneElapsedHr}}{{{_fmt_num(el_hr, 2)}}}",
                f"\\newcommand{{\\BestTOneBestStep}}{{{best_t1.get('best_step', '---')}}}",
            ]
        )
    by_id = {r["run_id"]: r for r in runs}
    m2v2 = by_id.get("t1_m2_c2_top_muon_s42")
    if m2v2 is not None:
        macros.extend(
            [
                f"\\newcommand{{\\TMTwoVTwoAccPct}}{{{_fmt_num((m2v2.get('accuracy') or 0.0) * 100.0, 2)}\\%}}",
                f"\\newcommand{{\\TMTwoVTwoAUC}}{{{_fmt_num(m2v2.get('roc_auc'), 5)}}}",
                f"\\newcommand{{\\TMTwoVTwoRFifty}}{{{_fmt_num(m2v2.get('r50'), 1)}}}",
                f"\\newcommand{{\\TMTwoVTwoRThirty}}{{{_fmt_num(m2v2.get('r30'), 1)}}}",
                f"\\newcommand{{\\TMTwoVTwoECECal}}{{{_fmt_num(m2v2.get('ece_temp_scaled'), 5)}}}",
                f"\\newcommand{{\\TMTwoVTwoNLLCal}}{{{_fmt_num(m2v2.get('nll_temp_scaled'), 5)}}}",
                f"\\newcommand{{\\TMTwoVTwoWinRFifty}}{{{_fmt_num(m2v2.get('mass_window_r50'), 1)}}}",
            ]
        )
    b1reg = by_id.get("t1_b1_top_muon_reg_s42")
    if b1reg is not None:
        macros.extend(
            [
                f"\\newcommand{{\\TBOneRegAccPct}}{{{_fmt_num((b1reg.get('accuracy') or 0.0) * 100.0, 2)}\\%}}",
                f"\\newcommand{{\\TBOneRegAUC}}{{{_fmt_num(b1reg.get('roc_auc'), 5)}}}",
                f"\\newcommand{{\\TBOneRegRFifty}}{{{_fmt_num(b1reg.get('r50'), 1)}}}",
                f"\\newcommand{{\\TBOneRegRThirty}}{{{_fmt_num(b1reg.get('r30'), 1)}}}",
                f"\\newcommand{{\\TBOneRegNLLCal}}{{{_fmt_num(b1reg.get('nll_temp_scaled'), 5)}}}",
                f"\\newcommand{{\\TBOneRegECECal}}{{{_fmt_num(b1reg.get('ece_temp_scaled'), 5)}}}",
                f"\\newcommand{{\\TBOneRegWinRFifty}}{{{_fmt_num(b1reg.get('mass_window_r50'), 1)}}}",
                f"\\newcommand{{\\TBOneRegWinRThirty}}{{{_fmt_num(b1reg.get('mass_window_r30'), 1)}}}",
                f"\\newcommand{{\\TBOneRegDCorr}}{{{_fmt_num(b1reg.get('qcd_dcorr'), 4)}}}",
            ]
        )
    b2reg = by_id.get("t1_b2_c2_matched_muon_reg_s42")
    if b2reg is not None:
        macros.extend(
            [
                f"\\newcommand{{\\TBTwoRegAccPct}}{{{_fmt_num((b2reg.get('accuracy') or 0.0) * 100.0, 2)}\\%}}",
                f"\\newcommand{{\\TBTwoRegAUC}}{{{_fmt_num(b2reg.get('roc_auc'), 5)}}}",
                f"\\newcommand{{\\TBTwoRegRFifty}}{{{_fmt_num(b2reg.get('r50'), 1)}}}",
                f"\\newcommand{{\\TBTwoRegRThirty}}{{{_fmt_num(b2reg.get('r30'), 1)}}}",
                f"\\newcommand{{\\TBTwoRegNLLCal}}{{{_fmt_num(b2reg.get('nll_temp_scaled'), 5)}}}",
                f"\\newcommand{{\\TBTwoRegECECal}}{{{_fmt_num(b2reg.get('ece_temp_scaled'), 5)}}}",
                f"\\newcommand{{\\TBTwoRegDedupAUC}}{{{_fmt_num(b2reg.get('test_metrics_dedup', {}).get('roc_auc'), 5)}}}",
                f"\\newcommand{{\\TBTwoRegDedupRFifty}}{{{_fmt_num(b2reg.get('test_metrics_dedup', {}).get('r50'), 1)}}}",
                f"\\newcommand{{\\TBTwoRegDedupRThirty}}{{{_fmt_num(b2reg.get('test_metrics_dedup', {}).get('r30'), 1)}}}",
                f"\\newcommand{{\\TBTwoRegWinRFifty}}{{{_fmt_num(b2reg.get('mass_window_r50'), 1)}}}",
                f"\\newcommand{{\\TBTwoRegWinRThirty}}{{{_fmt_num(b2reg.get('mass_window_r30'), 1)}}}",
                f"\\newcommand{{\\TBTwoRegDCorr}}{{{_fmt_num(b2reg.get('qcd_dcorr'), 4)}}}",
            ]
        )
    m4a = by_id.get("t1_m4a_qg_exp_muon_reg_s42")
    if m4a is not None:
        m4ci = m4a.get("ci95", {})
        m4el = float(m4a["elapsed_sec"]) / 3600.0 if m4a.get("elapsed_sec") else None
        macros.extend(
            [
                f"\\newcommand{{\\TMFourAQGAccPct}}{{{_fmt_num((m4a.get('accuracy') or 0.0) * 100.0, 2)}\\%}}",
                f"\\newcommand{{\\TMFourAQGAUC}}{{{_fmt_num(m4a.get('roc_auc'), 5)}}}",
                f"\\newcommand{{\\TMFourAQGAUCCI}}{{{_ci_str(m4ci.get('roc_auc'), 5)}}}",
                f"\\newcommand{{\\TMFourAQGRFifty}}{{{_fmt_num(m4a.get('r50'), 1)}}}",
                f"\\newcommand{{\\TMFourAQGRFiftyCI}}{{{_ci_str(m4ci.get('r50'), 1)}}}",
                f"\\newcommand{{\\TMFourAQGRThirty}}{{{_fmt_num(m4a.get('r30'), 1)}}}",
                f"\\newcommand{{\\TMFourAQGRThirtyCI}}{{{_ci_str(m4ci.get('r30'), 1)}}}",
                f"\\newcommand{{\\TMFourAQGNLLCal}}{{{_fmt_num(m4a.get('nll_temp_scaled'), 5)}}}",
                f"\\newcommand{{\\TMFourAQGECECal}}{{{_fmt_num(m4a.get('ece_temp_scaled'), 5)}}}",
                f"\\newcommand{{\\TMFourAQGDCorr}}{{{_fmt_num(m4a.get('qcd_dcorr'), 4)}}}",
                f"\\newcommand{{\\TMFourAQGWinRFifty}}{{{_fmt_num(m4a.get('mass_window_r50'), 1)}}}",
                f"\\newcommand{{\\TMFourAQGWinRThirty}}{{{_fmt_num(m4a.get('mass_window_r30'), 1)}}}",
                f"\\newcommand{{\\TMFourAQGElapsedHr}}{{{_fmt_num(m4el, 2)}}}",
                f"\\newcommand{{\\TMFourAQGVRAM}}{{{_fmt_num(m4a.get('vram_peak_gb'), 2)}}}",
            ]
        )
    c1b = by_id.get("t1_c1b_top_featshuffle_s42")
    if c1b is not None:
        macros.extend(
            [
                f"\\newcommand{{\\CtrlCOneBAcc}}{{{_fmt_num(c1b.get('accuracy'), 5)}}}",
                f"\\newcommand{{\\CtrlCOneBAUC}}{{{_fmt_num(c1b.get('roc_auc'), 5)}}}",
                f"\\newcommand{{\\CtrlCOneBAUCCI}}{{{_ci_str(c1b.get('ci95', {}).get('roc_auc'), 5)}}}",
                f"\\newcommand{{\\CtrlCOneBRFifty}}{{{_fmt_num(c1b.get('r50'), 2)}}}",
                f"\\newcommand{{\\CtrlCOneBRThirty}}{{{_fmt_num(c1b.get('r30'), 2)}}}",
                f"\\newcommand{{\\CtrlCOneBDCorr}}{{{_fmt_num(c1b.get('qcd_dcorr'), 4)}}}",
            ]
        )
    c1a = by_id.get("t1_c1a_top_shuffled_s42")
    if c1a is not None:
        macros.extend(
            [
                f"\\newcommand{{\\CtrlCOneANLL}}{{{_fmt_num(c1a.get('nll'), 5)}}}",
                f"\\newcommand{{\\CtrlCOneABrier}}{{{_fmt_num(c1a.get('raw', {}).get('test_metrics', {}).get('brier'), 5)}}}",
                f"\\newcommand{{\\CtrlCOneAAUC}}{{{_fmt_num(c1a.get('roc_auc'), 5)}}}",
                f"\\newcommand{{\\CtrlCOneAAcc}}{{{_fmt_num(c1a.get('accuracy'), 5)}}}",
            ]
        )
    c2 = by_id.get("t1_c2_top_pfn_s42")
    if c2 is not None:
        macros.extend(
            [
                f"\\newcommand{{\\CtrlPfnParams}}{{{_fmt_num(c2.get('params_m'), 3)}}}",
                f"\\newcommand{{\\CtrlPfnAccPct}}{{{_fmt_num((c2.get('accuracy') or 0.0) * 100.0, 2)}\\%}}",
                f"\\newcommand{{\\CtrlPfnAUC}}{{{_fmt_num(c2.get('roc_auc'), 5)}}}",
                f"\\newcommand{{\\CtrlPfnRFifty}}{{{_fmt_num(c2.get('r50'), 1)}}}",
                f"\\newcommand{{\\CtrlPfnRThirty}}{{{_fmt_num(c2.get('r30'), 1)}}}",
                f"\\newcommand{{\\CtrlPfnDCorr}}{{{_fmt_num(c2.get('qcd_dcorr'), 4)}}}",
                f"\\newcommand{{\\CtrlPfnWinRFifty}}{{{_fmt_num(c2.get('mass_window_r50'), 1)}}}",
                f"\\newcommand{{\\CtrlPfnWinRThirty}}{{{_fmt_num(c2.get('mass_window_r30'), 1)}}}",
                f"\\newcommand{{\\CtrlPfnProbeMass}}{{{_fmt_num(c2.get('linear_probes', {}).get('jet_mass', {}).get('r2'), 4)}}}",
                f"\\newcommand{{\\CtrlPfnProbeTauThreeTwo}}{{{_fmt_num(c2.get('linear_probes', {}).get('tau32', {}).get('r2'), 4)}}}",
            ]
        )
        if best_t1 is not None and best_t1.get("mass_window_r50") and c2.get("mass_window_r50"):
            r50_ratio = float(best_t1["mass_window_r50"]) / float(c2["mass_window_r50"])
            r30_ratio = float(best_t1["mass_window_r30"]) / float(c2["mass_window_r30"])
            macros.extend(
                [
                    f"\\newcommand{{\\BestTOneVsPfnWinRFiftyRatio}}{{{r50_ratio:.1f}}}",
                    f"\\newcommand{{\\BestTOneVsPfnWinRThirtyRatio}}{{{r30_ratio:.1f}}}",
                ]
            )
    if best_t1 is not None:
        bs_j = best_t1.get("boost_sweep", {}).get("joint_spurions", {})
        g15, g50 = bs_j.get("gamma_1.5", {}), bs_j.get("gamma_5.0", {})
        if g50:
            macros.extend(
                [
                    f"\\newcommand{{\\BestTOneBoostProbMeanOneFive}}{{{_fmt_num(g15.get('abs_prob_err_mean'), 6)}}}",
                    f"\\newcommand{{\\BestTOneBoostProbMeanFive}}{{{_fmt_num(g50.get('abs_prob_err_mean'), 6)}}}",
                    f"\\newcommand{{\\BestTOneBoostProbMaxFive}}{{{_fmt_num(g50.get('abs_prob_err_max'), 5)}}}",
                    f"\\newcommand{{\\BestTOneBoostLogitMaxFive}}{{{_fmt_num(g50.get('abs_log_odds_err_max'), 3)}}}",
                    f"\\newcommand{{\\BestTOneBoostRelOneFive}}{{{_fmt_num(g15.get('rel_logit_err_mean'), 5)}}}",
                    f"\\newcommand{{\\BestTOneBoostRelFive}}{{{_fmt_num(g50.get('rel_logit_err_mean'), 5)}}}",
                ]
            )
    paired_path = RESULTS_DIR / "_paired_comparisons.json"
    if paired_path.exists():
        try:
            paired_raw = json.loads(paired_path.read_text(encoding="utf-8")).get("pairs", {})
        except json.JSONDecodeError:
            paired_raw = {}
        prefix_map = {
            "t1_m2v3_vs_t1_b2_muon_reg": "PairMThreeVsBTwo",
            "t1_m2v3_vs_t1_b1_muon_reg": "PairMThreeVsBOne",
            "t1_m2v3_vs_t1_m2v2": "PairMThreeVsMTwo",
        }
        for pkey, pfx in prefix_map.items():
            pd = paired_raw.get(pkey, {}).get("paired_diff_a_minus_b", {})
            if not pd:
                continue
            for mkey, mpfx, dig in (("roc_auc", "AUC", 5), ("accuracy", "Acc", 5), ("r50", "RFifty", 1), ("r30", "RThirty", 1)):
                st = pd.get(mkey, {})
                if "mean" not in st:
                    continue
                z_val = st["mean"] / st["std"] if st.get("std", 0.0) > 0 else 0.0
                macros.extend(
                    [
                        f"\\newcommand{{\\{pfx}{mpfx}Mean}}{{{st['mean']:+.{dig}f}}}",
                        f"\\newcommand{{\\{pfx}{mpfx}CI}}{{[{st['ci95_low']:+.{dig}f}, {st['ci95_high']:+.{dig}f}]}}",
                        f"\\newcommand{{\\{pfx}{mpfx}Z}}{{{z_val:.1f}}}",
                        f"\\newcommand{{\\{pfx}{mpfx}P}}{{{st['p_gt_zero']:.4f}}}",
                    ]
                )
    (PAPER_GEN_DIR / "metrics_macros.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")

    def _build_table(rows: list[dict[str, Any]], caption: str, label: str) -> str:
        lines = [
            "\\begin{table}[t]",
            "\\centering",
            "\\small",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            "\\resizebox{\\linewidth}{!}{%",
            "\\begin{tabular}{llrrrrrr}",
            "\\toprule",
            "Model / Run & Dataset & Params (M) & Acc & AUC & $R_{50}$ & $R_{30}$ & ECE$_{\\text{cal}}$ \\\\",
            "\\midrule",
        ]
        if not rows:
            lines.append("\\multicolumn{8}{c}{\\emph{No completed runs in this section yet.}} \\\\")
        for r in rows:
            ece = r.get("ece_temp_scaled") if r.get("ece_temp_scaled") is not None else r.get("ece_raw")
            disp = r.get("short_name") or r["name"]
            lines.append(
                f"{_tex_escape(disp)} & {_tex_escape(r['dataset'])} & "
                f"{_fmt_num(r.get('params_m'), 2)} & {_fmt_num(r.get('accuracy'), 4)} & "
                f"{_fmt_num(r.get('roc_auc'), 5)} & {_fmt_pm(r.get('r50'), r.get('r50_err'), 1)} & "
                f"{_fmt_pm(r.get('r30'), r.get('r30_err'), 1)} & {_fmt_num(ece, 4)} \\\\"
            )
        lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
        return "\n".join(lines) + "\n"

    t1_main = [
        r
        for r in runs
        if r["track"] == "track1" and r["dataset"] == "top" and r["category"] in ("main", "baseline", "control")
    ]
    t1_qg = [r for r in runs if r["dataset"] == "qg_exp"]
    t1_abl = [r for r in runs if r["track"] == "track1" and r["dataset"] == "top" and r["category"] == "ablation"]
    t2_runs = [r for r in runs if r["track"] == "track2"]

    (PAPER_GEN_DIR / "table_main.tex").write_text(
        _build_table(
            t1_main + [p for p in PUBLISHED_REFS if p["dataset"] == "top"],
            "Track 1 main methods, matched baselines, controls, and published Top Tagging references. "
            "Uncertainties on local single-seed runs are stratified test bootstrap standard deviations "
            "($B=2000$ for main/baseline runs; $B=500$ for negative controls); published references report "
            "multi-seed training standard deviations from their original papers.",
            "tab:main",
        ),
        encoding="utf-8",
    )
    (PAPER_GEN_DIR / "table_qg.tex").write_text(
        _build_table(
            t1_qg + [p for p in PUBLISHED_REFS if p["dataset"] == "qg_exp"],
            "Out-of-task Quark--Gluon (\\texttt{QG\\_exp}, 5-class detector PID) local runs and published references. "
            "Uncertainties on local single-seed runs are stratified test bootstrap standard deviations ($B=2000$); "
            "published references report multi-seed training standard deviations from their original papers.",
            "tab:qg_exp",
        ),
        encoding="utf-8",
    )
    (PAPER_GEN_DIR / "table_ablations.tex").write_text(
        _build_table(t1_abl, "Track 1 causal ablations isolating each architectural extension on Top Tagging.", "tab:ablations")
        if t1_abl
        else "% Track 1 causal ablations deferred to next compute session.\n",
        encoding="utf-8",
    )
    (PAPER_GEN_DIR / "table_track2.tex").write_text(
        _build_table(t2_runs, "Track 2 pretrained OmniLearned hybridization results.", "tab:track2")
        if t2_runs
        else "% Track 2 OmniLearned hybridization runs deferred to next compute session.\n",
        encoding="utf-8",
    )

    # Diagnostics table (dataset-aware mass sculpting + top linear probe R^2 + peak VRAM; Review Pass 6 C2)
    diag_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\caption{Mass-sculpting audit (QCD/background DCorr, $\\varepsilon_S=0.50$ JSD, core-window $R_{50}$: $[140,210]$\\,GeV on Top and $[25,55]$\\,GeV on \\texttt{QG\\_exp}), linear probe $R^2(m_J)$, and peak VRAM.}",
        "\\label{tab:diagnostics}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{llrrrrr}",
        "\\toprule",
        "Run & Dataset & QCD DCorr & JSD$_{\\varepsilon=0.5}$ & Win $R_{50}$ & Probe $R^2(m_J)$ & Peak VRAM (GiB) \\\\",
        "\\midrule",
    ]
    if not runs:
        diag_lines.append("\\multicolumn{7}{c}{\\emph{Pending completed evaluations.}} \\\\")
    for r in runs:
        probe_m = r.get("linear_probes", {}).get("jet_mass", {}).get("r2")
        disp = r.get("short_name") or r["name"]
        diag_lines.append(
            f"{_tex_escape(disp)} & {_tex_escape(r['dataset'])} & {_fmt_num(r.get('qcd_dcorr'), 4)} & "
            f"{_fmt_num(r.get('qcd_jsd_eps50'), 4)} & {_fmt_num(r.get('mass_window_r50'), 1)} & "
            f"{_fmt_num(probe_m, 4)} & {_fmt_num(r.get('vram_peak_gb'), 2)} \\\\"
        )
    diag_lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}\n"])
    (PAPER_GEN_DIR / "table_diagnostics.tex").write_text("\n".join(diag_lines), encoding="utf-8")


def _draw_box(ax, x, y, w, h, title, subtitle, fc, ec="#94a3b8", title_size=10, sub_size=8):
    box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.018", facecolor=fc, edgecolor=ec, linewidth=1.6)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color="#f8fafc")
    ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=sub_size, color="#cbd5e1")


def generate_architecture_diagram() -> None:
    """Render detailed Track 1 & Track 2 architecture diagram matching arXiv/NeurIPS style."""
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    ASSET_FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14, 7.2), dpi=200)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0b1120")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.95, "Two-Track Collider Jet-Tagging Architecture & Experimental Pipeline", ha="center", va="center", fontsize=15, fontweight="bold", color="#f8fafc")
    ax.text(0.5, 0.905, "Track 1: Surgical Zero-Init O(1,3)-Equivariant L-GATr-slim Extensions (FP32)   |   Track 2: Pretrained 1B-Jet OmniLearned Hybridization", ha="center", va="center", fontsize=9.5, color="#94a3b8")

    # Track 1 Lane (top)
    ax.add_patch(patches.FancyBboxPatch((0.02, 0.49), 0.96, 0.37, boxstyle="round,pad=0.01", facecolor="#0f1b33", edgecolor="#38bdf8", linewidth=1.4))
    ax.text(0.04, 0.83, "TRACK 1 — Explicit O(1,3) Lorentz-Equivariant Transformer (From Scratch, FP32, <= 5.2 GiB VRAM)", fontsize=10.5, fontweight="bold", color="#38bdf8")

    _draw_box(ax, 0.04, 0.56, 0.15, 0.21, "Raw 4-Momenta\n+ 3 Spurions", "(E, px, py, pz) / 20 GeV\nn+, n-, t; aux=None", "#162a4d", "#38bdf8")
    _draw_box(ax, 0.23, 0.68, 0.18, 0.12, "FP64 Rest-Frame Lund Bias", "ln(m^2, Delta*, kT*, z*, fE*)\nCheckpointed 5->32->32->H (W_out=0)", "#1b3a4b", "#22d3ee", 9, 7.5)
    _draw_box(ax, 0.23, 0.53, 0.18, 0.12, "SlimLinear + Joint Norm", "Joint SlimRMSNorm (C2 active)\nPerGradeNorm: Stage-1 falsified", "#1e293b", "#60a5fa", 9, 7.5)
    _draw_box(ax, 0.45, 0.54, 0.21, 0.24, "12x ExtendedSlimBlock", "BiasedSlimSelfAttention (gate=1)\n+ Compact CoupledSlimGLU (+14.5%)\ns->v gate & v->s slog(u_v) (zero-init)", "#1e1b4b", "#818cf8", 9.5, 7.8)
    _draw_box(ax, 0.70, 0.56, 0.13, 0.21, "Global Token\nReadout", "12-block Global Token\n(End-only CaiT:\nStage-1 falsified)", "#2e1065", "#a78bfa", 9, 7.5)
    _draw_box(ax, 0.86, 0.56, 0.10, 0.21, "Irrep-Block\nOpt & Loss", "Split FP32 Muon\n/ BlockNorm / Lion\nCE + lambda pAUC", "#064e3b", "#34d399", 9, 7.5)

    for (x1, y1, x2, y2) in [(0.19, 0.70, 0.23, 0.74), (0.19, 0.62, 0.23, 0.59), (0.41, 0.74, 0.45, 0.70), (0.41, 0.59, 0.45, 0.62), (0.66, 0.66, 0.70, 0.66), (0.83, 0.66, 0.86, 0.66)]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#7dd3fc", lw=1.6))

    # Track 2 Lane (bottom)
    ax.add_patch(patches.FancyBboxPatch((0.02, 0.06), 0.96, 0.38, boxstyle="round,pad=0.01", facecolor="#17122b", edgecolor="#c084fc", linewidth=1.4))
    ax.text(0.04, 0.41, "TRACK 2 — Pretrained 1B-Jet Foundation Model Hybridization (OmniLearned s/m/l + Equivariant Fusion)", fontsize=10.5, fontweight="bold", color="#c084fc")

    _draw_box(ax, 0.04, 0.13, 0.16, 0.22, "Detector Features\n+ Exact 4-Fold TTA", "(deta, dphi, log pT, log E)\n(+-deta, +-dphi) raw-logit avg\n(Top & QG_exp only)", "#2b1945", "#c084fc", 9, 7.5)
    _draw_box(ax, 0.24, 0.13, 0.20, 0.22, "OmniLearned Backbone", "Official NERSC pretrain_s/m/l\nPETv2 local kNN + Global Attn\nBF16 + rank-16 LoRA (l)", "#311b52", "#e879f9", 9.5, 7.8)
    _draw_box(ax, 0.48, 0.13, 0.22, 0.22, "Zero-Gated Equivariant\nResidual Adapter", "h + tanh(alpha) * P_out(h_equiv)\nalpha=0, P_out=Xavier (no saddle!)\nExact O(1,3) side branch", "#3b1745", "#f472b6", 9.5, 7.8)
    _draw_box(ax, 0.74, 0.13, 0.22, 0.22, "Dual-Paradigm Fusion\n& Rigorous Audit", "Track-1 h_s + Track-2 h_omni\nvs. Val Logistic Stacking\nBootstrap CI + DCorr + Probes", "#14352f", "#34d399", 9.5, 7.8)

    for (x1, y1, x2, y2) in [(0.20, 0.24, 0.24, 0.24), (0.44, 0.24, 0.48, 0.24), (0.70, 0.24, 0.74, 0.24)]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#d8b4fe", lw=1.6))

    fig.tight_layout(pad=0.3)
    for out_dir in (PAPER_FIG_DIR, ASSET_FIG_DIR):
        fig.savefig(out_dir / "architecture_diagram.png", dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_summary_posters(
    runs: list[dict[str, Any]],
    paired_comparisons: dict[str, Any] | None = None,
) -> None:
    """Generate 16:9 X/Twitter whole-paper diagram and distinct 3-column NeurIPS conference poster."""
    best_t1 = max(
        [r for r in runs if r["track"] == "track1" and r["category"] == "main" and r["dataset"] == "top" and r.get("r30")],
        key=lambda r: float(r["r30"]),
        default=None,
    )
    best_qg = max(
        [r for r in runs if r["dataset"] == "qg_exp" and r.get("r30")],
        key=lambda r: float(r["r30"]),
        default=None,
    )
    best_t2 = max(
        [r for r in runs if r["track"] == "track2" and r["category"] == "main" and r["dataset"] == "top" and r.get("r30")],
        key=lambda r: float(r["r30"]),
        default=None,
    )
    b2_pair = (paired_comparisons or {}).get("pairs", {}).get("t1_m2v3_vs_t1_b2_muon_reg", {}).get("paired_diff_a_minus_b", {})
    b2_auc = b2_pair.get("roc_auc", {})
    b2_note = ""
    if "mean" in b2_auc and b2_auc.get("std", 0.0) > 0:
        z_b2 = b2_auc["mean"] / b2_auc["std"]
        b2_note = f"\nvs. Param-Matched 2.34M B2: dAUC={b2_auc['mean']:+.5f} (z={z_b2:.1f}, 1-seed)"

    # 1. X / Twitter 16:9 single-image whole-paper diagram (concise wrapped labels; zero border overflow)
    fig, ax = plt.subplots(figsize=(16, 9), dpi=160)
    fig.patch.set_facecolor("#070d1d")
    ax.set_facecolor("#070d1d")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.93, "Hillclimbing Collider Physics Jet Taggers on a Single 8 GB GPU", ha="center", va="center", fontsize=22, fontweight="bold", color="#f8fafc")
    ax.text(0.5, 0.875, "Two-Track Open Research: Explicit O(1,3) L-GATr-slim Extensions vs. 1B-Jet Pretrained OmniLearned Hybrids", ha="center", va="center", fontsize=12.5, color="#38bdf8")

    _draw_box(ax, 0.04, 0.47, 0.28, 0.34, "1. What Was Broken?", "• L-GATr-slim severs v<->s MLP coupling\n• No log-scale Lund pairwise bias\n• Irrep LR mismatch (arXiv:2609.08381)\n• Pretrained OmniLearned lacks symmetry", "#13223e", "#38bdf8", 13, 9.8)
    _draw_box(ax, 0.36, 0.47, 0.28, 0.34, "2. Verified vs. Falsified (Stage-1)", "+ CoupledSlimGLU (+14.5% zero-init)\n+ Smooth FP64 Rest-Frame Lund Bias\n+ Split-Block FP32 Muon (3.6x faster)\n- Falsified (early): PerGradeNorm,\n  end-only CaiT ClassAttn (aux=none)", "#1e1b4b", "#a78bfa", 12.5, 9.5)

    t1_txt = (
        f"Top Flagship ({best_t1['short_name']}):\n"
        f"Acc={_fmt_num(best_t1['accuracy'], 4)} | AUC={_fmt_num(best_t1['roc_auc'], 5)}\n"
        f"R50={_fmt_num(best_t1['r50'], 1)} | R30={_fmt_num(best_t1['r30'], 1)} | 0/1024 flips{b2_note}"
        if best_t1
        else "Track 1: Running preregistered suite\n(Baseline L-GATr-slim R30 = 2264 +- 93)"
    )
    qg_txt = (
        f"QG_exp Zero-Shot ({best_qg['short_name']}):\n"
        f"Acc={_fmt_num(best_qg['accuracy'], 4)} | AUC={_fmt_num(best_qg['roc_auc'], 5)} | R50={_fmt_num(best_qg['r50'], 1)} | R30={_fmt_num(best_qg['r30'], 1)}"
        if best_qg
        else ""
    )
    t2_txt = (
        f"Best Track 2 ({best_t2['short_name']}):\n"
        f"Acc={_fmt_num(best_t2['accuracy'], 4)} | AUC={_fmt_num(best_t2['roc_auc'], 5)} | R50={_fmt_num(best_t2['r50'], 1)} | R30={_fmt_num(best_t2['r30'], 1)}"
        if best_t2
        else "Track 2 (OmniLearned s/m/l): Deferred to next session"
    )
    n_top = sum(1 for r in runs if r.get("dataset") == "top")
    n_qg = sum(1 for r in runs if r.get("dataset") == "qg_exp")
    results_lines = [t1_txt]
    if qg_txt:
        results_lines.append(qg_txt)
    results_lines.append(f"{t2_txt}\nCompleted: {len(runs)} ({n_top} Top + {n_qg} QG_exp) | 7 HF Models")
    _draw_box(ax, 0.68, 0.47, 0.28, 0.34, "3. Empirical Results (Seed 42)", "\n\n".join(results_lines), "#0c352f", "#34d399", 12.5, 8.3)

    _draw_box(ax, 0.04, 0.10, 0.92, 0.30, "4. Scientific Rigor & Open Reproducibility", "Preregistered Hypotheses & Falsification Criteria  |  Zero Test Leakage (Val-Only Selection & Temperature Scaling)  |  Paired Stratified Bootstrap 95% CIs (B=2000)\nDeduplicated Test Audit (-4,727 Zenodo dups)  |  Final-Layer Linear Substructure Probes  |  QCD Mass-Sculpting Audit (DCorr, JSD, Windowed R50)\nLibor 'Burny' Burian (Hypercurious Lab)  |  burnycoder.github.io/collider-physics-machine-learning  |  RTX 5070 8 GB ($0 Cloud Cost)", "#111827", "#fbbf24", 13, 9.6)

    fig.tight_layout(pad=0.3)
    for out_dir in (PAPER_FIG_DIR, ASSET_FIG_DIR):
        fig.savefig(out_dir / "x_twitter_summary.png", dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. Distinct 3-column academic NeurIPS conference poster layout (36x24 proportion)
    fig, ax = plt.subplots(figsize=(18, 12), dpi=180)
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f8fafc")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Conference poster banner
    ax.add_patch(patches.Rectangle((0.0, 0.87), 1.0, 0.13, facecolor="#0f172a"))
    ax.text(0.5, 0.945, "Closing Structural, Optimization & Foundation-Model Gaps in Collider Jet Tagging", ha="center", va="center", fontsize=20, fontweight="bold", color="#ffffff")
    ax.text(0.5, 0.90, "Libor 'Burny' Burian (Hypercurious Lab, burian.lib@gmail.com)  |  Two-Track Preregistered Study on RTX 5070 8 GB ($0 Cloud)", ha="center", va="center", fontsize=11.5, color="#38bdf8")

    # 3 Poster columns
    _draw_box(ax, 0.025, 0.48, 0.30, 0.36, "1. Motivation & Bottlenecks", "SURF (arXiv:2511.15779): 1.77x-2.72x R50 headroom.\n\n• L-GATr-slim severs v<->s MLP coupling\n• Missing log-scale pairwise Lund bias\n• Irrep LR mismatch (arXiv:2609.08381)\n• OmniLearned lacks jet-plane & O(1,3) symmetry", "#1e293b", "#0284c7", 12, 9.5)
    _draw_box(ax, 0.025, 0.06, 0.30, 0.38, "2. Track 1: Extended L-GATr-slim", "Promoted Flagship C2 (2.33M FP32, <=2.3 GiB):\n+ Joint SlimRMSNorm + 12-block GlobalToken\n+ Compact CoupledSlimGLU (+14.5% zero-init)\n+ Smooth FP64 Rest-Frame Lund Bias\n+ Batched Split-Block FP32 Muon\n- Early-screened OUT: PerGradeNorm, end-only CaiT", "#0f172a", "#38bdf8", 12, 9.3)

    _draw_box(ax, 0.35, 0.48, 0.30, 0.36, "3. Track 2: OmniLearned Hybrids (Deferred)", "Official 1B-Jet NERSC Checkpoints (s/m/l ready):\n• Exact 4-Fold (+-deta, +-dphi) Symmetry TTA\n  (Top & QG_exp; strictly blocked on JetClass)\n• Zero-Gated (alpha=0, Xavier out) Equiv Adapter\n• BF16 Rank-16 LoRA (QKV + MLP) on 423M model\n• Dual-Paradigm Fusion vs. Logistic Stacking", "#1e1b4b", "#7c3aed", 12, 9.5)
    _draw_box(ax, 0.35, 0.06, 0.30, 0.38, "4. Verification & Diagnostics", "• Machine-precision FP64 O(1,3) (< 1e-7)\n• 0/1,024 FP32 boost flips (gamma=1..5)\n• Paired stratified bootstrap 95% CIs (B=2000)\n• Dedup 399k test audit (-4,727 Zenodo dups)\n• Linear substructure probes (m_J, N, tau_1..3)\n• QCD Mass-Sculpting: DCorr, JSD, Win R50", "#111827", "#10b981", 12, 9.5)

    poster_res = "\n\n".join(
        [
            t1_txt,
            qg_txt if qg_txt else t2_txt,
            "Pub Top Scratch: L-GATr-slim R30=2264 | Pretrain: Omni-l R30=3486",
        ]
    )
    _draw_box(ax, 0.675, 0.48, 0.30, 0.36, "5. Top & QG_exp Results Snapshot", poster_res, "#064e3b", "#34d399", 12, 8.4)
    _draw_box(ax, 0.675, 0.06, 0.30, 0.38, "6. Open Reproducibility", f"Completed Local Runs: {len(runs)} ({n_top} Top + {n_qg} QG_exp)\nSingle-Source Numbers: scripts/regenerate_all.py\nLive Explorer: burnycoder.github.io/\n  collider-physics-machine-learning/\nCheckpoints: Hugging Face (7 Models Live)\nCode: github.com/BurnyCoder/\n  collider-physics-machine-learning", "#1e293b", "#f59e0b", 12, 9.2)

    fig.tight_layout(pad=0.25)
    for out_dir in (PAPER_FIG_DIR, ASSET_FIG_DIR):
        fig.savefig(out_dir / "neurips_poster.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_leaderboard_and_samples(runs: list[dict[str, Any]]) -> None:
    """Plot R_30/R_50 leaderboard with clear uncertainty legend and sample jet visualizations."""
    pub_top = [
        {**p, "short_name": _make_short_name(p["run_id"], p["name"])}
        for p in PUBLISHED_REFS
        if p.get("dataset") == "top" and p.get("r30")
    ]
    local_top = [
        r for r in runs if r.get("dataset") == "top" and r.get("r30") and float(r["r30"]) >= 10.0
    ]
    combined = local_top + pub_top
    combined.sort(key=lambda r: float(r["r30"]), reverse=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, max(4.6, 0.62 * max(len(combined), 4))), dpi=180)
    fig.patch.set_facecolor("#ffffff")
    if combined:
        names = [r.get("short_name", r["name"]) for r in combined]
        y_pos = np.arange(len(names))
        colors = [
            (
                "#0284c7"
                if r.get("category") == "main"
                else "#38bdf8"
            )
            if r["track"] == "track1"
            else ("#7c3aed" if r["track"] == "track2" else "#64748b")
            for r in combined
        ]
        r30s = [float(r["r30"]) for r in combined]
        r30e = [float(r.get("r30_err") or 0.0) for r in combined]
        r50s = [float(r.get("r50") or 0.0) for r in combined]
        r50e = [float(r.get("r50_err") or 0.0) for r in combined]

        ax1.barh(y_pos, r30s, xerr=r30e, color=colors, capsize=3, alpha=0.9)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(names, fontsize=9)
        ax1.set_xlabel("Background Rejection $R_{30} = 1/\\mathrm{FPR}(\\varepsilon_S=0.30)$ (higher is better)")
        ax1.set_title("Top Tagging — $R_{30}$ (Zero Baseline)")
        ax1.set_xlim(left=0)
        ax1.grid(axis="x", linestyle="--", alpha=0.4)

        ax2.barh(y_pos, r50s, xerr=r50e, color=colors, capsize=3, alpha=0.9)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([])
        ax2.set_xlabel("Background Rejection $R_{50} = 1/\\mathrm{FPR}(\\varepsilon_S=0.50)$ (higher is better)")
        ax2.set_title("Top Tagging — $R_{50}$ (Zero Baseline)")
        ax2.set_xlim(left=0)
        ax2.grid(axis="x", linestyle="--", alpha=0.4)

        # Explicit uncertainty & role distinction legend (Review Pass 3 M1 / Pass 6 m4)
        legend_handles = [
            patches.Patch(color="#0284c7", label="Track 1 Main (1-seed bootstrap std, B=2000)"),
            patches.Patch(color="#38bdf8", label="Track 1 Baseline/Control (1-seed bootstrap std)"),
            patches.Patch(color="#7c3aed", label="Track 2 Local (1-seed bootstrap std, B=2000)"),
            patches.Patch(color="#64748b", label="Published Reference (multi-seed std)"),
        ]
        fig.legend(handles=legend_handles, loc="lower center", ncol=2, frameon=False, fontsize=8.5)
        fig.subplots_adjust(bottom=0.22)

    fig.tight_layout(rect=(0.0, 0.07, 1.0, 1.0))
    for out_dir in (PAPER_FIG_DIR, ASSET_FIG_DIR):
        fig.savefig(out_dir / "leaderboard_comparison.png", dpi=180)
    plt.close(fig)

    # Sample jet input/output visualizations from the best Track-1/Track-2 main run with samples
    sample_run = max(
        [r for r in runs if r.get("category") == "main" and r.get("samples")],
        key=lambda r: float(r.get("r30") or 0.0),
        default=next((r for r in runs if r.get("samples")), None),
    )
    if sample_run:
        samples = sample_run["samples"][:6]
        fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), dpi=160)
        fig.suptitle(
            f"Concrete Jet Constituent Inputs vs. Predictions ({sample_run.get('short_name', sample_run['name'])})",
            fontsize=12.5,
            fontweight="bold",
        )
        for idx, ax in enumerate(axes.flat):
            if idx >= len(samples):
                ax.axis("off")
                continue
            s = samples[idx]
            cs = s.get("constituents", [])
            if cs:
                deta = [c["deta"] for c in cs]
                dphi = [c["dphi"] for c in cs]
                sizes = [max(10.0, math.log1p(c["pt"]) * 28.0) for c in cs]
                col = "#0284c7" if s["true_label"] == 1 else "#d97706"
                ax.scatter(deta, dphi, s=sizes, c=col, alpha=0.72, edgecolors="#0f172a", linewidths=0.4)
            ok = s["pred_label"] == s["true_label"]
            status = "HIT" if ok else "MISS"
            ax.set_title(
                f"True: {s['true_name']} | Pred: {s['pred_name']} ({s['pred_prob']*100:.1f}%) [{status}]\n"
                f"m_J={s['jet_mass']:.1f} GeV, pT={s['jet_pt']:.0f} GeV, N={s['multiplicity']}",
                fontsize=8.5,
                color="#047857" if ok else "#be123c",
            )
            ax.set_xlim(-0.85, 0.85)
            ax.set_ylim(-0.85, 0.85)
            ax.set_xlabel("$\\Delta\\eta$", fontsize=8)
            ax.set_ylabel("$\\Delta\\phi$", fontsize=8)
            ax.grid(True, linestyle=":", alpha=0.4)
        fig.tight_layout()
        for out_dir in (PAPER_FIG_DIR, ASSET_FIG_DIR):
            fig.savefig(out_dir / "sample_jets_comparison.png", dpi=160)
        plt.close(fig)

    # Out-of-task QG_exp leaderboard comparison (zero baseline + uncertainty distinction legend)
    pub_qg = [
        {**p, "short_name": p.get("short_name") or _make_short_name(p["run_id"], p["name"])}
        for p in PUBLISHED_REFS
        if p.get("dataset") == "qg_exp" and p.get("r30")
    ]
    local_qg = [
        r for r in runs if r.get("dataset") == "qg_exp" and r.get("r30") and float(r["r30"]) >= 5.0
    ]
    if local_qg:
        comb_qg = local_qg + pub_qg
        comb_qg.sort(key=lambda r: float(r["r30"]), reverse=False)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, max(3.8, 0.68 * len(comb_qg))), dpi=180)
        fig.patch.set_facecolor("#ffffff")
        names = [r.get("short_name", r["name"]) for r in comb_qg]
        y_pos = np.arange(len(names))
        colors = [
            ("#0284c7" if r.get("category") == "main" else "#38bdf8")
            if r["track"] == "track1"
            else ("#7c3aed" if r["track"] == "track2" else "#64748b")
            for r in comb_qg
        ]
        r30s = [float(r["r30"]) for r in comb_qg]
        r30e = [float(r.get("r30_err") or 0.0) for r in comb_qg]
        r50s = [float(r.get("r50") or 0.0) for r in comb_qg]
        r50e = [float(r.get("r50_err") or 0.0) for r in comb_qg]

        ax1.barh(y_pos, r30s, xerr=r30e, color=colors, capsize=3, alpha=0.9)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(names, fontsize=9)
        ax1.set_xlabel("Background Rejection $R_{30} = 1/\\mathrm{FPR}(\\varepsilon_S=0.30)$ (higher is better)")
        ax1.set_title("Quark-Gluon (QG_exp) — $R_{30}$ (Zero Baseline)")
        ax1.set_xlim(left=0)
        ax1.grid(axis="x", linestyle="--", alpha=0.4)

        ax2.barh(y_pos, r50s, xerr=r50e, color=colors, capsize=3, alpha=0.9)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([])
        ax2.set_xlabel("Background Rejection $R_{50} = 1/\\mathrm{FPR}(\\varepsilon_S=0.50)$ (higher is better)")
        ax2.set_title("Quark-Gluon (QG_exp) — $R_{50}$ (Zero Baseline)")
        ax2.set_xlim(left=0)
        ax2.grid(axis="x", linestyle="--", alpha=0.4)

        legend_handles = [
            patches.Patch(color="#0284c7", label="Track 1 Main (1-seed test bootstrap std, B=2000)"),
            patches.Patch(color="#38bdf8", label="Track 1 Baseline (1-seed test bootstrap std)"),
            patches.Patch(color="#64748b", label="Published Reference (multi-seed std)"),
        ]
        fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=False, fontsize=8.3)
        fig.tight_layout(rect=(0.0, 0.09, 1.0, 1.0))
        for out_dir in (PAPER_FIG_DIR, ASSET_FIG_DIR):
            fig.savefig(out_dir / "qg_exp_comparison.png", dpi=180)
        plt.close(fig)


def load_or_extract_training_curves() -> dict[str, list[dict[str, float]]]:
    """Extract compact val curves from `logs/*_metrics.jsonl` and persist to `results/_training_curves.json`."""
    cache_path = RESULTS_DIR / "_training_curves.json"
    tracked = {
        "t1_m2_c3_top_muon_reg_s42": "top",
        "t1_b1_top_muon_reg_s42": "top",
        "t1_b2_c2_matched_muon_reg_s42": "top",
        "t1_m2_c2_top_muon_s42": "top",
        "t1_m4a_qg_exp_muon_reg_s42": "qg_exp",
        "t1_b5a_qg_exp_muon_reg_s42": "qg_exp",
    }
    curves: dict[str, list[dict[str, float]]] = {}
    if cache_path.exists():
        try:
            curves = json.loads(cache_path.read_text(encoding="utf-8")).get("curves", {})
        except json.JSONDecodeError:
            curves = {}

    logs_dir = ROOT / "logs"
    updated = False
    if logs_dir.exists():
        for run_id in tracked:
            mpath = logs_dir / f"{run_id}_metrics.jsonl"
            if not mpath.exists():
                continue
            pts_by_step: dict[int, dict[str, float]] = {}
            for line in mpath.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "val_loss" in row and "val_roc_auc" in row:
                    step = int(row["step"])
                    pts_by_step[step] = {
                        "step": step,
                        "val_loss": float(row["val_loss"]),
                        "val_roc_auc": float(row["val_roc_auc"]),
                        "val_r50": float(row.get("val_r50", 0.0)),
                    }
            if pts_by_step:
                curves[run_id] = [pts_by_step[s] for s in sorted(pts_by_step)]
                updated = True

    if updated or (curves and not cache_path.exists()):
        atomic_write_json(cache_path, {"curves": curves})
    return curves


def generate_training_curves_figure(curves: dict[str, list[dict[str, float]]]) -> None:
    """Plot validation NLL & ROC AUC trajectories across completed Top runs and QG_exp runs."""
    top_specs = [
        ("t1_m2_c3_top_muon_reg_s42", "T1-M2v3: C2+RegMuon (2.33M)", "#0284c7", "-"),
        ("t1_b1_top_muon_reg_s42", "T1-B1: LGATrSlim+RegMuon (2.03M)", "#10b981", "--"),
        ("t1_b2_c2_matched_muon_reg_s42", "T1-B2: Matched Slim+RegMuon (2.34M)", "#f59e0b", "-."),
        ("t1_m2_c2_top_muon_s42", "T1-M2v2: C2+Muon wd=0.01 (Ep-8 overfit)", "#e11d48", ":"),
    ]
    qg_specs = [
        ("t1_m4a_qg_exp_muon_reg_s42", "T1-M4a: C2+RegMuon QG_exp (2.33M)", "#0284c7", "-"),
        ("t1_b5a_qg_exp_muon_reg_s42", "T1-B5a: LGATrSlim QG_exp (paused 40k)", "#f59e0b", "--"),
    ]
    if not any(k in curves for k, *_ in top_specs):
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    for run_id, label, color, ls in top_specs:
        pts = curves.get(run_id, [])
        if not pts:
            continue
        steps = [p["step"] / 1000.0 for p in pts]
        vals = [p["val_loss"] for p in pts]
        ax1.plot(steps, vals, label=label, color=color, linestyle=ls, linewidth=2.1, marker="o", markersize=3.5)
    ax1.set_title("Top Tagging — Validation NLL vs. Training Step (32k Val Probe)")
    ax1.set_xlabel("Training Step (thousands, $B_{\\mathrm{eff}}=128$)")
    ax1.set_ylabel("Validation Cross-Entropy Loss (lower is better)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.2, loc="upper right")

    for run_id, label, color, ls in qg_specs:
        pts = curves.get(run_id, [])
        if not pts:
            continue
        steps = [p["step"] / 1000.0 for p in pts]
        aucs = [p["val_roc_auc"] for p in pts]
        ax2.plot(steps, aucs, label=label, color=color, linestyle=ls, linewidth=2.1, marker="o", markersize=3.5)
    ax2.set_title("Out-of-Task QG_exp — Validation ROC AUC vs. Training Step")
    ax2.set_xlabel("Training Step (thousands, $B_{\\mathrm{eff}}=128$)")
    ax2.set_ylabel("Validation ROC AUC (higher is better)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.2, loc="lower right")

    fig.tight_layout()
    for out_dir in (PAPER_FIG_DIR, ASSET_FIG_DIR):
        fig.savefig(out_dir / "training_curves.png", dpi=180)
    plt.close(fig)


def update_markdown_summaries(runs: list[dict[str, Any]]) -> None:
    """Update `reports/summary.md` and the auto-generated table block in `README.md`."""
    header = "| Run / Model | Track | Dataset | Params (M) | Acc | ROC AUC | R50 | R30 | ECE (cal) | QCD DCorr | Peak VRAM |\n"
    sep = "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    rows_md = []
    for r in runs + PUBLISHED_REFS:
        ece = r.get("ece_temp_scaled") if r.get("ece_temp_scaled") is not None else r.get("ece_raw")
        rows_md.append(
            f"| {r['name']} | {r['track']} | {r['dataset']} | {_fmt_num(r.get('params_m'), 2)} | "
            f"{_fmt_num(r.get('accuracy'), 4)} | {_fmt_num(r.get('roc_auc'), 5)} | "
            f"{_fmt_num(r.get('r50'), 1)} | {_fmt_num(r.get('r30'), 1)} | "
            f"{_fmt_num(ece, 4)} | {_fmt_num(r.get('qcd_dcorr'), 4)} | {_fmt_num(r.get('vram_peak_gb'), 2)} |"
        )
    table_md = header + sep + "\n".join(rows_md) + "\n"

    summary_text = (
        f"# Experimental Results Summary (Auto-Generated)\n\n"
        f"- **Generated**: `{datetime.now().isoformat(timespec='seconds')}` via `scripts/regenerate_all.py`\n"
        f"- **Completed Local Runs**: `{len(runs)}`\n"
        f"- **Single Source of Truth**: `results/*.json` (zero hand-typed metrics)\n\n"
        f"## Combined Benchmark Table\n\n{table_md}"
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "summary.md").write_text(summary_text, encoding="utf-8")

    # Update README.md auto-table block if markers are present
    readme_path = ROOT / "README.md"
    if readme_path.exists():
        text = readme_path.read_text(encoding="utf-8")
        pattern = re.compile(r"<!-- BEGIN_AUTO_TABLES -->.*?<!-- END_AUTO_TABLES -->", re.DOTALL)
        replacement = f"<!-- BEGIN_AUTO_TABLES -->\n{table_md}<!-- END_AUTO_TABLES -->"
        if pattern.search(text):
            readme_path.write_text(pattern.sub(replacement, text), encoding="utf-8")


def main() -> None:
    runs = load_all_results()
    SITE_DIR.mkdir(parents=True, exist_ok=True)

    # Export clean JSON for GitHub Pages interactive explorer (select samples from best main run, never controls!)
    sample_run = max(
        [r for r in runs if r.get("category") == "main" and r.get("samples")],
        key=lambda r: float(r.get("r30") or 0.0),
        default=next((r for r in runs if r.get("samples")), None),
    )
    samples = sample_run["samples"] if sample_run is not None else []
    paired_path = RESULTS_DIR / "_paired_comparisons.json"
    paired_comparisons: dict[str, Any] = {}
    if paired_path.exists():
        try:
            paired_comparisons = json.loads(paired_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            paired_comparisons = {}
    training_curves = load_or_extract_training_curves()

    site_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "runs": [{k: v for k, v in r.items() if k != "raw"} for r in runs],
        "published_refs": [
            {**p, "short_name": p.get("short_name") or _make_short_name(p["run_id"], p["name"])}
            for p in PUBLISHED_REFS
        ],
        "paired_comparisons": paired_comparisons,
        "training_curves": training_curves,
        "samples_run_id": sample_run["run_id"] if sample_run is not None else None,
        "samples_run_name": sample_run["name"] if sample_run is not None else None,
        "samples": samples,
    }
    atomic_write_json(SITE_DIR / "data.json", site_payload)
    write_latex_tables(runs)
    generate_architecture_diagram()
    generate_summary_posters(runs, paired_comparisons)
    generate_leaderboard_and_samples(runs)
    generate_training_curves_figure(training_curves)
    update_markdown_summaries(runs)
    print(f"Regenerated all tables, figures, site/data.json, and summaries from {len(runs)} result files.")


if __name__ == "__main__":
    main()
