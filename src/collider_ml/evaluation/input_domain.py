"""Physical-domain tests on the actual inputs, without running a classifier.

Use E² − |p|² for a single particle, a jet total and a pair total separately.
See https://pdg.lbl.gov/2024/reviews/rpp2024-rev-kinematics.pdf §49.1.
"""

import numpy as np
import torch

from collider_ml.data.datasets import CSRJetDataset
from collider_ml.models.lund_bias import compute_rest_frame_lund_features


def mass_squared(p):
    """Calculate the Minkowski square without clipping spacelike inputs."""
    return p[..., 0] ** 2 - np.square(p[..., 1:]).sum(-1)


def inspect_chunk(p4, offsets, cap=128, prefix=None):
    """Mirror the actual transverse-momentum selection and compare it to a stable full sort."""
    lengths = np.diff(offsets)
    if (
        offsets[0] != 0
        or offsets[-1] != len(p4)
        or np.any(lengths <= 0)
        or not np.isfinite(p4).all()
        or not len(lengths)
        or cap < 1
    ):
        raise ValueError("Invalid input chunk")
    ties = different = 0
    long = np.flatnonzero(lengths > cap)
    if len(long):
        # Pass row IDs through the same metadata path used for real particle attributes.
        keep = np.ones(len(p4), bool)
        p4 = p4.copy()
        for i in long:
            start, end = offsets[i : i + 2]
            jet = p4[start:end]
            pt2 = np.square(jet[:, 1:3]).sum(1)
            stable = np.argsort(-pt2, kind="stable")
            ties += int(pt2[stable[cap - 1]] == pt2[stable[cap]])
            _, indices = CSRJetDataset._top_pt_slice(jet, np.arange(len(jet)), cap)
            different += int(not np.array_equal(np.sort(indices), np.sort(stable[:cap])))
            p4[start : start + cap] = jet[indices]
            keep[start + cap : end] = False
        p4 = p4[keep]
        offsets = np.r_[0, np.minimum(lengths, cap).cumsum()]
    # The multiplication is double precision throughout, including for massless inputs.
    p = p4.astype(float)
    m2 = mass_squared(p)
    spacelike = m2 < 0
    total = np.add.reduceat(p, offsets[:-1], axis=0)
    jet_m2 = mass_squared(total)
    # Match the validity bounds in rest_frame_boost_matrix, separating fallback from clipping.
    valid = (total[:, 0] > 1e-5) & (jet_m2 > 1e-10)
    speed = np.linalg.norm(total[valid, 1:] / total[valid, :1], axis=1)
    summary = {
        "jets": len(total),
        "particles": len(p),
        "capped": len(long),
        "cut_ties": ties,
        "different_at_cut": different,
        "nonpositive_energy": int((p[:, 0] <= 0).sum()),
        "spacelike_constituents": int(spacelike.sum()),
        "large_relative_deficits": int((m2 < -1e-5 * p[:, 0] ** 2).sum()),
        "jets_with_spacelike": int(np.logical_or.reduceat(spacelike, offsets[:-1]).sum()),
        "min_particle_m2": float(m2.min()),
        "min_jet_m2": float(jet_m2.min()),
        "nonphysical_totals": int(((total[:, 0] <= 0) | (jet_m2 <= 0)).sum()),
        "fallback": int((~valid).sum()),
        "single_constituent": int((lengths == 1).sum()),
        "fallback_with_pairs": int((~valid & (np.diff(offsets) >= 2)).sum()),
        "speed_cap": int((speed > 1 - 1e-11).sum()),
    }
    sample = [p4[i:j].copy() for i, j in zip(offsets[:-1][:prefix], offsets[1:][:prefix], strict=True)]
    return summary, np.sqrt(np.maximum(jet_m2, 0)), sample


@torch.no_grad()
def pair_errors(jets):
    """Compare the deployed log-mass feature to a direct detector-frame calculation.

    Only upper-triangular pairs of distinct real constituents enter the report.
    The reference uses the same offset or floor, independently of the rest boost.
    """
    parts = {f"{kind}_{precision}": [] for kind in ("hard", "smooth") for precision in ("fp32", "fp64")}
    count = negative = 0
    invalid_inputs = []
    for i in range(0, len(jets), 32):
        batch = [torch.as_tensor(j) for j in jets[i : i + 32]]
        lengths = torch.tensor([len(j) for j in batch])
        p = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True)
        valid = torch.arange(p.shape[1]) < lengths[:, None]
        upper = torch.triu(valid[:, None, :] & valid[:, :, None], diagonal=1)
        b, j, k = torch.where(upper)
        ref = mass_squared(p[b, j].double().numpy() + p[b, k].double().numpy())
        bad = mass_squared(p.double().numpy()) < 0
        invalid_inputs.append(bad[b.numpy(), j.numpy()] | bad[b.numpy(), k.numpy()])
        negative += int((ref < 0).sum())
        count += len(ref)
        for smooth, kind in enumerate(("hard", "smooth")):
            expected = np.log(1 + np.maximum(0, ref) if smooth else np.maximum(1e-10, ref))
            for arr, precision in ((p.float(), "fp32"), (p.double(), "fp64")):
                features, mask = compute_rest_frame_lund_features(arr, valid, smooth_floors=bool(smooth))
                if not torch.equal(mask, upper | upper.transpose(1, 2)):
                    raise ValueError("Invalid pair mask")
                delta = np.abs(features[b, j, k, 0].double().numpy() - expected)
                if not np.isfinite(delta).all():
                    raise ValueError("Nonfinite pair feature")
                parts[f"{kind}_{precision}"].append(delta)
    if not count:
        raise ValueError("At least one valid pair is required")
    # After observing the first extremes, also report pairs with neither individual
    # square negative. This extra partition is descriptive and never filters scores.
    invalid = np.concatenate(invalid_inputs)
    values = {}
    for key, arrays in parts.items():
        errors = np.concatenate(arrays)
        median, p99, largest = np.quantile(errors, [0.5, 0.99, 1])
        values[key] = {
            "median": float(median),
            "p99": float(p99),
            "max": float(largest),
            "max_no_spacelike": float(errors[~invalid].max()) if not invalid.all() else None,
        }
    return {
        "jets": len(jets),
        "n": count,
        "negative_direct": negative,
        "any_spacelike": int(invalid.sum()),
        "absolute_log_errors": values,
    }
