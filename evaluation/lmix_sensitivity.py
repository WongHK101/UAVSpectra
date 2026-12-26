"""Replay the checkpoint sensitivity study (supplementary Table XVII) on CPU."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from scipy.special import erf, ndtri

from third_party.reference.code.gcp import m3m_native_quarter_protocol as protocol


DATA = Path(__file__).resolve().parents[1] / "results" / "sensitivity"
MAIN = ("UMGS", "JO + SIG", "MS-Splatting (neural)", "JO")
DEFAULT = (0.30, 0.50)
VARIANCE_SWEEP = [(v, DEFAULT[1]) for v in (0.05, 0.10, 0.30, 0.50, 1.00)]
QUANTILE_SWEEP = [(DEFAULT[0], q) for q in (0.40, 0.45, 0.50, 0.55, 0.60)]
SETTINGS = tuple(dict.fromkeys([DEFAULT] + VARIANCE_SWEEP + QUANTILE_SWEEP))


def distributions(rays, variance):
    """jf = J F, dz = e_z^T F, with camera-space covariance F F^T."""
    jf, dz, z = rays["jf"], rays["dz"], rays["z"]
    b = jf @ jf.transpose(0, 2, 1) + variance * np.eye(2)
    slope = np.linalg.solve(b, jf @ dz[:, :, None])[:, :, 0]
    mean = z + (slope * rays["delta"]).sum(axis=1)
    # Residual form avoids cancellation on thin, tilted Gaussians.
    residual = dz - np.einsum("ni,nij->nj", slope, jf)
    sd = np.sqrt((residual**2).sum(axis=1) + variance * (slope**2).sum(axis=1))
    bad = ~(np.isfinite(mean) & (mean > 0) & np.isfinite(sd) & (sd > 0))
    mean[bad] = z[bad]
    sd[bad] = np.linalg.norm(dz[bad], axis=1)
    return mean, sd, bad


def quantile_depth(mean, sd, weights, offsets, q):
    """One continuous mixture per ray. Weights already pool all four neighbors."""
    if not 0 < q < 1:
        raise ValueError("Expected a quantile in (0, 1)")
    start = offsets[:-1]
    index = np.repeat(np.arange(len(start)), np.diff(offsets))
    # For nonmedian q, the solution can lie outside the component means.
    bounds = mean + ndtri(q) * sd
    lo, hi = np.minimum.reduceat(bounds, start), np.maximum.reduceat(bounds, start)
    target = (2 * q - 1) * np.add.reduceat(weights, start)
    for _ in range(64):
        mid = (lo + hi) / 2
        terms = weights * erf((mid[index] - mean) / (np.sqrt(2) * sd))
        upper = np.add.reduceat(terms, start) >= target
        hi, lo = np.where(upper, mid, hi), np.where(upper, lo, mid)
    depth = (lo + hi) / 2
    if not (np.isfinite(depth) & (depth > 0)).all():
        raise ValueError("Invalid checkpoint depth")
    return depth


def replay(rays):
    offsets, w = rays["offsets"], rays["weight"]
    if (len(offsets) != len(rays["point"]) + 1 or offsets[0] != 0
            or offsets[-1] != len(w) or (np.diff(offsets) <= 0).any()
            or not (np.isfinite(w) & (w > 0)).all()):
        raise ValueError("Each ray must contain positive visibility weights")
    groups = defaultdict(list)
    for i, key in enumerate(zip(rays["scene"], rays["configuration"], rays["point"], strict=True)):
        groups[key].append(i)
    for idx in groups.values():
        gate = protocol.coverage_gate(len(idx), rays["view_class"][idx], rays["azimuth_bin"][idx])
        if not gate["passed"] or not np.all(rays["to_enu"][idx] == rays["to_enu"][idx[0]]):
            raise ValueError("Inconsistent checkpoint support or transform")

    summary, points, observations = [], [], []
    for variance, q in SETTINGS:
        mean, sd, bad = distributions(rays, variance)
        z = quantile_depth(mean, sd, w, offsets, q)
        fallback = np.add.reduceat(w * bad, offsets[:-1]) / np.add.reduceat(w, offsets[:-1])
        # Relative coordinates preserve both geometric medians without publishing survey positions.
        xyz = rays["origin"] + rays["direction"] * z[:, None]
        residuals = defaultdict(list)
        for (scene, method, point), idx in groups.items():
            key = dict(scene=scene, configuration=method, lambda_px2=f"{variance:.2f}", q=f"{q:.2f}")
            views = []
            for i in idx:
                views.append(dict(model_xyz=xyz[i], view_class=rays["view_class"][i],
                                  azimuth_bin_45deg=rays["azimuth_bin"][i]))
                observations.append(dict(**key, point=point, observation=rays["observation"][i],
                                         camera_z_model=z[i], fallback_mass=fallback[i]))
            location, _ = protocol.aggregate_view_groups(views)
            enu = rays["to_enu"][idx[0]] @ location
            residuals[scene, method].append((enu, len(idx)))
            points.append(dict(**key, point=point, observations=len(idx), delta_e_m=enu[0],
                               delta_n_m=enu[1], delta_h_m=enu[2], error_3d_m=np.linalg.norm(enu)))

        rows = []
        for (scene, method), values in residuals.items():
            vectors, counts = zip(*values)
            stats = protocol.residual_statistics(list(vectors))
            rows.append(dict(scene=scene, configuration=method, lambda_px2=f"{variance:.2f}", q=f"{q:.2f}",
                             observations=sum(counts), checkpoints=len(vectors), rmse_h_m=stats["rmse_h_m"],
                             rmse_z_m=stats["rmse_z_m"], rmse_3d_m=stats["rmse_3d_m"], main_rank=""))
        for row in rows:
            if row["configuration"] in MAIN:
                row["main_rank"] = 1 + sum(r["rmse_3d_m"] < row["rmse_3d_m"] for r in rows
                                           if r["scene"] == row["scene"] and r["configuration"] in MAIN)
        summary.extend(rows)
    return {"summary": summary, "points": points, "observations": observations}


def show_table(rows):
    cm = {(r["scene"], float(r["lambda_px2"]), float(r["q"])): 100 * r["rmse_3d_m"]
          for r in rows if r["configuration"] == "UMGS"}
    print("Table XVII: UMGS checkpoint 3D RMSE (cm)")
    for col, (label, grid) in enumerate((("lambda (px^2), q=0.50", VARIANCE_SWEEP),
                                         ("q, lambda=0.30 px^2", QUANTILE_SWEEP))):
        print(f"{label:23}" + "".join(f"{pair[col]:8.2f}" for pair in grid))
        for scene in ("Urban3K", "Urban5K"):
            print(f"{scene:23}" + "".join(f"{cm[scene, v, q]:8.2f}" for v, q in grid))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the three CSVs to a new directory")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Output directory already exists")
    with np.load(DATA / "rays.npz", allow_pickle=False) as archive:
        results = replay(dict(archive))
    show_table(results["summary"])
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        for name, rows in results.items():
            with (args.output / f"{name}.csv").open("x", newline="", encoding="utf-8") as out:
                writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main()
