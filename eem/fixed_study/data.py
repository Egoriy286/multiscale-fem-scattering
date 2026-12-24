"""Deterministic P1 dataset for the fixed-medium scattering study.

The three frequency bands have explicit, disjoint train/validation/test
budgets. The low-band FEM labels are reused from the independently audited
sample-study dataset; the middle and high bands are solved on the exact same
mesh and material. Mesh size is always read from the mesh, never hard-coded.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from eem.fem.model import load_mesh, mass_matrix, material_from_case
from eem.fem.solver import HelmholtzSolver

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "experiments/multiscale_sample_study/data"
OUT = ROOT / "data/fixed_study"
BANDS = (
    ("low", 0.1, 4.0, (1000, 100, 100)),
    ("middle", 4.0, 6.0, (500, 50, 50)),
    ("high", 6.0, 20.0, (1500, 150, 150)),
)
SPLIT_NAMES = ("train", "validation", "test")
SEED = 62120


def _stratified_band(lo: float, hi: float, counts: tuple[int, int, int],
                     seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate independent jittered-stratified frequencies for each split.

    Every stratum contributes exactly one frequency. Training includes the
    upper endpoint (hi); validation and test remain strictly inside the band.
    The lower endpoint belongs only to the first band.
    """
    rng = np.random.default_rng(seed)
    values, labels = [], []
    for split_id, count in enumerate(counts):
        jitter = rng.uniform(0.15, 0.85, count)
        x = (np.arange(count, dtype=np.float64) + jitter) / count
        if split_id == 0:
            x[-1] = 1.0
        values.append(lo + (hi - lo) * x)
        labels.append(np.full(count, split_id, dtype=np.int8))
    return np.concatenate(values), np.concatenate(labels)


def manifest() -> dict[str, np.ndarray]:
    """Return the frozen 3600-query plan, with explicit band and split IDs."""
    source_path = OLD / "samples.npz"
    if not source_path.exists():
        raise FileNotFoundError(
            f"Missing audited low-band source dataset: {source_path}. "
            "Restore multiscale-sample-study data before generating fixed_study."
        )
    with np.load(source_path, allow_pickle=False) as source:
        low_k = np.asarray(source["k0"], dtype=np.float64)
        low_split = np.asarray(source["split"], dtype=np.int8)
        theta = np.asarray(source["theta"], dtype=np.float64)
    if low_k.shape != (1200,) or low_split.shape != (1200,):
        raise ValueError("Low-band source must contain exactly 1200 samples")
    if not np.all(theta == 0.0) or not np.all((low_k >= 0.1) & (low_k <= 4.0)):
        raise ValueError("Low-band source has unexpected angle or frequency range")
    if not np.array_equal(np.bincount(low_split, minlength=3), [1000, 100, 100]):
        raise ValueError("Low-band source split must be 1000/100/100")
    if len(np.unique(low_k)) != len(low_k):
        raise ValueError("Low-band source contains duplicate frequencies")

    frequencies = [low_k]
    splits = [low_split]
    band_ids = [np.zeros(len(low_k), dtype=np.int8)]
    for band_id, (_name, lo, hi, counts) in enumerate(BANDS[1:], start=1):
        values, labels = _stratified_band(lo, hi, counts, SEED + band_id)
        frequencies.append(values)
        splits.append(labels)
        band_ids.append(np.full(len(values), band_id, dtype=np.int8))

    k = np.concatenate(frequencies)
    split = np.concatenate(splits)
    band_id = np.concatenate(band_ids)
    if len(k) != 3600 or len(np.unique(k)) != len(k):
        raise ValueError("Frequency plan must contain 3600 unique samples")
    if not np.all((k[:1200] >= 0.1) & (k[:1200] <= 4.0)):
        raise ValueError("Invalid low-band frequency assignment")
    if not np.all((k[1200:1800] > 4.0) & (k[1200:1800] <= 6.0)):
        raise ValueError("Invalid middle-band frequency assignment")
    if not np.all((k[1800:] > 6.0) & (k[1800:] <= 20.0)):
        raise ValueError("Invalid high-band frequency assignment")
    for band_id, (_name, _lo, _hi, counts) in enumerate(BANDS):
        mask = band_id == band_ids[band_id] if False else (band_id == band_ids[band_id])
        del mask
        rows = band_ids[band_id]
        if not np.array_equal(np.bincount(splits[band_id], minlength=3), counts):
            raise ValueError(f"Incorrect split sizes for {BANDS[band_id][0]}")
    return {
        "k": k,
        "split": split,
        "band_id": band_id,
        "theta": np.zeros(len(k), dtype=np.float64),
        "medium_id": np.zeros(len(k), dtype=np.int32),
        "frequency_id": np.arange(len(k), dtype=np.int32),
    }


def plan() -> tuple[np.ndarray, np.ndarray]:
    """Backward-compatible frequency/split pair used by training scripts."""
    q = manifest()
    return q["k"], q["split"]


def geometry():
    with np.load(OLD / "reference_problem.npz", allow_pickle=False) as data:
        return data["coordinates"], data["triangles"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def init():
    """Create query manifest and allocate labels using actual mesh dimensions."""
    OUT.mkdir(parents=True, exist_ok=True)
    q = manifest()
    mesh_path = OLD / "etal.msh"
    mesh = load_mesh(mesh_path, quadrature_order=8)
    ndofs = int(mesh.ndofs)
    if not np.array_equal(mesh.coordinates, geometry()[0]):
        raise ValueError("Source mesh node ordering differs from reference geometry")
    if len(mesh.triangles) != len(geometry()[1]):
        raise ValueError("Source mesh triangle count differs from reference geometry")

    recipe = {
        "schema_version": 2,
        "experiment": "fixed_medium_frequency_sweep",
        "seed": SEED,
        "bands": [
            {"name": name, "interval": [lo, hi], "interval_convention":
             "[lo,hi]" if i == 0 else "(lo,hi]", "train": counts[0],
             "validation": counts[1], "test": counts[2], "total": sum(counts)}
            for i, (name, lo, hi, counts) in enumerate(BANDS)
        ],
        "total_samples": len(q["k"]),
        "sample_unit": "one independently solved complex scattered P1 field at one k",
        "medium": "fixed notebook material; theta=0",
        "mesh": {"path": str(mesh_path.relative_to(ROOT)), "h": 0.02,
                 "ndofs": ndofs, "triangles": int(mesh.ncells),
                 "quadrature_order": 8, "sha256": _sha256(mesh_path)},
        "low_band_labels": "reused from independently audited multiscale_sample_study",
        "new_middle_and_high_labels": True,
    }
    config_path = OUT / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != recipe:
            raise ValueError("Frozen fixed-study recipe differs; use a new output directory")
    else:
        if any(OUT.iterdir()):
            raise ValueError("Output directory is nonempty but has no matching config.json")
        config_path.write_text(json.dumps(recipe, indent=2) + "\n")

    samples_path = OUT / "samples.npz"
    if samples_path.exists():
        with np.load(samples_path, allow_pickle=False) as saved:
            if set(saved.files) != set(q) or any(
                not np.array_equal(saved[key], value) for key, value in q.items()
            ):
                raise ValueError("Saved frequency manifest differs from deterministic plan")
    else:
        np.savez_compressed(samples_path, **q)

    fields_path = OUT / "fields.npy"
    if fields_path.exists():
        fields = np.load(fields_path, mmap_mode="r+", allow_pickle=False)
        if fields.shape != (len(q["k"]), ndofs) or fields.dtype != np.complex128:
            raise ValueError("Existing fields.npy shape/dtype does not match mesh and plan")
    else:
        fields = np.lib.format.open_memmap(
            fields_path, mode="w+", dtype=np.complex128, shape=(len(q["k"]), ndofs)
        )
        old_fields = np.load(OLD / "u_scat.npy", mmap_mode="r", allow_pickle=False)
        if old_fields.shape != (1200, ndofs):
            raise ValueError("Audited low-band FEM fields do not match current P1 mesh")
        fields[:1200] = old_fields
        fields[1200:] = np.nan + 1j * np.nan
        fields.flush()
    del fields

    residual_path = OUT / "residual.npy"
    if not residual_path.exists():
        residual = np.full(len(q["k"]), np.nan, dtype=np.float64)
        residual[:1200] = 0.0  # inherited labels have their own independent audit
        np.save(residual_path, residual)
    elif np.load(residual_path, allow_pickle=False).shape != (len(q["k"]),):
        raise ValueError("Existing residual.npy has an invalid shape")

    completed_path = OUT / "completed.npy"
    if not completed_path.exists():
        completed = np.zeros(len(q["k"]), dtype=bool)
        completed[:1200] = True
        np.save(completed_path, completed)
    else:
        completed = np.load(completed_path, allow_pickle=False)
        if completed.shape != (len(q["k"]),) or completed.dtype != bool:
            raise ValueError("Existing completed.npy has an invalid shape or dtype")
    print(f"Dataset plan: {len(q['k'])} fields; P1 nodes={ndofs}; triangles={mesh.ncells}")
    for band_id, (name, lo, hi, counts) in enumerate(BANDS):
        print(f"{name:>6s} ({lo:g},{hi:g}]: train/val/test={counts}, total={sum(counts)}")


def solve(worker: int, workers: int):
    """Solve only new middle/high queries; workers own disjoint row indices."""
    if workers < 1 or worker < 0 or worker >= workers:
        raise ValueError("Require 0 <= worker < workers")
    q = manifest()
    mesh = load_mesh(OLD / "etal.msh", quadrature_order=8)
    mat = material_from_case(mesh)
    solver = HelmholtzSolver(mesh, max_factors=1)
    old_xy, old_tri = geometry()
    distance, order = cKDTree(mesh.coordinates).query(old_xy)
    if distance.max() >= 1e-10 or len(np.unique(order)) != mesh.ndofs:
        raise ValueError("Reference geometry and FEM mesh do not have a bijective node map")
    fields = np.load(OUT / "fields.npy", mmap_mode="r+", allow_pickle=False)
    residual = np.load(OUT / "residual.npy", mmap_mode="r+", allow_pickle=False)
    completed = np.load(OUT / "completed.npy", allow_pickle=False)
    if fields.shape != (len(q["k"]), mesh.ndofs):
        raise ValueError("Run init before solve; field array does not match current mesh")
    for index in range(1200 + worker, len(q["k"]), workers):
        if completed[index]:
            if not np.isfinite(fields[index]).all() or not np.isfinite(residual[index]):
                raise ValueError(f"Committed row {index} is incomplete")
            continue
        k = float(q["k"][index])
        u = solver.solve(mat, k)
        problem = solver.problem(mat, k, (1.0, 0.0))
        rel = np.linalg.norm(problem.operator @ u - problem.rhs) / max(
            np.linalg.norm(problem.rhs), 1e-300
        )
        if not np.isfinite(rel) or rel >= 1e-8:
            raise FloatingPointError(f"FEM residual {rel:.3e} at k={k:g}")
        fields[index] = u[order]
        residual[index] = rel
        fields.flush()
        residual.flush()
        completed[index] = True
        np.save(OUT / f"completed_worker{worker}.npy", np.array([index], dtype=np.int64))
        if (index - 1200 - worker) % (25 * workers) == 0:
            print(f"worker {worker}: row={index}, k={k:.8g}, residual={rel:.3e}", flush=True)
    fields.flush()
    residual.flush()
    np.save(OUT / f"worker{worker}_done.npy", np.array([True]))


def finalize():
    """Validate all labels and write the provenance/size manifest after workers finish."""
    q = manifest()
    mesh = load_mesh(OLD / "etal.msh", quadrature_order=8)
    fields = np.load(OUT / "fields.npy", mmap_mode="r", allow_pickle=False)
    residual = np.load(OUT / "residual.npy", mmap_mode="r", allow_pickle=False)
    completed = np.load(OUT / "completed.npy", allow_pickle=False)
    if fields.shape != (len(q["k"]), mesh.ndofs):
        raise ValueError("Field matrix shape does not match generated mesh")
    if not completed.all() or not np.isfinite(fields).all():
        raise RuntimeError("Dataset generation is incomplete or contains nonfinite fields")
    if not np.isfinite(residual[1200:]).all() or np.max(residual[1200:]) >= 1e-8:
        raise RuntimeError("New FEM labels failed the residual audit")
    rows = []
    for band_id, (name, lo, hi, counts) in enumerate(BANDS):
        mask = q["band_id"] == band_id
        split_counts = np.bincount(q["split"][mask], minlength=3)
        if not np.array_equal(split_counts, counts):
            raise RuntimeError(f"Incorrect {name} split counts: {split_counts.tolist()}")
        rows.append({"name": name, "k_min": float(q["k"][mask].min()),
                     "k_max": float(q["k"][mask].max()), "train": int(counts[0]),
                     "validation": int(counts[1]), "test": int(counts[2]),
                     "total": int(sum(counts))})
    files = ("config.json", "samples.npz", "fields.npy", "residual.npy", "completed.npy")
    info = {
        "schema_version": 2, "complete": True, "samples": len(q["k"]),
        "nodes": int(mesh.ndofs), "triangles": int(mesh.ncells), "mesh_h": 0.02,
        "splits": {name: int(np.count_nonzero(q["split"] == i))
                   for i, name in enumerate(SPLIT_NAMES)},
        "bands": rows,
        "new_fem_fields": 2400, "reused_audited_fem_fields": 1200,
        "new_field_residual": {"mean": float(np.mean(residual[1200:])),
                               "p95": float(np.percentile(residual[1200:], 95)),
                               "maximum": float(np.max(residual[1200:]))},
        "sha256": {name: _sha256(OUT / name) for name in files},
    }
    (OUT / "dataset_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


def dataset(K):
    """Return the cumulative [0.1,K] dataset and split indices."""
    if K not in (6, 20):
        raise ValueError("K must be 6 or 20")
    q = manifest()
    ids = np.flatnonzero(q["k"] <= K)
    if K == 6 and len(ids) != 1800:
        raise RuntimeError("K=6 dataset must contain 1800 samples")
    if K == 20 and len(ids) != 3600:
        raise RuntimeError("K=20 dataset must contain 3600 samples")
    completed = np.load(OUT / "completed.npy", allow_pickle=False)
    if not completed[ids].all():
        raise RuntimeError(f"FEM labels incomplete for K={K}")
    fields = np.load(OUT / "fields.npy", mmap_mode="r", allow_pickle=False)
    return (
        q["k"][ids],
        [np.flatnonzero(q["split"][ids] == j) for j in range(3)],
        fields[ids],
        mass_matrix(*geometry()),
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        init()
    elif sys.argv[1] == "finalize":
        finalize()
    elif len(sys.argv) == 3:
        solve(int(sys.argv[1]), int(sys.argv[2]))
    else:
        raise SystemExit("Usage: python -m eem.fixed_study.data [finalize | WORKER NWORKERS]")
