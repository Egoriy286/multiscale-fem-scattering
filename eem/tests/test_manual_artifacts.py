"""Согласованность multi-seed артефактов методички."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
FINE_MULTISEED = REPO / "eem/multiscale-sno/results/fine_multiseed.json"
FINE_DIAGNOSTICS = REPO / "eem/multiscale-sno/results/fine_diagnostics.json"
BASELINE_SEEDS = REPO / "eem/manual/figures/baseline_seeds.json"


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


class FineSupportArtifactsTests(unittest.TestCase):
    def test_multiseed_and_per_case_diagnostics_agree(self):
        multiseed = _read(FINE_MULTISEED)
        diagnostics = _read(FINE_DIAGNOSTICS)
        seeds = [11, 29, 47]
        self.assertEqual(multiseed["seeds"], seeds)
        self.assertEqual(diagnostics["schema_version"], 2)
        self.assertEqual(diagnostics["protocol"]["eem_seeds"], seeds)
        self.assertEqual(diagnostics["protocol"]["reference_seeds"], seeds)

        overall = multiseed["aggregate"]["test"]["overall"]["mean_pct"]
        per_seed = list(overall["per_seed"])
        self.assertAlmostEqual(overall["mean"], float(np.mean(per_seed)), places=12)
        self.assertAlmostEqual(overall["sd"], float(np.std(per_seed, ddof=1)), places=12)
        self.assertGreater(overall["sd"], 0.0)
        self.assertEqual(diagnostics["test"]["samples"], 200)
        self.assertEqual(len(diagnostics["test"]["k"]), 200)
        for seed in seeds:
            errors = diagnostics["test"]["eem_error_pct_by_seed"][str(seed)]
            highk = diagnostics["test"]["highk_n2000_error_pct"][str(seed)]
            self.assertEqual(len(errors), 200)
            self.assertEqual(len(highk), 200)
            self.assertAlmostEqual(
                float(np.mean(errors)),
                multiseed["per_seed"][str(seed)]["evaluation"]["test"]["overall"]["mean_pct"],
                places=10)
        for bootstrap in diagnostics["bootstrap"]["eem_by_seed"].values():
            low, high = bootstrap["mean_ci95_pct"]
            self.assertLess(low, high)


class BaselineSeedArtifactsTests(unittest.TestCase):
    def test_baseline_aggregate_matches_seed_means(self):
        baseline = _read(BASELINE_SEEDS)
        self.assertEqual([run["seed"] for run in baseline["runs"]], [2026, 11, 29])
        for split in ("train", "validation", "test"):
            aggregate = baseline["aggregate"][split]["mean"]
            values = list(aggregate["per_seed_means_pct"].values())
            self.assertEqual(len(values), 3)
            self.assertAlmostEqual(
                aggregate["mean_of_seed_means_pct"], float(np.mean(values)), places=12)
            self.assertAlmostEqual(
                aggregate["sample_sd_ddof1_pct"], float(np.std(values, ddof=1)), places=12)
        for name in ("gmsfem", "pod_projection"):
            comparison = baseline["comparisons"][name]
            self.assertEqual(len(comparison["per_case_test_errors_pct"]), 128)
            self.assertTrue(np.isfinite(comparison["statistics"]["mean_pct"]))


if __name__ == "__main__":
    unittest.main()
