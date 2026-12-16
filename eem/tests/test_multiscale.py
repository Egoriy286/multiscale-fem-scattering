"""Multiscale SNO: архитектура, масштаб выхода, обучение и сохранение."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

from eem.utils.metrics import relative_l2

REPO = Path(__file__).resolve().parents[2]
HISTORICAL = REPO / "experiments/multiscale_sample_study"


class _SyntheticDataset:
    """Минимальный датасет для проверки обучения без МКЭ-генерации."""

    def __init__(self, fields, k, theta):
        self.u_scat = fields
        self.mass_matrix = sparse.identity(fields.shape[1], format="csr")
        self.k0 = k
        self.theta = theta
        self.alpha_cells = None
        self.split_strategy = "synthetic"
        self.directory = ""
        self.split = np.asarray([0] * 16 + [1] * 6 + [2] * 6, dtype=np.int8)

    def __len__(self):
        return len(self.k0)

    def split_indices(self):
        return tuple(np.flatnonzero(self.split == value) for value in range(3))


class MultiscaleArchitectureTests(unittest.TestCase):
    """Формы, число параметров и веса ветвей."""

    def setUp(self):
        import torch
        self.torch = torch

    def test_parameter_count_matches_report(self):
        from eem.sno import MultiscaleSNO
        # Постановка multiscale_sample_study: 8 ветвей, W=8, D=4, R=20.
        model = MultiscaleSNO(3, 20, width=8, depth=4, branches=8)
        self.assertEqual(model.describe()["parameters"], 22_432)
        # Обычный SNO того же бюджета: одна ветвь, W=46, GELU.
        single = MultiscaleSNO(3, 20, width=46, depth=4, branches=1,
                               scales=[1.0], activation="gelu")
        self.assertEqual(single.describe()["parameters"], 22_488)
        branches, rank, width, depth = 8, 20, 8, 4
        formula = branches * (4 * rank * width + depth * (2 * width ** 2 + width + rank ** 2)
                              + 2 * width + 2) + 2 * branches
        self.assertEqual(model.describe()["parameters"], formula)

    def test_forward_shapes_and_weighted_branches(self):
        from eem.sno import MultiscaleSNO
        model = MultiscaleSNO(3, 7, width=4, depth=2, branches=3,
                              scales=(1.0, 10.0, 100.0))
        features = self.torch.randn(5, 3)
        output = model(features)
        self.assertEqual(tuple(output.shape), (5, 7, 2))
        self.assertTrue(self.torch.isfinite(output).all())
        contributions = model.branch_contributions(features)
        self.assertEqual(tuple(contributions.shape), (5, 3, 7, 2))
        self.torch.testing.assert_close(contributions.sum(dim=1), output)
        manual = sum(float(weight) * branch(float(scale) * features)
                     for weight, scale, branch in zip(model.gamma.detach(), model.scales.detach(),
                                                      model.branches))
        self.torch.testing.assert_close(output, manual)

    def test_initial_scales_and_gamma(self):
        from eem.sno import DEFAULT_SCALES, MultiscaleSNO
        model = MultiscaleSNO(3, 5, width=4, depth=1)
        diagnostics = model.branch_diagnostics()
        self.assertEqual(diagnostics["scales"], list(DEFAULT_SCALES))
        self.assertTrue(np.allclose(diagnostics["gamma"], 1.0 / len(DEFAULT_SCALES)))
        self.assertAlmostEqual(float(model.gamma.detach().sum()), 1.0)

    def test_both_activations_are_supported(self):
        from eem.sno import MultiscaleSNO
        features = self.torch.randn(4, 3)
        for activation in ("sine", "gelu"):
            model = MultiscaleSNO(3, 5, width=4, depth=2, branches=2,
                                  scales=(1.0, 10.0), activation=activation)
            self.assertEqual(model.describe()["activation"], activation)
            self.assertTrue(self.torch.isfinite(model(features)).all())

    def test_constructor_and_input_validation(self):
        from eem.sno import MultiscaleSNO
        with self.assertRaises(ValueError):
            MultiscaleSNO(3, 5, branches=3)
        with self.assertRaises(ValueError):
            MultiscaleSNO(3, 5, branches=2, scales=(1.0,))
        with self.assertRaises(ValueError):
            MultiscaleSNO(3, 5, branches=2, scales=(1.0, 0.0))
        with self.assertRaises(ValueError):
            MultiscaleSNO(3, 5, branches=2, scales=(1.0, float("inf")))
        with self.assertRaises(ValueError):
            MultiscaleSNO(3, 5, activation="relu")
        with self.assertRaises(ValueError):
            MultiscaleSNO(0, 5)
        model = MultiscaleSNO(3, 5, branches=2, scales=(1.0, 10.0))
        with self.assertRaises(ValueError):
            model(self.torch.randn(2, 4))

    def test_operator_config(self):
        from eem.models import OperatorConfig
        default = OperatorConfig().validate()
        self.assertEqual(default.architecture, "sno")
        self.assertIsNone(default.scales)
        multiscale = OperatorConfig(architecture="multiscale", branches=8).validate()
        self.assertEqual(len(multiscale.scales), 8)
        self.assertEqual(multiscale.activation, "gelu")
        with self.assertRaises(ValueError):
            OperatorConfig(architecture="multiscale", branches=3).validate()
        with self.assertRaises(ValueError):
            OperatorConfig(architecture="multiscale", activation="relu").validate()
        with self.assertRaises(ValueError):
            OperatorConfig(architecture="other").validate()


class MultiscaleOperatorTests(unittest.TestCase):
    """Сквозной путь: датасет → POD → multiscale SNO → метрика → save/load."""

    @classmethod
    def setUpClass(cls):
        from eem.datasets import DatasetConfig, generate_dataset
        from eem.models import OperatorConfig, PODOperator
        cls.temporary = tempfile.TemporaryDirectory(prefix="eem-multiscale-")
        cls.directory = Path(cls.temporary.name) / "dataset"
        config = DatasetConfig(k_range=(1.0, 2.0), n_frequencies=4, n_directions=2,
                               h=0.1, n_coarse=20, quadrature_order=4,
                               split_fractions=(0.5, 0.25, 0.25), seed=13,
                               mesh_backend="gmsh")
        cls.dataset = generate_dataset(cls.directory, config, progress=None)
        cls.operator = PODOperator.fit(
            cls.dataset,
            OperatorConfig(rank=4, width=4, depth=1, architecture="multiscale",
                           branches=2, scales=(1.0, 10.0), activation="sine",
                           learning_rate=5e-3, epochs=3, patience=3, seed=23),
            progress=None)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_operator_is_multiscale_and_saves_architecture(self):
        from eem.models import PODOperator
        from eem.sno import MultiscaleSNO
        self.assertIsInstance(self.operator.network, MultiscaleSNO)
        self.assertEqual(self.operator.describe()["architecture"], "multiscale")
        self.assertEqual(self.operator.describe()["branches"], 2)
        self.assertGreater(self.operator.normalizer["coefficient_scale"], 0.0)
        with tempfile.TemporaryDirectory() as directory:
            self.operator.save(directory)
            restored = PODOperator.load(directory)
            self.assertIsInstance(restored.network, MultiscaleSNO)
            self.assertEqual(restored.config.scales, (1.0, 10.0))
            self.assertEqual(restored.describe()["parameters"],
                             self.operator.describe()["parameters"])

    def test_coefficient_scale_is_applied_once(self):
        indices = self.dataset.split_indices()[2]
        scale = float(self.operator.normalizer["coefficient_scale"])
        features = self.operator._scaled(np.asarray(self.dataset.k0)[indices],
                                         np.asarray(self.dataset.theta)[indices])
        self.operator.network.eval()
        with self.torch.no_grad():
            raw = self.operator.network(self.torch.from_numpy(features.astype(np.float32))).numpy()
        expected = scale * (raw[..., 0] + 1j * raw[..., 1])
        np.testing.assert_allclose(
            self.operator.coefficients(np.asarray(self.dataset.k0)[indices],
                                       np.asarray(self.dataset.theta)[indices]),
            expected, rtol=1e-5, atol=1e-7)
        fields = self.operator.predict_dataset(self.dataset, indices)
        np.testing.assert_allclose(fields, self.operator.basis.decode(expected),
                                   rtol=1e-6, atol=1e-8)

    def test_training_loss_is_the_field_metric(self):
        from eem.models.emd import _prepare, relative_loss
        validation = self.dataset.split_indices()[1]
        prediction = self.operator.predict_dataset(self.dataset, validation)
        truth = np.asarray(self.dataset.u_scat)[validation]
        field_error = float(np.mean(relative_l2(self.dataset.mass_matrix, truth, prediction)))
        prepared = _prepare(self.operator, self.dataset, validation)
        self.operator.network.eval()
        with self.torch.no_grad():
            network_prediction = self.operator.network(prepared["features"])
        error = ((network_prediction - prepared["coefficients"]) ** 2).sum(dim=(1, 2))
        loss = relative_loss(error, prepared["residual"], prepared["norm"])
        self.assertAlmostEqual(float(loss), field_error, places=6)
        self.assertEqual(prediction.shape, (len(validation), self.dataset.ndofs))

    def test_history_and_branch_diagnostics(self):
        self.assertEqual(len(self.operator.history), 3)
        diagnostics = self.operator.describe()["branch_diagnostics"]
        self.assertEqual(len(diagnostics["scales"]), 2)
        self.assertEqual(len(diagnostics["gamma"]), 2)
        self.assertTrue(np.all(np.isfinite(diagnostics["scales"])))
        self.assertTrue(np.all(np.isfinite(diagnostics["gamma"])))

    def test_save_load_predictions_match(self):
        from eem.models import PODOperator
        k = np.asarray(self.dataset.k0)[:2]
        theta = np.asarray(self.dataset.theta)[:2]
        with tempfile.TemporaryDirectory() as directory:
            self.operator.save(directory)
            restored = PODOperator.load(directory)
            np.testing.assert_allclose(restored(k, theta), self.operator(k, theta),
                                       rtol=1e-6, atol=1e-8)

    @property
    def torch(self):
        import torch
        return torch


class MultiscaleTrainingImprovesTests(unittest.TestCase):
    """Сеть действительно учится: потеря на гладких данных падает."""

    def test_training_reduces_train_loss(self):
        from eem.models import OperatorConfig, PODOperator
        from eem.tests.test_learning import synthetic_fields
        fields = synthetic_fields(samples=28, nodes=40, seed=7)
        k = np.linspace(1.0, 2.0, len(fields))
        angles = np.linspace(0.0, 2.0, len(fields))
        dataset = _SyntheticDataset(fields, k, angles)

        operator = PODOperator.fit(
            dataset, OperatorConfig(rank=4, width=16, depth=2, architecture="multiscale",
                                    branches=2, scales=(1.0, 10.0), activation="sine",
                                    learning_rate=1e-2, epochs=40, batch_size=8,
                                    patience=40, seed=5), progress=None)
        self.assertLess(operator.history[-1]["train"], operator.history[0]["train"])


@unittest.skipUnless(
    (HISTORICAL / "runs/n1000/mscale_sno/seed_11/predictions.npz").exists()
    and (HISTORICAL / "cache/n1000/sno/sno_preprocessing.npz").exists(),
    "нет сохранённых артефактов multiscale_sample_study")
class HistoricalCheckpointTests(unittest.TestCase):
    """Проверка совместимости с checkpoint'ом исходной серии (локальные артефакты)."""

    def test_loads_and_reproduces_saved_predictions(self):
        import torch
        from eem.sno import MultiscaleSNO
        cache = HISTORICAL / "cache/n1000/sno"
        run = HISTORICAL / "runs/n1000/mscale_sno/seed_11"
        model = MultiscaleSNO(3, 20, width=8, depth=4, branches=8, activation="sine")
        model.load_state_dict(
            torch.load(run / "model.pt", map_location="cpu", weights_only=False)["state_dict"],
            strict=True)
        model.eval()
        with np.load(cache / "sno_preprocessing.npz", allow_pickle=False) as archive:
            inputs, scale = archive["inputs"], float(archive["scale"])
        with np.load(cache / "pod.npz", allow_pickle=False) as archive:
            mean, modes = archive["mean"], archive["modes"]
        with np.load(run / "predictions.npz", allow_pickle=False) as archive:
            indices, saved = archive["indices"], archive["prediction"]
        with torch.no_grad():
            prediction = model(torch.from_numpy(inputs[indices])).numpy().astype(np.float64)
        fields = mean[None, :] + (scale * (prediction[..., 0]
                                          + 1j * prediction[..., 1])) @ modes.T
        error = np.linalg.norm(fields - saved, axis=1) / np.linalg.norm(saved, axis=1)
        self.assertLess(float(error.max()), 1e-5)


class BandStudyTests(unittest.TestCase):
    """Три диапазона: служебные функции и наличие сохранённого отчёта."""

    def test_band_helpers_and_saved_results(self):
        import importlib.util
        import json
        path = REPO / "eem/multiscale-sno/bands.py"
        spec = importlib.util.spec_from_file_location("eem_multiscale_bands", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        stats = module._metric_stats(np.asarray([0.01, 0.02, 0.03]))
        self.assertAlmostEqual(stats["mean_pct"], 2.0)
        self.assertAlmostEqual(stats["median_pct"], 2.0)
        self.assertAlmostEqual(stats["max_pct"], 3.0)

        class Dataset:
            k0 = np.asarray([0.0, 1.0, 0.0, 2.0])

            @staticmethod
            def split_indices():
                return (np.asarray([0, 1]), np.asarray([2, 3]),
                        np.asarray([], dtype=np.int64))

        np.testing.assert_array_equal(module._positive_indices(Dataset(), "train"),
                                      np.asarray([1]))
        np.testing.assert_array_equal(module._positive_indices(Dataset(), "validation"),
                                      np.asarray([3]))

        results = json.loads(
            (REPO / "eem/multiscale-sno/results/bands.json").read_text(encoding="utf-8"))
        self.assertEqual(set(results["bands"]), {"low", "mid", "high"})
        for band in results["bands"].values():
            self.assertEqual(set(band["models"]), {"multiscale", "single", "sno"})
            for model in band["models"].values():
                self.assertIn("test_mean_pct", model)
                self.assertTrue(np.isfinite(model["test_mean_pct"]["mean"]))

        fine = json.loads((REPO / "eem/multiscale-sno/results/fine_protocol.json").read_text(
            encoding="utf-8"))
        self.assertIn("evaluation", fine)
        self.assertIn("reference_highk", fine)
        self.assertEqual(set(fine["evaluation"]["test"]["by_band"]),
                         {"low", "mid", "high"})

        diagnostics = json.loads(
            (REPO / "eem/multiscale-sno/results/fine_diagnostics.json").read_text(
                encoding="utf-8"))
        self.assertEqual(diagnostics["test"]["samples"], 200)
        self.assertEqual(len(diagnostics["test"]["k"]), 200)
        self.assertEqual(set(diagnostics["test"]["highk_n2000_error_pct"]),
                         {"11", "29", "47"})
        for errors in diagnostics["test"]["highk_n2000_error_pct"].values():
            self.assertEqual(len(errors), 200)
        self.assertAlmostEqual(
            diagnostics["statistics"]["eem_by_seed"]["11"]["mean_pct"],
            fine["evaluation"]["test"]["overall"]["mean_pct"], places=12)


if __name__ == "__main__":
    unittest.main()
