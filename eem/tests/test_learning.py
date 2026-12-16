"""POD, SNO и связка encoder-model-decoder: формы, точность, обучение, хранение."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from eem.pod import PODBasis, SVDBasis, load_basis
from eem.tests.test_fem import HAVE_FEM
from eem.utils.metrics import mass_norm2, relative_l2


def sparse_mass(nodes: int):
    from scipy import sparse
    return sparse.identity(nodes, format="csr", dtype=np.float64)


def synthetic_fields(samples: int = 24, nodes: int = 40, seed: int = 1) -> np.ndarray:
    """Гладкое семейство комплексных полей с быстрым спадом спектра."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(-1.0, 1.0, nodes)
    x, y = np.meshgrid(grid, grid, indexing="ij")
    x, y = x.ravel(), y.ravel()
    parameters = rng.uniform(0.5, 2.0, size=(samples, 3))
    fields = np.empty((samples, len(x)), dtype=np.complex128)
    for index, (first, second, third) in enumerate(parameters):
        fields[index] = (np.exp(1j * first * x) * np.cos(second * y)
                         + 0.5 * third * np.sin(3 * x + y))
    return fields


class PODTests(unittest.TestCase):
    """Базис ортонормирован в M, ошибка усечения согласована с проекцией."""

    def setUp(self):
        self.fields = synthetic_fields()
        self.mass = None

    def test_orthonormality_and_roundtrip(self):
        basis = PODBasis.fit(self.fields, rank=8, mass=self.mass)
        self.assertEqual(basis.rank, 8)
        self.assertLess(basis.orthogonal_defect(), 1e-10)
        full = PODBasis.fit(self.fields, rank=len(self.fields), mass=self.mass)
        reconstruction = full.reconstruct(self.fields)
        self.assertLess(float(np.max(np.abs(reconstruction - self.fields))), 1e-6)

    def test_truncation_decreases_with_rank(self):
        """Больше мод — меньше ошибка усечения и ошибка проекции."""
        truncated, measured = [], []
        for rank in (2, 4, 6, 8):
            basis = PODBasis.fit(self.fields, rank=rank, mass=self.mass)
            truncated.append(basis.truncation_error())
            measured.append(float(np.mean(basis.projection_error(self.fields))))
        self.assertTrue(all(later < earlier for earlier, later in zip(truncated, truncated[1:])), truncated)
        self.assertTrue(all(later < earlier for earlier, later in zip(measured, measured[1:])), measured)
        self.assertLess(measured[-1], 1e-2)

    def test_norm_identity(self):
        """‖u − mean‖² = ‖c‖² + ‖r‖² — основа обучения в коэффициентах."""
        basis = PODBasis.fit(self.fields, rank=5, mass=self.mass)
        coefficients = basis.encode(self.fields)
        reconstruction = basis.decode(coefficients)
        centred = np.sum(np.abs(self.fields - basis.mean) ** 2, axis=1)
        residual = np.sum(np.abs(self.fields - reconstruction) ** 2, axis=1)
        self.assertTrue(np.allclose(np.sum(np.abs(coefficients) ** 2, axis=1) + residual,
                                    centred, rtol=1e-10, atol=1e-12))

    def test_rank_cannot_exceed_samples(self):
        basis = PODBasis.fit(self.fields[:4], rank=16, mass=self.mass)
        self.assertLessEqual(basis.rank, 4)

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pod.npz"
            basis = PODBasis.fit(self.fields, rank=6, mass=self.mass)
            basis.save(path)
            restored = PODBasis.load(path)
            self.assertEqual(restored.rank, basis.rank)
            self.assertTrue(np.allclose(restored.modes, basis.modes))
            self.assertTrue(np.allclose(restored.encode(self.fields), basis.encode(self.fields)))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            PODBasis.fit(np.zeros((0, 4)), rank=2)
        with self.assertRaises(ValueError):
            PODBasis.fit(self.fields, rank=-1)
        basis = PODBasis.fit(self.fields, rank=4, mass=self.mass)
        with self.assertRaises(ValueError):
            basis.decode(np.zeros(3, dtype=complex))


class SNOTests(unittest.TestCase):
    """Спектральные слои: формы, число параметров, оба базиса."""

    def setUp(self):
        import torch
        self.torch = torch

    def test_forward_shapes(self):
        from eem.sno import SpectralNeuralOperator
        for basis in ("chebyshev", "fourier"):
            model = SpectralNeuralOperator(token_dim=4, length=16, width=8, depth=2,
                                           modes=5, basis=basis)
            tokens = self.torch.randn(3, 16, 4)
            output = model(tokens)
            self.assertEqual(tuple(output.shape), (3, 16, 2))
            report = model.describe()
            self.assertEqual(report["parameters"], sum(p.numel() for p in model.parameters()))
            self.assertLess(report["parameters"], 4000)

    def test_input_validation(self):
        from eem.sno import SpectralNeuralOperator
        model = SpectralNeuralOperator(token_dim=4, length=8, width=4, depth=1, modes=3)
        with self.assertRaises(ValueError):
            model(self.torch.randn(2, 8, 5))
        with self.assertRaises(ValueError):
            SpectralNeuralOperator(token_dim=3, length=8, width=4, depth=1, modes=3,
                                   basis="legendre")

    def test_fourier_modes_are_clamped_to_rfft(self):
        """У rfft length//2+1 частот: modes=length не должен ронять слой."""
        import torch
        from eem.sno import SpectralNeuralOperator
        network = SpectralNeuralOperator(3, 24, width=8, depth=2, modes=24, basis="fourier")
        tokens = torch.randn(2, 24, 3)
        self.assertEqual(tuple(network(tokens).shape), (2, 24, 2))
        conv = [module for module in network.modules()
                if type(module).__name__ == "SpectralConv1d"][0]
        self.assertEqual(conv.modes, 13)

    def test_chebyshev_matrices_are_inverse(self):
        from eem.sno import chebyshev_matrices
        matrix, inverse = chebyshev_matrices(9)
        self.assertTrue(np.allclose(matrix @ inverse, np.eye(9), atol=1e-10))


@unittest.skipUnless(HAVE_FEM, "нужен complex DOLFINx (контейнер dolfinx-complex)")
class SVDBasisTests(unittest.TestCase):
    """Покомпонентный SVD-базис: Re и Im раскладываются независимо."""

    @classmethod
    def setUpClass(cls):
        cls.fields = synthetic_fields()
        cls.mass = sparse_mass(len(cls.fields[0]))
        cls.basis = SVDBasis.fit(cls.fields, rank=(6, 4), mass=cls.mass)

    def test_component_ranks_and_length(self):
        self.assertEqual(self.basis.rank_real, 6)
        self.assertEqual(self.basis.rank_imag, 4)
        self.assertEqual(self.basis.rank, 10)
        self.assertEqual(self.basis.length, 6)
        self.assertEqual(self.basis.encode(self.fields[0]).shape, (6,))

    def test_orthonormality_and_roundtrip(self):
        self.assertLess(self.basis.orthogonal_defect(), 1e-9)
        decoded = self.basis.decode(self.basis.encode(self.fields))
        self.assertLess(float(np.max(np.abs(decoded - self.fields))), 10.0)
        # на обучающих снимках ошибка усечения совпадает с проекционной
        self.assertLess(float(np.mean(self.basis.projection_error(self.fields))), 1e-1)

    def test_norm_identity(self):
        """‖u − mean‖² = ‖c_Re‖² + ‖c_Im‖² + ‖r⊥‖² — основа функции потерь."""
        coefficients = self.basis.encode(self.fields)
        centred = mass_norm2(self.mass, self.fields - self.basis.mean)
        coefficients_norm = np.sum(np.abs(coefficients) ** 2, axis=1)
        residual = mass_norm2(self.mass, self.fields - self.basis.reconstruct(self.fields))
        np.testing.assert_allclose(centred, coefficients_norm + residual, rtol=1e-9, atol=1e-9)

    def test_truncation_decreases_with_rank(self):
        errors = [SVDBasis.fit(self.fields, rank=(rank, rank), mass=self.mass).truncation_error()
                  for rank in (2, 4, 6, 8)]
        self.assertTrue(all(later < earlier for earlier, later in zip(errors, errors[1:])), errors)

    def test_save_load_and_dispatch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pod.npz"
            self.basis.save(path)
            restored = load_basis(path)
            self.assertIsInstance(restored, SVDBasis)
            self.assertEqual(restored.rank, self.basis.rank)
            np.testing.assert_allclose(restored.encode(self.fields), self.basis.encode(self.fields))

    def test_training_with_svd_basis(self):
        from eem.datasets import DatasetConfig, generate_dataset
        from eem.models import OperatorConfig, PODOperator
        with tempfile.TemporaryDirectory() as directory:
            # Небольшой, но невырожденный набор: при k=0 в validation выбор
            # checkpoint по нулевой ошибке теряет смысл.
            dataset = generate_dataset(Path(directory) / "dataset",
                                       DatasetConfig(k_range=(1.0, 2.0),
                                                     n_frequencies=6, n_directions=2, h=0.1,
                                                     n_coarse=20, quadrature_order=4,
                                                     split_fractions=(0.5, 0.25, 0.25),
                                                     seed=7, mesh_backend="gmsh"),
                                       progress=None)
            operator = PODOperator.fit(dataset, OperatorConfig(rank=6, rank_imag=4,
                                                               spatial_basis="svd", width=8,
                                                               depth=1, epochs=12, patience=12,
                                                               seed=5), progress=None)
            self.assertIsInstance(operator.basis, SVDBasis)
            self.assertEqual(operator.coefficients(dataset.k0[0], dataset.theta[0]).shape,
                             (1, operator.basis.length))
            self.assertLess(operator.evaluate(dataset, "test")["mean"], 1.0)


class OperatorTrainingTests(unittest.TestCase):
    """Сквозной тест: маленький датасет → обучение → предсказание → сохранение."""

    @classmethod
    def setUpClass(cls):
        from eem.datasets import DatasetConfig, generate_dataset
        cls.temporary = tempfile.TemporaryDirectory(prefix="eem-learning-")
        config = DatasetConfig(k_range=(1.,2.),n_frequencies=6, n_directions=2, h=0.1, n_coarse=20,
                               quadrature_order=4, split_fractions=(0.5, 0.25, 0.25),
                               seed=7, mesh_backend="gmsh")
        cls.directory = Path(cls.temporary.name) / "dataset"
        cls.dataset = generate_dataset(cls.directory, config, progress=None)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_fit_predict_and_evaluate(self):
        from eem.models import OperatorConfig, PODOperator
        operator = PODOperator.fit(self.dataset,
                                   OperatorConfig(rank=8, width=16, depth=2, spectral_modes=4,
                                                  epochs=12, patience=12, learning_rate=5e-3,
                                                  seed=3), progress=None)
        self.assertLess(operator.basis.orthogonal_defect(), 1e-6)
        self.assertLess(operator.history[-1]["train"], operator.history[0]["train"])
        report = operator.evaluate(self.dataset, "test")
        self.assertIn("mean", report)
        self.assertEqual(report["samples"], len(self.dataset.split_indices()[2]))
        self.assertLess(report["mean"], 1.0)
        coefficients = operator.coefficients(self.dataset.k0, self.dataset.theta)
        self.assertEqual(coefficients.shape, (len(self.dataset), operator.basis.rank))
        fields = operator.predict(self.dataset.k0[0], self.dataset.theta[0])
        self.assertEqual(fields.shape, (1, self.dataset.ndofs))

    def test_loss_matches_field_metric(self):
        """Та же величина, что считает метрика поля (проверка формулы потерь)."""
        from eem.models import OperatorConfig, PODOperator
        operator = PODOperator.fit(self.dataset,
                                   OperatorConfig(rank=6, width=8, depth=1, spectral_modes=3,
                                                  epochs=2, patience=2, seed=5),
                                   progress=None)
        indices = self.dataset.split_indices()[1]
        prediction = operator.predict_dataset(self.dataset, indices)
        truth = np.asarray(self.dataset.u_scat)[indices]
        field_error = float(np.mean(relative_l2(self.dataset.mass_matrix, truth, prediction)))
        coefficients = operator.coefficients(np.asarray(self.dataset.k0)[indices],
                                             np.asarray(self.dataset.theta)[indices])
        target = operator.basis.encode(truth)
        residual = np.maximum(mass_norm2(self.dataset.mass_matrix, truth - operator.basis.mean)
                              - np.sum(np.abs(target) ** 2, axis=1), 0.0)
        loss = float(np.mean(np.sqrt((np.sum(np.abs(coefficients - target) ** 2, axis=1) + residual)
                                     / mass_norm2(self.dataset.mass_matrix, truth))))
        self.assertLess(abs(loss - field_error), 1e-5)

    def test_save_load_equivalence(self):
        from eem.models import OperatorConfig, PODOperator
        operator = PODOperator.fit(self.dataset,
                                   OperatorConfig(rank=6, width=8, depth=1, spectral_modes=3,
                                                  epochs=2, patience=2, seed=11),
                                   progress=None)
        with tempfile.TemporaryDirectory() as directory:
            operator.save(directory)
            restored = PODOperator.load(directory)
            first = operator.predict(self.dataset.k0[0], self.dataset.theta[0])
            second = restored.predict(self.dataset.k0[0], self.dataset.theta[0])
            self.assertLess(float(np.max(np.abs(first - second))), 1e-6)

    def test_save_stores_geometry(self):
        """Каталог запуска самодостаточен: геометрия рядом с весами, без датасета."""
        from eem.models import OperatorConfig, PODOperator, load_geometry
        operator = PODOperator.fit(self.dataset,
                                   OperatorConfig(rank=6, width=8, depth=1, spectral_modes=3,
                                                  epochs=2, patience=2, seed=17),
                                   progress=None)
        with tempfile.TemporaryDirectory() as directory:
            operator.save(directory)
            geometry = load_geometry(directory)
            self.assertIsNotNone(geometry)
            self.assertEqual(geometry.nodes, self.dataset.ndofs)
            self.assertEqual(geometry.triangles.shape[1], 3)
            restored = PODOperator.load(directory)
            self.assertEqual(restored.geometry().nodes, self.dataset.ndofs)

    def test_inference_grid_and_call(self):
        """Инференс без FEM: оператор вызывается как функция и считает сетку запросов."""
        from eem.models import OperatorConfig, PODOperator
        operator = PODOperator.fit(self.dataset,
                                   OperatorConfig(rank=6, width=8, depth=1, spectral_modes=3,
                                                  epochs=2, patience=2, seed=13),
                                   progress=None)
        ks = np.asarray([1.2, 1.7])
        thetas = np.asarray([0.1, 0.9, 2.4])

        grid = operator.predict_grid(ks, thetas)
        self.assertEqual(grid.shape, (2, 3, self.dataset.ndofs))
        for i, k in enumerate(ks):
            for j, theta in enumerate(thetas):
                np.testing.assert_allclose(grid[i, j], operator(k, theta)[0],
                                           rtol=1e-6, atol=1e-7)

        self.assertEqual(operator.coefficients(ks, thetas[0]).shape,
                         (2, operator.basis.rank))
        self.assertEqual(np.asarray(operator(ks, thetas[0])).shape, (2, self.dataset.ndofs))
        self.assertEqual(operator.predict_dataset(self.dataset, [0, 1]).shape,
                         (2, self.dataset.ndofs))

    def test_default_modes_are_untruncated(self):
        """По умолчанию спектральная свёртка не усекается: modes = rank."""
        from eem.models import OperatorConfig
        self.assertEqual(OperatorConfig(rank=24).validate().spectral_modes, 24)
        self.assertEqual(OperatorConfig(rank=8, spectral_modes=3).validate().spectral_modes, 3)
        self.assertEqual(OperatorConfig(rank=16, material_rank=30).validate().spectral_modes, 30)
        with self.assertRaises(ValueError):
            OperatorConfig(spectral_modes=0).validate()

    def test_invalid_config(self):
        from eem.models import OperatorConfig
        with self.assertRaises(ValueError):
            OperatorConfig(rank=0).validate()
        with self.assertRaises(ValueError):
            OperatorConfig(basis="legendre").validate()


if __name__ == "__main__":
    unittest.main()
