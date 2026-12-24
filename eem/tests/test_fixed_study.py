"""Numerical invariants of the fixed-angle surrogate pipeline."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from eem.fixed_study.fno import G, transfer
from eem.fixed_study.sno import ParallelBranches
from eem.fixed_study.data import _stratified_band
from eem.sno.multiscale import MultiscaleSNO


class FixedStudyTests(unittest.TestCase):
    def test_frequency_band_plan_is_stratified_reproducible_and_disjoint(self):
        for lo, hi, counts, seed in (
            (4.0, 6.0, (500, 50, 50), 62121),
            (6.0, 20.0, (1500, 150, 150), 62122),
        ):
            k, split = _stratified_band(lo, hi, counts, seed)
            k_again, split_again = _stratified_band(lo, hi, counts, seed)
            np.testing.assert_array_equal(k, k_again)
            np.testing.assert_array_equal(split, split_again)
            np.testing.assert_array_equal(np.bincount(split, minlength=3), counts)
            self.assertEqual(len(np.unique(k)), sum(counts))
            self.assertTrue(np.all(k > lo))
            self.assertTrue(np.all(k <= hi))
            self.assertEqual(k[counts[0] - 1], hi)
            for label in (1, 2):
                heldout = k[split == label]
                self.assertTrue(np.all(heldout < hi))

    def test_transfer_reproduces_bilinear_fields(self):
        xy = np.array([[-2, -2], [2, 2], [-2, 2], [0.37, -0.29], [1.9, 2.0]])
        with patch("eem.fixed_study.fno.geometry", return_value=(xy, None)):
            T = transfer()
        x, y = np.meshgrid(np.linspace(-2, 2, G), np.linspace(-2, 2, G))

        def polynomial(a, b):
            return 1 + 2 * a - 4 * b + 3 * a * b

        np.testing.assert_allclose(
            T @ polynomial(x, y).ravel(), polynomial(*xy.T), atol=1e-13
        )

    def test_branch_stack_matches_forward_and_derivative(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            net = MultiscaleSNO(3, 12, activation="sine").double()
            vector = ParallelBranches(net)
            x = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
            a, b = net(x), vector(x)
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(
                torch.autograd.grad(a.sum(), x)[0], torch.autograd.grad(b.sum(), x)[0]
            )
