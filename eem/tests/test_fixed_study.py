"""Numerical invariants of the fixed-angle surrogate pipeline."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from eem.fixed_study.fno import G, transfer
from eem.fixed_study.sno import ParallelBranches
from eem.sno.multiscale import MultiscaleSNO


class FixedStudyTests(unittest.TestCase):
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
