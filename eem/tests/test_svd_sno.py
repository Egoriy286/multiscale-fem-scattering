import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.sparse import diags

from eem.models import SVDSNOStudy, PODOperator
from eem.utils.metrics import relative_l2


class StudyTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.data = SimpleNamespace(k0=np.linspace(.1,4,24), theta=np.zeros(24),
            u_scat=rng.normal(size=(24,16))+1j*rng.normal(size=(24,16)),
            mass_matrix=diags(np.arange(1.,17.)).tocsr(),
            split_indices=lambda: (np.arange(16),np.arange(16,20),np.arange(20,24)))

    def test_models(self):
        study = SVDSNOStudy.prepare(self.data,rank=4)
        np.testing.assert_allclose(study.basis.mean,self.data.u_scat[:16].mean(0))
        for multi in [False,True]:
            op = study.fit(multiscale=multi,epochs=2,batch_size=7,check_every=1)
            self.assertEqual(op.network.branch_count,8 if multi else 1)
            self.assertEqual(op.basis.length,4)
            ids = self.data.split_indices()[1]
            y = op.predict_dataset(self.data,ids)
            err = relative_l2(self.data.mass_matrix,self.data.u_scat[ids],y)
            self.assertAlmostEqual(op.best['validation'],err.mean(),places=5)
            with tempfile.TemporaryDirectory() as dest:
                op.save(dest)
                loaded = PODOperator.load(dest,device='cpu')
                np.testing.assert_allclose(y,loaded.predict_dataset(self.data,ids))

    def test_frequency_leak(self):
        self.data.k0[-1] = self.data.k0[0]
        with self.assertRaisesRegex(ValueError,'leakage'):
            SVDSNOStudy.prepare(self.data,rank=4)

    def test_heldout_labels_do_not_change_fit(self):
        a = SVDSNOStudy.prepare(self.data,4)
        self.data.u_scat[20:] *= 100
        b = SVDSNOStudy.prepare(self.data,4)
        self.assertEqual(a.normalizer,b.normalizer)
        np.testing.assert_array_equal(a.basis.real.modes,b.basis.real.modes)
        np.testing.assert_array_equal(a.basis.imag.modes,b.basis.imag.modes)
