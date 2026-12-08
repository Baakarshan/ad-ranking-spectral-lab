"""Numerical and coverage checks; synthetic rows never enter experiments/."""
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from ranklab.metrics import one_task
from ranklab.models import Ranker, rank_stats, spectral_parts
from ranklab.plan import BASES, DOMAINS, jobs, recipe
from ranklab.train import cosine


class Panel:
    fields=["user_id","item_id"]
    seq_fields=["item_id","item_id"]
    target_fields=["item_id","item_id"]
    max_len=4
    vocab_sizes={"user_id":15,"item_id":25}
    visual_dim=64


class Ranking(unittest.TestCase):
    def test_all_baselines_and_ablations(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        for c in jobs():
            p=Panel()
            p.visual_dim=64 if c["domain"]==DOMAINS[1] else 0
            b={"static":torch.randint(1,12,(3,2)),"history":torch.randint(1,14,(3,4,2)),"price":torch.tensor([0.,1.,34000.]),
               "visual_target":torch.rand(3,64),"visual_history_mean":torch.rand(3,64)}
            b["history"][0]=0
            net=Ranker(p,dict(c,operator="pool-sdpa"))
            diag=[]
            logits=net(b,diag)
            self.assertEqual(logits.shape,(3,))
            logits.sum().backward()
            self.assertTrue(torch.isfinite(logits).all(),c["name"])
            self.assertTrue(all(torch.isfinite(u.grad).all() for u in net.parameters() if u.grad is not None),c["name"])
            self.assertEqual(len(diag),c["depth"])

    def test_matrix_and_spectra(self):
        configs=jobs({d:"OneTrans" for d in DOMAINS})
        self.assertEqual(len({c["name"] for c in configs}),19)
        self.assertEqual([sum(c["family"]==phase for c in configs) for phase in "ABCD"],[5,4,6,4])
        self.assertEqual({(c["scale"],c["depth"],c["width"]) for c in configs},
                         {("small",2,128),("base",3,256),("large",6,384)})
        self.assertEqual({c["domain"] for c in configs if c["seed"]!=2026},{"TaobaoAd_x1"})
        e,f=rank_stats(torch.eye(3)[None],torch.eye(3)[None])
        self.assertAlmostEqual(e,3)
        self.assertAlmostEqual(f,1)
        h=torch.diag(torch.tensor([4.,1.]))[None]
        tau=torch.zeros((),requires_grad=True)
        values,_=spectral_parts(h,tau,torch.tensor([0.,1.,0.]))
        self.assertTrue(torch.allclose(values,torch.diag(torch.tensor([2.,1.]))[None]))
        values.sum().backward()
        self.assertGreater(tau.grad.item(),0)

    def test_gauc(self):
        y=np.array([0,1,1,0,1,1])
        p=np.array([.1,.9,.8,.4,.4,.3])
        u=np.array([1,1,1,2,2,3])
        v=one_task(y,p,u)
        self.assertAlmostEqual(v["gauc"],(3+2*.5)/5)
        self.assertEqual(v["gauc_rows"],5)
        self.assertEqual(v["gauc_users"],2)
        self.assertLess(cosine(0,100),cosine(4,100))
        self.assertLess(cosine(99,100),cosine(10,100))

    def test_extreme_logits_and_grouped_ties(self):
        from sklearn.metrics import roc_auc_score
        logits=np.array([40,41,70,-70,1,1,1],np.float32)
        y=np.array([0,1,0,1,0,1,1],np.uint8)
        users=np.array([2,2,4,4,5,5,6])
        result=one_task(y,logits,users,from_logits=True)
        self.assertAlmostEqual(result['auc'],roc_auc_score(y,logits))
        self.assertAlmostEqual(result['gauc'],.5)
        self.assertEqual(result['gauc_rows'],6)
        loss=torch.nn.functional.binary_cross_entropy_with_logits(torch.tensor(logits).double(),torch.tensor(y).double())
        self.assertAlmostEqual(result['logloss'],loss.item(),places=12)
