"""Algorithm checks for the ten-slot pool and differentiable history spectrum."""
import unittest
from unittest.mock import patch

import torch

from ranklab.models import Ranker, SlotLinear, SpectralBlock, gram_spectral_parts


class Panel:
    fields = ["user_id","item_id","cate"]
    seq_fields = ["item_id","item_id"]
    target_fields = ["item_id","item_id"]
    max_len = 4
    vocab_sizes = {"user_id":17,"item_id":23,"cate":14}
    visual_dim = 64


def config(domain="KuaiVideo_x1",variant="full",operator="sequence-gram"):
    return dict(model="Spectral",domain=domain,variant=variant,operator=operator,
                width=16,depth=2,alpha=.0005,gamma=.5)


class TenSlotTests(unittest.TestCase):
    def test_slot_linear_matches_independent_affine_maps_and_gradients(self):
        layer = SlotLinear(10, 5, 7).double()
        x = torch.randn(3, 10, 5, dtype=torch.double, requires_grad=True)
        expected = torch.stack([x[:, i] @ layer.weight[i] + layer.bias[i] for i in range(10)], dim=1)
        actual = layer(x)
        torch.testing.assert_close(actual, expected)
        for a, b in zip(torch.autograd.grad(actual[:, 3].sum(), (x, layer.weight, layer.bias)),
                        torch.autograd.grad(expected[:, 3].sum(), (x, layer.weight, layer.bias))):
            torch.testing.assert_close(a, b)
        grad = torch.autograd.grad(layer(x)[:, 3].sum(), layer.weight)[0]
        self.assertEqual(grad[:3].count_nonzero() + grad[4:].count_nonzero(), 0)

    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(43)

    def test_softened_gram_matches_svd_and_gradient(self):
        # Singular values are separated. Gradients can be checked against the
        # direct differentiable SVD without choosing a sign convention for U,V.
        h = torch.randn(2,4,7,requires_grad=True)
        mask = torch.ones(2,4,dtype=torch.bool)
        tau = torch.tensor(.17,requires_grad=True)
        beta = torch.tensor([0.,1.,.1],requires_grad=True)
        soft,bias = gram_spectral_parts(h,mask,tau,beta)
        u,s,vh = torch.linalg.svd(h,full_matrices=False)
        oracle = (u*s.pow(tau.sigmoid()).unsqueeze(-2))@vh
        grad = torch.randn_like(soft)
        g,t = torch.autograd.grad(soft,(h,tau),grad,retain_graph=True)
        g0,t0 = torch.autograd.grad(oracle,(h,tau),grad)
        torch.testing.assert_close(soft,oracle,atol=3e-5,rtol=3e-5)
        torch.testing.assert_close(g,g0,atol=1e-4,rtol=1e-4)
        torch.testing.assert_close(t,t0,atol=1e-4,rtol=1e-4)
        bias.square().mean().backward()
        self.assertTrue(torch.isfinite(beta.grad).all())
        self.assertGreater(beta.grad.abs().sum().item(),0)

    def test_exact_padding_isolation_and_empty_history(self):
        pool=torch.randn(2,10,16)
        seq=torch.randn(2,5,16)
        pm=torch.ones(2,10,dtype=torch.bool)
        pm[:,6:8]=False
        sm=torch.tensor([[1,0,1,1,0],[0,0,0,0,0]],dtype=torch.bool)
        for op in ("sequence-gram","pool-sdpa"):
            for mode in ("full","legacy-joint"):
                layer=SpectralBlock(16,config(variant=mode,operator=op),has_visual=False)
                h=seq.clone().requires_grad_()
                p=pool.clone().requires_grad_()
                z,y=layer(p,h,pm,sm)
                changed=torch.where(sm[:,:,None],seq,100*seq)
                other_pool=torch.where(pm[:,:,None],pool,100*pool)
                z2,y2=layer(other_pool,changed,pm,sm)
                torch.testing.assert_close(z2,z);torch.testing.assert_close(y2,y)
                self.assertEqual(z.masked_select(~pm[:,:,None]).abs().sum().item(),0.)
                self.assertEqual(y.masked_select(~sm[:,:,None]).abs().sum().item(),0.)
                z.square().sum().backward()
                self.assertTrue(torch.isfinite(h.grad).all())
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertFalse(h.grad[~sm].ne(0).any())
                self.assertFalse(p.grad[~pm].ne(0).any())

    def test_reread_order_and_matched_legacy_shape(self):
        new=SpectralBlock(16,config(),True)
        old=SpectralBlock(16,config(variant="legacy-joint"),True)
        old.load_state_dict(new.state_dict(),strict=True)
        p,h=torch.randn(2,10,16),torch.randn(2,4,16)
        pm,hm=torch.ones(2,10,dtype=torch.bool),torch.ones(2,4,dtype=torch.bool)
        with patch.object(new,"reread",wraps=new.reread) as new_read:
            z,u=new(p,h,pm,hm)
            self.assertEqual(new_read.call_count,1)
            torch.testing.assert_close(new_read.call_args.args[1],u)
            self.assertFalse(torch.allclose(u,h))
        with patch.object(old,"reread",side_effect=AssertionError("Legacy used the new re-read")):
            zold,uold=old(p,h,pm,hm)
        torch.testing.assert_close(u,uold)
        self.assertFalse(torch.allclose(z,zold))

    def test_pool_fallback_excludes_masked_slots_and_changes_logits(self):
        p=torch.randn(2,10,16,requires_grad=True)
        h=torch.randn(2,4,16,requires_grad=True)
        hm=torch.ones(2,4,dtype=torch.bool)
        for visual,nslots in ((False,8),(True,10)):
            pm=torch.ones(2,10,dtype=torch.bool)
            if not visual:
                pm[:,6:8]=False
            block=SpectralBlock(16,config(operator="pool-sdpa"),visual)
            with patch("torch.linalg.eigh",side_effect=AssertionError("eigh used in fallback")), patch("torch.linalg.svd",wraps=torch.linalg.svd) as svd:
                a,_=block(p,h,pm,hm)
                self.assertEqual(svd.call_args.args[0].shape[1],nslots)
                self.assertFalse(svd.call_args.args[0].requires_grad)
                a[:,-2:].square().sum().backward()
            self.assertTrue(torch.isfinite(block.tau.grad))
            self.assertGreater(block.tau.grad.abs().item(),0.)
            with torch.no_grad(): block.tau.add_(2.)
            b,_=block(p,h,pm,hm)
            self.assertFalse(torch.allclose(a[:,-2:],b[:,-2:]))

    def test_ranker_variants_visual_roles_and_pool_budget(self):
        batch=dict(static=torch.randint(1,12,(2,3)),history=torch.randint(0,9,(2,4,2)),
                   price=torch.tensor([1.,3.]),visual_target=torch.randn(2,64),visual_history_mean=torch.randn(2,64))
        for domain in ("TaobaoAd_x1","KuaiVideo_x1"):
            panel=Panel();panel.visual_dim=64 if domain=="KuaiVideo_x1" else 0
            for variant in ("full","legacy-joint","no-spectrum","no-mm-cross","no-fullmix-glu"):
                net=Ranker(panel,config(domain,variant))
                self.assertEqual(tuple(net.read_slots.shape),(2,16))
                self.assertFalse(torch.allclose(net.read_slots[0],net.read_slots[1]))
                calls=[]
                hook=net.blocks[0].register_forward_pre_hook(lambda _,args: calls.append((args[0].detach(),args[2].detach())))
                out=net(batch);out.sum().backward();hook.remove()
                pool,valid=calls[0]
                self.assertEqual(pool.shape[1],10)
                self.assertEqual(valid[0].sum().item(),10 if panel.visual_dim else 8)
                self.assertEqual(len(net.group),6)
                self.assertEqual(net.blocks[0].use_spectrum,variant!="no-spectrum")
                self.assertEqual(net.blocks[0].mix is None,variant=="no-fullmix-glu")
                self.assertEqual(net.blocks[0].w2 is None,variant=="no-fullmix-glu")
                self.assertEqual(hasattr(net,"cross_visual"),bool(panel.visual_dim) and variant!="no-mm-cross")
                self.assertTrue(torch.isfinite(net.read_slots.grad).all())
