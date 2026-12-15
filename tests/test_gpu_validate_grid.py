"""Input, seed-selection and denominator checks, independent of CUDA."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts import gpu_validate_grid as grid, gpu_validation_tables as tables


def point(nu, af=1., ok=True):
    return dict(w=np.arange(-1, 2.),sig=np.full(3,-1j),Gloc=np.full((3,12),-1j*af),
                dm=np.eye(12),hist=np.ones((4,10)),mu=0.,nf=.5,nu=nu,converged=ok,attempt=0)


class GridTests(unittest.TestCase):
    def test_grid_gaps_and_attained_values(self):
        self.assertEqual(grid.targets_from_nu(np.array([-.00005,.099998,.300001])), [0.,.1,.3])
        for values in ([0,.10001,.100002], [0,.203], [0,np.nan], [.1,.2], [0,.3,.1]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                grid.targets_from_nu(np.asarray(values))

    def test_native_grid_and_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"grid.npz"
            spec = dict(nu=[0.,.2],mu=[.1,.2],n_f=[.5,.51],T_K=8.2,
                        A_f=np.ones((2,5)),A_c=np.ones((2,5)),params_json=json.dumps({"thf":{"U":2}}),
                        solver="mean field lmf, no U2, t0=0")
            np.savez(p,w=np.linspace(-4,4,5),**spec)
            _,ns,a=grid.load_map(p)
            self.assertEqual((ns,a.dw,a.wmax,a.T),([0.,.2],2.,4.,8.2))
            np.savez(p,w=np.array([-4.,-2.,0.,2.,5.]),**spec)
            with self.assertRaises(ValueError):
                grid.load_map(p)

    def test_fill_uses_neighbor_not_reference_and_skips_gap(self):
        pts = {.1:point(.1,2.), .2:point(.2,ok=False), .3:point(.3), .5:point(.5,ok=False)}
        attempts = {t:[] for t in pts}
        def solve(nu,*args,**kw):
            return point(nu,2. if kw["rng_seed"]==2000 else 1.1)
        grid.fill(pts,solve,grid.SimpleNamespace(**grid.OPTIONS,T=11.6,wmax=1,dw=1),attempts)
        self.assertEqual(pts[.2]["seed_from"],"avg")
        self.assertEqual([x["rng"] for x in attempts[.2]],[2000,2001])
        self.assertFalse(pts[.5]["converged"])

    def test_failed_right_keeps_rng_for_average(self):
        pts = {.1:point(.1),.2:point(.2,ok=False),.3:point(.3)}
        log = {t:[] for t in pts}
        def solve(nu,*args,**kw):
            return point(nu,ok=bool(log[nu]))
        grid.fill(pts,solve,grid.SimpleNamespace(**grid.OPTIONS,T=11.6,wmax=1,dw=1),log)
        self.assertEqual([x["rng"] for x in log[.2]],[2000,2000])
        self.assertTrue(grid.valid(pts[.2],.2))

    def test_joint_norm_and_missing_coverage(self):
        def obs(v):
            return dict(A_f=np.array([v]), A_c=np.array([2*v]), mu=v,n_f=v,nu=0)
        records = [tables.row(dict(target=.1), True, grid.distance(obs(3),obs(4))),
                   tables.row(dict(target=.2), True, grid.distance(obs(4),obs(4))),
                   tables.row(dict(target=.3), False, None)]
        stats=tables.metrics(records)
        self.assertAlmostEqual(stats["A_f"],.2)
        self.assertAlmostEqual(stats["A_c"],.2)
        self.assertEqual((stats["failed"],stats["above_5pct"]),(1,1))
        self.assertFalse(tables.metrics(records[1:])["passes"])
        self.assertTrue(tables.metrics(records[1:2])["passes"])
        self.assertIsNone(tables.metrics(records[2:])["A_f"])

    def test_retries_use_the_same_initial_condition(self):
        from scripts import simulate_gpu
        a=grid.SimpleNamespace(**grid.OPTIONS,T=11.6,wmax=1,dw=1)
        first=point(.2,ok=False)
        seen=[]
        def solver(*args,**kw):
            seen.append((kw["seed"],kw["rng_seed"],kw["maxit"]))
            return point(.2,ok=kw["rng_seed"]==1002)
        with patch.dict(sys.modules,simulate_gpu=simulate_gpu):
            out=grid.solve_one(solver,a,.2,"frozen",[],first)
        self.assertEqual(seen,[("frozen",1001,100),("frozen",1002,200)])
        self.assertEqual(out["attempt"],2)

    def test_replay_hash_includes_history(self):
        p=point(.1)
        key=grid.fingerprint(p)
        p["hist"][0,0]+=1
        self.assertNotEqual(key,grid.fingerprint(p))

    def test_screen_flags_do_not_use_publication(self):
        base = dict(name="control", target=1.8)
        mixed = dict(base, mode="mixed", ok=True, retried=False, fill="")
        pairs = [dict(base, mode=mode, problem=mode=="mixed__reverse")
                 for mode in ("fp64__mixed", "mixed__reverse", "mixed__parallel")]
        def evaluate(problem):
            flags, scores = tables.screen([dict(mixed, problem=problem)], pairs)
            flags[0].pop("mixed_problem")
            return flags[0], {s["rule"]:s for s in scores}
        flags, positives = evaluate(True)
        other, negatives = evaluate(False)
        key = "fp64_or_reverse_or_retry"
        self.assertEqual(flags, other)
        self.assertFalse(flags["fp64_or_retry"])
        self.assertTrue(flags[key])
        self.assertEqual(positives[key]["detected"], 1)
        self.assertEqual(negatives[key]["false_flags"], 1)
