"""Adversarial controls for the separate offline proof reader."""
from fractions import Fraction as Q
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from cascade_science.charge_moments import statistics
from cascade_science.current_projection import search, setup
from cascade_science.exact_impurity import solve
from cascade_science.ipt_reference import Matsubara
from cascade_science.two_site import auxiliary, finite_ipt
from scripts import science_ipt_check_evidence as checker


class ProofReader(unittest.TestCase):
    def test_intervals_include_rational_extrema(self):
        for lo, hi in [(-13, -2), (-7, 2), (1, 5)]:
            x = checker.Band(Q(lo, 3), Q(hi, 3))
            y = checker.Band(Q(7, 3), Q(17, 5))
            for a in range(lo, hi+1):
                for b in (Q(7, 3), Q(17, 5)):
                    for band, v in ((x/y, Q(a, 3)/b), (x.squared(), Q(a, 3)**2), (x*y, Q(a, 3)*b),
                                    (x-y, Q(a, 3)-b)):
                        self.assertLessEqual(Q(band.l), v)
                        self.assertGreaterEqual(Q(band.h), v)
        with self.assertRaises(ValueError):
            x/checker.Band(-1, 0)

    def test_coherent_cubic_error(self):
        raw, endpoints = checker.unpack(bytes(checker.BLOCK), checker.Band(1))
        value = checker.ES+checker.EG*checker.ES**2
        self.assertGreaterEqual(Q(raw[2].h), value*2*checker.N/checker.BETA)
        for q in endpoints:
            self.assertLessEqual(Q(q[2][0].l), -value)
            self.assertGreaterEqual(Q(q[2][1].h), value)

    def test_exact_impurities_survive_displaced_centers(self):
        beta = float(checker.BETA)
        z = Matsubara(beta, 512).z
        for mu in (-31., 0., 51.):
            q = solve(8, beta, 61., mu, 1., 8.)
            angle = np.arange(512)*np.sqrt(5.)
            g = q.green(z)+.998e-8*np.exp(1j*angle)
            s = q.sigma(z)-.998e-4*np.exp(2j*angle)
            values = np.column_stack([g.real, g.imag, s.real, s.imag])
            buf = np.rint(np.ldexp(values, [50, 50, 30, 30])).astype("<i8").tobytes()
            row = dict(beta=str(checker.BETA), u="61", mf=str(mu+.0098), prefix=sha256(buf).hexdigest(),
                       theta=1, prime=0, lam=0, gamma=8, cap=64)
            for method, marker in [("facet", "P5"), ("facet", "H3"), ("first", "+"), ("first", "-"),
                                   ("second", "1,2,4"), ("chain", "0,1")]:
                self.assertLessEqual(checker.test(dict(row, method=method, witness=marker), buf).l, 0)
            with self.assertRaisesRegex(ValueError, "Nonpositive pivot"):
                checker.test(dict(row, method="current", witness=json.dumps([1, 2, [0]*13])), buf)
            with self.assertRaisesRegex(ValueError, "Nonpositive pivot"):
                direction = [(i-5)*2**24 for i in range(13)]
                checker.test(dict(row, method="current", witness=json.dumps([4, 1, direction])), buf)
            with self.assertRaises(ValueError):
                checker.test(row, bytes(checker.BLOCK))
            with self.assertRaises(ValueError):
                checker.test(dict(row, cap=63), buf)

    def test_nonzero_projection_and_archive_digest(self):
        beta, u, v = float(checker.BETA), 58.16, 6.
        z = Matsubara(beta, 512).z
        e, vectors = np.linalg.eigh(auxiliary(8, beta, u, v))
        s = finite_ipt(8, beta, u, v).mass*((1/(z[:, None]-e))@vectors[0]**2)
        g = 1/(z-v*v/z-s)
        problem = setup(dict(beta=beta, mf=0, u=u, cap=36, data=statistics(g, s)), ("1e-8", "1e-4", ".01"))
        score, j, vector, _ = search(problem, (1, 2, 0))
        self.assertGreater(score, 0)
        self.assertGreater(sum(v != 0 for v in vector), 7)
        row = dict(model="test", nu10=0, level=0, start=0, trial=-1, source="test", method="current",
                   theta="1", gamma="6", prime="0", lam="0", u=str(Q(u)), mf="0", beta=str(checker.BETA),
                   witness=json.dumps([1, j, vector]), cap=36)
        values = np.column_stack([g.real, g.imag, s.real, s.imag])
        buf = np.rint(np.ldexp(values, [50, 50, 30, 30])).astype("<i8").tobytes()

        def encode(b):
            header = json.dumps(dict(row, prefix=sha256(b).hexdigest())).encode("ascii")
            return gzip.compress(header+b"\n"+b, mtime=0)

        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"one.gz"
            archive = encode(buf)
            path.write_bytes(archive)
            expected = sha256(archive).hexdigest()
            first = checker.run(path, False, expected)
            self.assertEqual(first["methods"], {"current": 1})
            path.write_bytes(encode(bytes([buf[0] ^ 1])+buf[1:]))
            self.assertNotEqual(first["center_digest"], checker.run(path, False)["center_digest"])
            with self.assertRaisesRegex(ValueError, "File digest mismatch"):
                checker.run(path, False, expected)

    def test_duplicate_or_overlong_record_is_rejected(self):
        row = dict(model="test", nu10=3, level=1, start=0, trial=-1, source="test", witness="test",
                   theta="1", gamma="0", prime="0", lam="0", u="61", mf="0", beta=str(checker.BETA))
        data = json.dumps(row).encode("ascii")+b"\n"+bytes(checker.BLOCK)
        with TemporaryDirectory() as tmp:
            for buf in (data+data, b" "*4200+data, data.replace(b'"61"', b'61.0'),
                        data.replace(b'"61"', b'"61/1"'), data.replace(b'"u":', b'"u":"1", "u":')):
                path = Path(tmp)/"trial.gz"
                with gzip.open(path, "wb") as f:
                    f.write(buf)
                with self.assertRaises(ValueError):
                    list(checker.records(path))


if __name__ == "__main__":
    unittest.main()
