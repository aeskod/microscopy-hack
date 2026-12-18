import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from contest100_cpu import freeze, plan
from contest100_predict import combine
from contest100_score import interval


class ContestTest(unittest.TestCase):
    def test_rules(self):
        # 3:3, решение по вероятности. Граница разрыва строгая.
        votes = np.array([[0]*4]*3+[[1]*4]*2+[[1,1,0,1]])
        prob = np.array([[.1,.9],[.1,.9],[.1,.9],[.5,.5]])
        best, hybrid = combine(votes,prob,np.zeros(4,int),np.ones(4,int),
                               np.array([.0009,.001,.0001,.0001]))
        np.testing.assert_array_equal(best,[1,1,0,0])
        np.testing.assert_array_equal(hybrid,[1,0,0,0])

    def test_plan(self):
        first = plan(1)
        extended = plan(2)
        self.assertEqual(first["contests"], extended["contests"][:1])
        for c in extended["contests"]:
            self.assertEqual(len({r[0] for r in c["rows"]}),240)
            self.assertEqual(sorted(Counter(tuple(r[1:3]) for r in c["rows"]).values()),[20]*12)
        self.assertEqual(len({r[4] for c in extended["contests"] for r in c["rows"]}),480)

    def test_limits(self):
        for n in (100,500):
            self.assertAlmostEqual(interval(n,n)[2],.05**(1/n))
            self.assertEqual(interval(0,n)[2],0.)
            self.assertEqual(interval(n,n)[1],1.)
            self.assertAlmostEqual(interval(1,n)[0],1-interval(n-1,n)[1])

    def test_freeze(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp)/"plan.json"
            self.assertEqual(freeze(file,1),freeze(file,1))
            with self.assertRaises(ValueError):
                freeze(file,2)
            self.assertEqual(json.loads(file.read_text()),1)


if __name__ == "__main__":
    unittest.main()
