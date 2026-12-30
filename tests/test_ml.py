"""核心算法冒烟测试(标准库 unittest, 无需 pytest/httpx)。"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import data as D  # noqa: E402
import recommend as RC  # noqa: E402
import train as T  # noqa: E402


class DataLoadingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = D.load_all(str(ROOT / "data"))

    def test_dataset_scales(self):
        d = self.data
        self.assertEqual(len(d["users"]), 320)
        self.assertEqual(len(d["items"]), 60)
        self.assertEqual(len(d["inter"]), 5290)
        self.assertEqual(len(d["social"]), 971)
        self.assertEqual(len(d["texts"]), 900)

    def test_build_matrix_shape_and_binary_values(self):
        d = self.data
        R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
        self.assertEqual(R.shape, (320, 60))
        self.assertTrue(np.all((R == 0) | (R == 1)))
        self.assertEqual(int(R.sum()), len(d["inter"]))

    def test_build_text_matrix(self):
        d = self.data
        X, y, vocab, labels = D.build_text_matrix(d["texts"])
        self.assertEqual(X.shape[0], len(d["texts"]))
        self.assertEqual(X.shape[1], len(vocab))
        self.assertEqual(len(y), len(d["texts"]))
        # bigram 特征存在: 词表规模大于单字种数
        unigrams = {c for t in d["texts"] for c in t["text"]}
        self.assertGreater(len(vocab), len(unigrams))
        self.assertTrue(any(len(w) == 2 for w in vocab))
        # y 与 labels 一一对应
        self.assertEqual(labels, sorted({t["label"] for t in d["texts"]}))
        for i, t in enumerate(d["texts"]):
            self.assertEqual(labels[int(y[i])], t["label"])

    def test_train_test_split_no_overlap_no_loss(self):
        rows = list(range(900))
        tr, te = D.train_test_split(rows, test_ratio=0.25, seed=7)
        self.assertEqual(len(tr), 675)
        self.assertEqual(len(te), 225)
        self.assertFalse(set(tr) & set(te))
        self.assertEqual(sorted(tr + te), rows)


class RecommendModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = D.load_all(str(ROOT / "data"))
        cls.R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
        cls.W = np.zeros((len(d["users"]), len(d["users"])), dtype=np.float32)
        for a, b, w in D.social_edges(d["social"], len(d["users"])):
            cls.W[a, b] = cls.W[b, a] = w
        # 与 train.run_recommend 一致的按用户 8:2 留出
        cls.Rtr, cls.Rte = T._leave_out(cls.R)

    def _check_score(self, S):
        self.assertEqual(S.shape, (320, 60))
        self.assertFalse(np.isnan(S).any())

    def test_itemknn(self):
        model = RC.ItemKNN(topk=30).fit(self.Rtr)
        self._check_score(model.score(self.Rtr))

    def test_mf(self):
        model = RC.MF(k=16, epochs=3, seed=42).fit(self.Rtr)
        self._check_score(model.score(self.Rtr))

    def test_socialmf(self):
        model = RC.SocialMF(k=16, epochs=3, alpha=0.6, seed=42).fit(self.Rtr, self.W)
        self._check_score(model.score(self.Rtr))

    def test_precision_recall_in_range(self):
        model = RC.ItemKNN(topk=30).fit(self.Rtr)
        S = model.score(self.Rtr)
        p = RC.precision_at_k(self.Rtr, self.Rte, S, k=10)
        r = RC.recall_at_k(self.Rtr, self.Rte, S, k=10)
        self.assertGreaterEqual(p, 0.0)
        self.assertLessEqual(p, 1.0)
        self.assertGreaterEqual(r, 0.0)
        self.assertLessEqual(r, 1.0)

    def test_cold_start_users(self):
        S = RC.ItemKNN(topk=30).fit(self.Rtr).score(self.Rtr)
        cp, n_cold = RC.cold_start_users(self.Rtr, self.Rte, S, k=10)
        self.assertEqual(n_cold, 20)
        self.assertGreaterEqual(cp, 0.0)
        self.assertLessEqual(cp, 1.0)


if __name__ == "__main__":
    unittest.main()
