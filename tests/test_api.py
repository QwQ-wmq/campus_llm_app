"""FastAPI 接口冒烟测试(标准库 unittest + requests, 子进程启动 uvicorn)。"""
import csv
import subprocess
import sys
import time
import unittest
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
PORT = 8011
BASE = f"http://127.0.0.1:{PORT}"
VALID_LABELS = {"normal", "ad", "abuse", "privacy"}


class ApiSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app",
             "--port", str(PORT), "--log-level", "warning"],
            cwd=str(ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        cls.session = requests.Session()
        cls.session.trust_env = False  # 避免本机代理影响 127.0.0.1
        deadline = time.time() + 40
        last_err = None
        while time.time() < deadline:
            if cls.proc.poll() is not None:
                raise RuntimeError(f"uvicorn 提前退出, returncode={cls.proc.returncode}")
            try:
                r = cls.session.get(f"{BASE}/api/stats", timeout=1)
                if r.status_code == 200:
                    return
            except requests.RequestException as e:  # 服务尚未就绪
                last_err = e
            time.sleep(0.3)
        cls.tearDownClass()
        raise RuntimeError(f"服务在 40s 内未就绪: {last_err}")

    @classmethod
    def tearDownClass(cls):
        proc = getattr(cls, "proc", None)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    def test_login_ok(self):
        r = self.session.post(f"{BASE}/api/login", json={"user_id": "u0001"}, timeout=5)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["user_id"], "u0001")

    def test_login_unknown_user_404(self):
        r = self.session.post(f"{BASE}/api/login", json={"user_id": "u9999"}, timeout=5)
        self.assertEqual(r.status_code, 404)

    def test_publish_too_short_400(self):
        r = self.session.post(f"{BASE}/api/publish", json={"text": "短"}, timeout=5)
        self.assertEqual(r.status_code, 400)

    def test_publish_normal_text_ok(self):
        text = "今天下午三点在图书馆三楼自习室一起复习高数吧"
        r = self.session.post(f"{BASE}/api/publish",
                              json={"user_id": "u0001", "text": text}, timeout=5)
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertIn(body["audit"]["label"], VALID_LABELS)
        self.assertEqual(body["published"], body["audit"]["label"] == "normal")

    def test_recommend_excludes_seen_items(self):
        uid, k = "u0250", 5
        r = self.session.get(f"{BASE}/api/recommend",
                             params={"user_id": uid, "k": k}, timeout=5)
        self.assertEqual(r.status_code, 200)
        recs = r.json()
        self.assertEqual(len(recs), k)
        with open(ROOT / "data" / "interactions.csv", encoding="utf-8") as f:
            seen = {row["item_id"] for row in csv.DictReader(f)
                    if row["user_id"] == uid}
        self.assertTrue(seen)
        got = {x["item_id"] for x in recs}
        self.assertFalse(got & seen)

    def test_audit_returns_list(self):
        r = self.session.get(f"{BASE}/api/audit", timeout=5)
        self.assertEqual(r.status_code, 200)
        self.assertIsInstance(r.json(), list)

    def test_stats_contains_keys(self):
        r = self.session.get(f"{BASE}/api/stats", timeout=5)
        self.assertEqual(r.status_code, 200)
        body = r.json()
        for key in ("users", "items", "interactions"):
            self.assertIn(key, body)
        self.assertEqual(body["users"], 320)
        self.assertEqual(body["interactions"], 5290)
        self.assertGreaterEqual(body["items"], 60)

    def test_health_ok(self):
        r = self.session.get(f"{BASE}/api/health", timeout=5)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")


if __name__ == "__main__":
    unittest.main()
