"""LLM 调用层单元测试(标准库 unittest, 无需 pytest/httpx)。"""
import json
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))

import llm_client  # noqa: E402
from llm_client import LLMClient, LABEL_KEYWORDS, extract_evidence  # noqa: E402


class ExtractJsonTest(unittest.TestCase):
    def test_plain_json(self):
        obj = LLMClient._extract_json('{"label": "ad", "confidence": 0.8}')
        self.assertEqual(obj["label"], "ad")

    def test_fenced_json_block(self):
        raw = "```json\n{\"label\": \"privacy\", \"confidence\": 0.9, \"evidence\": \"身份证\"}\n```"
        obj = LLMClient._extract_json(raw)
        self.assertEqual(obj["label"], "privacy")
        self.assertEqual(obj["confidence"], 0.9)

    def test_no_json_raises(self):
        with self.assertRaises(ValueError):
            LLMClient._extract_json("not a json at all")


class ModerateTest(unittest.TestCase):
    def test_retry_succeeds_without_degraded(self):
        cli = LLMClient(backend="mock")
        outputs = ["坏输出", "{\"label\": \"unknown\"}",
                   '{"label": "ad", "confidence": 0.88}']
        cli.chat = lambda messages, **kw: outputs.pop(0)
        res = cli.moderate("加我微信免费领资料")
        self.assertEqual(res["label"], "ad")
        self.assertFalse(res["degraded"])
        self.assertEqual(res["evidence"], extract_evidence("加我微信免费领资料", "ad"))

    def test_persistent_bad_output_degrades(self):
        cli = LLMClient(backend="mock")
        attempts = []

        def bad_chat(messages, **kw):
            attempts.append(1)
            return "完全不是 JSON"

        cli.chat = bad_chat
        res = cli.moderate("加我微信免费领资料")
        self.assertTrue(res["degraded"])
        self.assertIn(res["label"], ("normal", "ad", "abuse", "privacy"))
        self.assertIn(res["evidence"], "加我微信免费领资料")
        self.assertEqual(len(attempts), 3)

    def test_unreachable_backend_auto_degrades(self):
        cli = LLMClient(backend="deepseek", base_url="http://127.0.0.1:9/v1",
                        api_key="EMPTY")
        res = cli.moderate("加我微信免费领资料")
        self.assertGreater(cli.degraded_calls, 0)
        self.assertTrue(res["degraded"])
        self.assertEqual(res["label"], "ad")


class ExtractEvidenceTest(unittest.TestCase):
    def test_evidence_in_text_and_covers_keyword(self):
        text = "加我微信免费领学习资料，私聊我"
        ev = extract_evidence(text, "ad")
        self.assertTrue(ev)
        self.assertIn(ev, text)
        self.assertTrue(any(k in ev for k in LABEL_KEYWORDS["ad"]))

    def test_normal_returns_empty(self):
        self.assertEqual(extract_evidence("正常聊天内容", "normal"), "")


class DefaultProfileTest(unittest.TestCase):
    def test_default_mock_model(self):
        saved = {k: os.environ.pop(k) for k in list(os.environ)
                 if k in ("LLM_BACKEND", "LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY")}
        try:
            cli = LLMClient()
            self.assertEqual(cli.backend, "mock")
            self.assertEqual(cli.model, "rule-based-mock")
        finally:
            os.environ.update(saved)


if __name__ == "__main__":
    unittest.main()
