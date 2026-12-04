import json
import tempfile
import unittest
from pathlib import Path

from hyperworld.gcp_genai_app_builder_bridge import (
    CreditBudgetGuard,
    GenAIAppBuilderClient,
    export_verified_datastore_ndjson,
)


class TestGCPGenAIAppBuilderBridge(unittest.TestCase):
    def test_credit_budget_guard_never_exceeds_cap(self):
        g = CreditBudgetGuard(cap_units=3)
        self.assertTrue(g.try_spend(2))
        self.assertTrue(g.try_spend(1))
        self.assertFalse(g.try_spend(1))
        self.assertEqual(g.spent_units, 3)

    def test_offline_check_grounding_and_ranking(self):
        client = GenAIAppBuilderClient(project_id="")
        facts = [
            "Theorem gemini4_r1_a0_quat_conj_mul_anti_hom proves Quat.conj (p * q) = Quat.conj q * Quat.conj p in Lean 4.36 with zero sorry."
        ]
        good = client.check_grounding(
            "gemini4_r1_a0_quat_conj_mul_anti_hom proves Quat.conj (p * q) = Quat.conj q * Quat.conj p in Lean 4.36.",
            facts,
            citation_threshold=0.75,
        )
        self.assertTrue(good["passed"])
        bad = client.check_grounding(
            "Quantum supremacy broke RSA-4096 instantaneously on a smartwatch.",
            facts,
            citation_threshold=0.75,
        )
        self.assertFalse(bad["passed"])

        ranked = client.rank_records(
            "Quat.conj anti-homomorphism Lean 4",
            [
                {"id": "a", "title": "Unrelated", "content": "Cooking pasta recipe."},
                {"id": "b", "title": "Quat.conj", "content": "Quat.conj (p * q) anti-homomorphism in Lean 4."},
            ],
            top_n=2,
        )
        self.assertEqual(ranked["records"][0]["id"], "b")

    def test_datastore_ndjson_exporter_produces_valid_records(self):
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "datastore.jsonl"
            summary = export_verified_datastore_ndjson(repo_root, out_path)
            self.assertGreaterEqual(summary["lean_theorems_indexed"], 100)
            self.assertGreaterEqual(summary["total_documents"], 110)
            lines = out_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), summary["total_documents"])
            first = json.loads(lines[0])
            self.assertIn("id", first)
            self.assertIn("structData", first)


if __name__ == "__main__":
    unittest.main()
