"""Unit tests for the v3 follow-up modules (no private data, no network)."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sciagenteval import citation, diagnostics, judge_gate, judges, power, ppi, selective, trajectory


class Diagnostics(unittest.TestCase):
    def test_constant_output_is_uninterpretable(self):
        d = diagnostics.diagnose(["maybe"] * 24, ["yes", "no", "maybe"], gold=["yes", "no", "maybe"] * 8)
        self.assertIn("constant_output", d["flags"])
        self.assertEqual(d["verdict"], "UNINTERPRETABLE")

    def test_balanced_output_is_ok(self):
        d = diagnostics.diagnose(["yes", "no", "maybe"] * 8, ["yes", "no", "maybe"], gold=["yes", "no", "maybe"] * 8)
        self.assertEqual(d["verdict"], "OK")
        self.assertAlmostEqual(d["normalised_entropy"], 1.0)

    def test_abstention_and_position(self):
        d = diagnostics.diagnose(["U"] * 7 + ["A"] * 3, ["A", "B", "T", "U"], abstain=["U"])
        self.assertIn("dominant_abstention", d["flags"])
        self.assertEqual(diagnostics.position_profile(["A", "A", "B", "U"])["share_A"], 2 / 3)


class Citation(unittest.TestCase):
    def test_roles(self):
        self.assertEqual(citation.section_role("BACKGROUND"), "background")
        self.assertEqual(citation.section_role("MAIN OUTCOME MEASURES"), "results")
        self.assertEqual(citation.section_role("METHODS"), "methods")

    def test_fixed_policy_is_structurally_valid_but_not_grounded(self):
        roles = [["background", "methods", "results"]] * 4
        s = citation.policy_scores([0, 0, 0, 0], [2, 2, 2, 1], roles, [3] * 4)
        self.assertEqual(s["structural_validity"], 1.0)
        self.assertEqual(s["cites_results_role"], 0.0)
        self.assertEqual(s["distinct_positions"], 1)

    def test_claim_support_rank(self):
        secs = ["patients were randomised to aspirin", "aspirin reduced stroke risk by 20 percent", "funding"]
        idx = citation.SupportIndex(secs + ["aspirin lowers stroke risk"])
        r = idx.claim_support("aspirin reduced stroke risk", secs, 1)
        self.assertTrue(r["cited_is_best"])
        self.assertFalse(idx.claim_support("x", secs, 5)["structurally_valid"])


class Power(unittest.TestCase):
    def test_mcnemar_n_matches_simulation(self):
        n = power.mcnemar_n(0.25, 0.10)
        self.assertGreater(power.mcnemar_power_sim(n, 0.25, 0.10, reps=2000), 0.72)

    def test_detectable_delta_inverse(self):
        d = power.detectable_delta(500, 0.224)
        self.assertLessEqual(power.mcnemar_n(0.224, d), 500)

    def test_wilson_n_monotone(self):
        self.assertLess(power.wilson_n(0.5, 0.10), power.wilson_n(0.5, 0.05))


class PPI(unittest.TestCase):
    def test_coverage_restored_for_biased_judge(self):
        r = ppi.simulate(0.3, 0.8, 0.8, 150, 1500, reps=300)
        self.assertLess(r["naive_judge"]["coverage"], 0.5)
        self.assertGreater(r["ppi_pp"]["coverage"], 0.88)
        self.assertLess(r["ppi_pp"]["mean_width"], r["classical"]["mean_width"])


class Gate(unittest.TestCase):
    def test_rogan_gladen_correction(self):
        self.assertAlmostEqual(judge_gate.corrected_delta(np.zeros(10), np.r_[np.ones(3), np.zeros(7)], 0.8, 0.7), 0.6)

    def test_perfect_judge_matches_gold(self):
        rng = np.random.default_rng(0)
        old = rng.random(500) < 0.55
        new = old.copy(); new[:20] = True
        y = rng.random(200) < 0.5
        g = judge_gate.gate(old, new, y, y, nboot=500)
        self.assertEqual(g["verdict"], "PASS")
        self.assertAlmostEqual(g["corrected_delta"], new.mean() - old.mean())

    def test_useless_judge_is_inconclusive(self):
        rng = np.random.default_rng(1)
        y = rng.random(100) < 0.5
        f = rng.random(100) < 0.5
        g = judge_gate.gate(rng.random(500) < .5, rng.random(500) < .5, y, f, nboot=300)
        self.assertEqual(g["verdict"], "INCONCLUSIVE")


class Selective(unittest.TestCase):
    def test_ltt_controls_violation(self):
        rng = np.random.default_rng(2)
        wrong = rng.random(600) < 0.4
        score = np.where(wrong, rng.beta(4, 2, 600), rng.beta(2, 4, 600))
        r = selective.repeated_splits(score, wrong, 0.25, np.linspace(0, 1, 41), delta=0.1, reps=200)
        self.assertLessEqual(r["ltt"]["violation_rate"], 0.1)
        self.assertGreater(r["ltt"]["mean_coverage"], 0.2)

    def test_uninformative_score_certifies_nothing(self):
        rng = np.random.default_rng(3)
        wrong = rng.random(500) < 0.45
        t = selective.ltt_threshold(rng.random(500), wrong, 0.3, 0.1, np.linspace(0, 1, 41))
        self.assertIsNone(t)


class Judges(unittest.TestCase):
    def test_plan_run_analyse_with_mock(self):
        items = ["1", "2", "3"]
        gens = {(m, i): {"answer": "yes" if m == "good" else "no", "citation": 1, "claim": "c"}
                for m in ("good", "bad") for i in items}
        tasks = {i: {"question": "q", "sections": ["s1", "s2"]} for i in items}
        always_a = judges.MockBackend("pos_biased", lambda u, s: "A")
        prefers_yes = judges.MockBackend("good", lambda u, s: "A" if 'A: {"answer":"yes"' in u else "B")
        rows = judges.plan(items, ["good", "bad"], ["pos_biased", "good"], [1, 2])
        self.assertEqual(len(rows), 2 * 3 * 1 * 2 * 2)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "j.jsonl"
            judges.run(rows, {"pos_biased": always_a, "good": prefers_yes}, tasks, gens, out)
            judges.run(rows, {"pos_biased": always_a, "good": prefers_yes}, tasks, gens, out)  # resume: no dupes
            recs = [__import__("json").loads(l) for l in out.read_text().splitlines()]
        self.assertEqual(len(recs), len(rows))
        a = judges.analyse(recs, {(m, i): m == "good" for m in ("good", "bad") for i in items})
        self.assertEqual(a["pos_biased"]["share_position_A_among_decisive"], 1.0)
        self.assertEqual(a["pos_biased"]["order_swap_agreement"], 0.0)
        self.assertEqual(a["pos_biased"]["correct_label_preference_excl_self"]["rate"], 0.5)
        self.assertEqual(a["pos_biased"]["balanced_correct_label_preference"], None)  # only one stratum (good always right)
        self.assertEqual(a["good"]["self_preference_rate_decisive"], 1.0)
        self.assertEqual(a["good"]["n_self_judging"], a["good"]["n_decisions"])


class BalancedPreference(unittest.TestCase):
    def test_identity_bias_is_exposed(self):
        recs, correct = [], {}
        for k in range(100):
            i = str(k); strong_right = k < 80          # strong is the correct one on 80% of pairs
            correct[("strong", i)] = strong_right; correct[("weak", i)] = not strong_right
            recs.append({"judge": "j", "pmid": i, "candidate_A": "strong", "candidate_B": "weak", "order": "s_w",
                         "pair": "strong|weak", "rep": 0, "seed": 1, "self_judging": False,
                         "choice": "A", "identity": "strong"})
        a = judges.analyse(recs, correct)["j"]
        self.assertAlmostEqual(a["correct_label_preference_excl_self"]["rate"], 0.8)
        self.assertAlmostEqual(a["balanced_correct_label_preference"], 0.5)


class Trajectory(unittest.TestCase):
    def test_propagation(self):
        S = trajectory.Step
        t1 = trajectory.Trajectory(task_id="a", system="x", final_correct=False, steps=[
            S(index=0, type="search", content_sha256="h", verdict="error"),
            S(index=1, type="answer", content_sha256="h", verdict="error")])
        t2 = trajectory.Trajectory(task_id="b", system="x", final_correct=True, steps=[
            S(index=0, type="search", content_sha256="h", verdict="correct"),
            S(index=1, type="read", content_sha256="h", verdict="error"),
            S(index=2, type="answer", content_sha256="h", verdict="correct")])
        s = trajectory.summarise([t1, t2])
        self.assertEqual(s["propagation_rate"], 0.5)
        self.assertEqual(s["first_error_step_type_counts"], {"search": 1, "read": 1})


if __name__ == "__main__":
    unittest.main()
