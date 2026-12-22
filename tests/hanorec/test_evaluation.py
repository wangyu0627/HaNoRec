"""Check the exact per-user decisions and aggregate metrics without loading a model."""

import math
import unittest

try:
    import torch
except ImportError:
    torch = None
else:
    from hanorec.scoring import metrics, score_one


def _binary(user, positive):
    return {
        "user_id": user,
        "target_item_id": 44,
        "query_item_id": 44 if positive else 17,
        "messages": [{"role": "user", "content": "Question"},
                     {"role": "assistant", "content": "Yes" if positive else "No"}],
    }


def _ranking(user, target):
    ids = [24, 7, 68, 17, 50, 921, 2, 4, 58, 99]
    return {
        "user_id": user,
        "target_item_id": target,
        "candidate_item_ids": ids,
        "candidate_titles": [f"Title {i}" for i in ids],
        "messages": [{"role": "user", "content": "Rank"},
                     {"role": "assistant", "content": f"Title {target}"}],
    }


@unittest.skipIf(torch is None, "Requires PyTorch")
class EvaluationTest(unittest.TestCase):
    def test_auc_uses_continuous_yes_minus_no_log_likelihoods(self):
        # Every hard decision would be Yes, but three of four pairs are ordered correctly.
        rows = [
            score_one(_binary(1, True), [-1, -5], 1),
            score_one(_binary(2, True), [-1, -3], 1),
            score_one(_binary(3, False), [-1, -4], 1),
            score_one(_binary(4, False), [-1, -2], 1),
        ]
        self.assertEqual([r["score"] for r in rows], [4, 2, 3, 1])
        self.assertEqual([r["label"] for r in rows], [1, 1, 0, 0])
        self.assertEqual(metrics(rows, 1), {"n": 4, "AUC": 0.75})

    def test_auc_counts_ties_and_rejects_one_class(self):
        yes = score_one(_binary(1, True), [-2, -2], 1)
        no = score_one(_binary(2, False), [-2, -2], 1)
        self.assertEqual(metrics([yes, no], 1)["AUC"], 0.5)
        with self.assertRaises(ValueError):
            metrics([yes], 1)

    def test_invalid_binary_labels_and_score_counts_are_rejected(self):
        row = _binary(1, True)
        for scores in ([], [0], [0, 0, 0]):
            with self.assertRaises(ValueError):
                score_one(row, scores, 1)
        for label in ("No", "Maybe"):
            row["messages"][1]["content"] = label
            with self.assertRaises(ValueError):
                score_one(row, [-2, -1], 1)

    def test_hr_and_ndcg_follow_target_id_at_ranks_one_two_three_and_four(self):
        scores = [-9, -2, -1, -3, -10, -5, -6, -4, -7, -8]
        rows = [score_one(_ranking(user, target), scores, 3)
                for user, target in enumerate([68, 7, 17, 4])]
        for row in rows:
            self.assertEqual(row["top3"], [68, 7, 17])
        result = metrics(rows, 3)
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["HR@3"], 0.75)
        self.assertAlmostEqual(result["NDCG@3"], (1 + 1 / math.log2(3) + 0.5) / 4)
        self.assertEqual(metrics([rows[3]], 3), {"n": 1, "HR@3": 0.0, "NDCG@3": 0.0})

    def test_duplicate_candidates_absent_target_or_wrong_count_are_rejected(self):
        for key in ("candidate_item_ids", "candidate_titles"):
            row = _ranking(1, 17)
            row[key][1] = row[key][0]
            with self.subTest(key=key), self.assertRaises(ValueError):
                score_one(row, [-1] * 10, 3)
        with self.assertRaises(ValueError):
            score_one(_ranking(1, 1000), [-1] * 10, 3)
        for count in (9, 11):
            with self.assertRaises(ValueError):
                score_one(_ranking(1, 17), [-1] * count, 3)

    def test_nonfinite_scores_are_never_silently_dropped(self):
        for bad in (float("inf"), float("-inf"), float("nan")):
            with self.subTest(bad=bad, hit=1), self.assertRaises(ValueError):
                score_one(_binary(1, True), [-1, bad], 1)
            with self.subTest(bad=bad, hit=3), self.assertRaises(ValueError):
                score_one(_ranking(1, 17), [-1] * 9 + [bad], 3)

    def test_empty_split_and_repeated_users_are_rejected(self):
        for hit, rows in [
            (1, [score_one(_binary(1, positive), [-1, -2], 1) for positive in (True, False)]),
            (3, [score_one(_ranking(1, i), [-1] * 10, 3) for i in (17, 24)]),
        ]:
            with self.assertRaises(ValueError):
                metrics([], hit)
            with self.assertRaises(ValueError):
                metrics(rows, hit)


if __name__ == "__main__":
    unittest.main()
