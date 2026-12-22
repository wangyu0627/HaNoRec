"""Candidate identity and formatting checks independent of an LLM runtime."""

import unittest

from hanorec.data.preference import TitleIndex, build_example
from hanorec.data.metadata import extract_hanorec_metadata


class PreferenceTest(unittest.TestCase):
    def setUp(self):
        self.index = TitleIndex(
            [(i, f"Film {i}") for i in range(1, 18)] +
            [(50, "film 6"), (51, "  Film  7  "), (52, ""), (53, "[unknown 53]"), (54, "None")]
        )
        self.kw = dict(
            dataset="movielens", split="train", user_id=42, sequence=[1, 2, 3, 4, 5, 6, 7],
            index=self.index, images={2: "/tmp/2.jpg", 627: "/tmp/627.jpg"}, seed=2025,
        )

    def test_ranked_titles_are_unique_and_decoys_exclude_entire_history(self):
        sft, dpo = build_example(hit=3, **self.kw)
        self.assertEqual(sft["history_item_ids"], [2, 3, 4, 5, 6])
        self.assertEqual(sft["target_item_id"], 7)
        ids = sft["candidate_item_ids"]
        titles = sft["candidate_titles"]
        self.assertEqual(len(ids), 10)
        self.assertEqual(len(set(ids)), 10)
        self.assertEqual(len({t.casefold() for t in titles}), 10)
        self.assertEqual(set(ids) & {1, 2, 3, 4, 5, 6, 7, 50, 51, 52, 53, 54}, {7})
        self.assertEqual([self.index.title(i) for i in ids], titles)
        self.assertEqual(sft["messages"][0]["content"].split("Candidates:\n")[1].splitlines()[:10], titles)
        self.assertEqual(sft["messages"][1], {"role": "assistant", "content": "Film 7"})
        self.assertEqual(dpo["messages"], sft["messages"][:1])
        self.assertEqual(dpo["chosen"], sft["messages"][1])
        self.assertEqual(dpo["positive_item_ids"], [7])
        neg, = dpo["negative_item_ids"]
        self.assertIn(neg, ids)
        self.assertNotEqual(neg, 7)
        self.assertEqual(dpo["rejected"], {"role": "assistant", "content": self.index.title(neg)})
        for key in ("candidate_item_ids", "positive_item_ids", "negative_item_ids", "sample_id"):
            self.assertEqual(sft[key], dpo[key])

    def test_binary_answer_and_target_are_consistent(self):
        labels = set()
        for uid in range(20):
            sft, dpo = build_example(hit=1, **dict(self.kw, user_id=uid))
            labels.add(dpo["chosen"]["content"])
            self.assertFalse(sft["candidate_item_ids"])
            self.assertFalse(sft["candidate_titles"])
            self.assertNotIn("Candidates:", sft["messages"][0]["content"])
            yes = sft["query_item_id"] == sft["target_item_id"]
            self.assertEqual(sft["messages"][1]["content"], "Yes" if yes else "No")
            self.assertEqual(dpo["rejected"]["content"], "No" if yes else "Yes")
            self.assertEqual(sft["query_item_id"], dpo["positive_item_ids" if yes else "negative_item_ids"][0])
        self.assertEqual(labels, {"Yes", "No"})

    def test_image_count_and_marker_match_without_substitution(self):
        sft, _ = build_example(hit=3, **self.kw)
        self.assertEqual(sft["images"], ["/tmp/2.jpg"])
        self.assertEqual(sft["missing_image_item_ids"], [3, 4, 5, 6])
        self.assertEqual(sft["messages"][0]["content"].count("<image>"), 1)
        self.assertEqual(sft["messages"][0]["content"].count("[image unavailable]"), 4)

    def test_sampling_is_per_user_and_model_independent(self):
        a, _ = build_example(hit=3, **self.kw)
        b, _ = build_example(hit=3, **dict(self.kw, images={}, source_index=99))
        self.assertEqual(a["candidate_item_ids"], b["candidate_item_ids"])
        self.assertEqual(a["negative_item_ids"], b["negative_item_ids"])

    def test_small_catalog_fails_finitely(self):
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            build_example(hit=3, **dict(self.kw, index=TitleIndex([(i, str(i)) for i in range(1, 16)])))

    def test_title_index_omits_placeholders_and_preserves_literal_punctuation(self):
        catalog = TitleIndex([(1, 'The "truth".'), (2, "NaN"), (3, "[unknown 3]"), (4, "a <|im_end|>")])
        self.assertEqual(catalog.items(), [(1, 'The "truth".')])
        with self.assertRaisesRegex(ValueError, "Duplicate item"):
            TitleIndex([(1, "A"), (1, "B")])

    def test_every_sample_missing_one_field_is_not_plain_dpo(self):
        with self.assertRaisesRegex(ValueError, "every sample"):
            extract_hanorec_metadata([{"hanorec_hardness": 1.0}, {"hanorec_hardness": 2.0}])


if __name__ == "__main__":
    unittest.main()
