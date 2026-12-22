"""End-to-end, dependency-light tests of the paper data preparation entry point."""

import json
import tempfile
import unittest
from pathlib import Path

from hanorec.data.preference import prepare_data


class PreparationTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data = self.root / "data" / "movielens"
        self.images = self.data / "images"
        self.images.mkdir(parents=True)
        self.titles = self.data / "Movielens_titles.csv"
        self.titles.write_text("item,title\n" + "".join(f"{i},T{i}\n" for i in range(1, 25)), encoding="utf-8")
        for i, split in enumerate(("train", "val", "test")):
            (self.data / f"{split}.tsv").write_text(f"{i+1}\t2 5 1 6 4 3\n", encoding="utf-8")
        self.kw = dict(repo_root=self.root, dataset="movielens")
        self.single = dict(**self.kw, splits=("train",), hits=(3,))

    def test_six_tasks_reuse_and_raw_sft_ignored(self):
        old = self.data / "train-mllm_sft_3.json"
        old.write_text("do not use me", encoding="utf-8")
        reports = prepare_data(**self.kw)
        self.assertEqual(len(reports), 6)
        for r in reports:
            self.assertEqual(r["samples"], 1)
            self.assertFalse(r["reused"])
            self.assertEqual(r["chronology"], "provided_order_unverified")
            self.assertTrue(Path(r["manifest"]).exists())
            sft, dpo = [json.loads(Path(r[k]).read_text(encoding="utf-8"))[0] for k in ("sft", "output")]
            self.assertEqual(sft["target_item_id"], 3)
            self.assertEqual(sft["sample_id"], dpo["sample_id"])
        self.assertTrue(all(r["reused"] for r in prepare_data(**self.kw, validate_only=True)))
        self.assertEqual(old.read_text(encoding="utf-8"), "do not use me")

    def test_manifest_detects_changed_files_seed_and_images(self):
        with self.assertRaises(FileNotFoundError):
            prepare_data(**self.single, validate_only=True)
        result = prepare_data(**self.single)[0]
        with self.assertRaises(FileExistsError):
            prepare_data(**self.single, seed=91)
        (self.images / "2.jpg").write_bytes(b"new")
        with self.assertRaises(FileExistsError):
            prepare_data(**self.single, validate_only=True)
        self.assertFalse(prepare_data(**self.single, force=True)[0]["reused"])
        Path(result["output"]).write_text("[]", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            prepare_data(**self.single)
        prepare_data(**self.single, force=True)
        (self.data / "test.tsv").write_text("4\t2 5 1 6 4 3\n", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            prepare_data(**self.single, validate_only=True)

    def test_mixed_user_partitions_are_rejected_for_single_split_run(self):
        (self.data / "test.tsv").write_text("1\t1 2 3 4 5 6\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Repeated user"):
            prepare_data(**self.single)

    def test_rebuild_cannot_overwrite_source(self):
        with self.assertRaisesRegex(ValueError, "collision"):
            prepare_data(**self.single, force=True, output=self.titles)

    def test_short_or_unknown_items_are_counted(self):
        with (self.data / "train.tsv").open("a", encoding="utf-8") as handle:
            handle.write("7\t1 2 3 4 5\n8\t1 2 3 4 5 99\n")
        report = prepare_data(**self.single)[0]
        self.assertEqual(report["samples"], 1)
        self.assertEqual(report["counts"]["missing_title"], 1)
        self.assertEqual(report["counts"]["short_sequence"], 1)

    def test_netflix_requires_timestamped_source_and_real_order(self):
        args = dict(repo_root=self.root, dataset="netflix", titles=self.titles, hits=(3,))
        with self.assertRaisesRegex(ValueError, "real timestamps"):
            prepare_data(**args)
        events = self.root / "events.csv"
        events.write_text(
            "user,item,timestamp\n" +
            "".join(f"{u},{i},{10-i}\n" for u in range(10) for i in range(1, 7)), encoding="utf-8"
        )
        reports = prepare_data(**args, interactions=events)
        self.assertEqual([r["samples"] for r in reports], [8, 1, 1])
        seen = set()
        for report in reports:
            rows = json.loads(Path(report["sft"]).read_text(encoding="utf-8"))
            for row in rows:
                self.assertEqual(row["history_item_ids"], [6, 5, 4, 3, 2])
                self.assertEqual(row["target_item_id"], 1)
                self.assertNotIn(row["user_id"], seen)
                seen.add(row["user_id"])

    def test_timestamp_ties_are_not_resolved_by_id(self):
        events = self.root / "events.tsv"
        events.write_text("user_id\titem_id\ttimestamp\n1\t3\t2020-02-01\n1\t2\t2020-02-01\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "tied timestamp"):
            prepare_data(**self.single, interactions=events)


if __name__ == "__main__":
    unittest.main()
