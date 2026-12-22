import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from hanorec.cli import build_hardness
from hanorec.hars.cache import (
    StaleArtifactError,
    build_embedding_manifest,
    build_manifest,
    validate_manifest,
)
from hanorec.hars.hardness import (
    attach_hardness,
    compute_sample_hardness,
    fuse_embeddings,
    topk_neighbors,
)


class EmbeddingMathTest(unittest.TestCase):
    def test_missing_visual_vector_preserves_normalized_text(self):
        text = np.asarray([[3.0, 4.0]])
        visual = np.zeros_like(text)

        fused = fuse_embeddings(text, visual)

        np.testing.assert_allclose(fused, [[0.6, 0.8]])

    def test_modalities_are_normalized_before_fusion(self):
        text = np.asarray([[10.0, 0.0]])
        visual = np.asarray([[0.0, 2.0]])

        fused = fuse_embeddings(text, visual)

        expected = np.asarray([[1.0, 1.0]]) / np.sqrt(2.0)
        np.testing.assert_allclose(fused, expected)

    def test_topk_excludes_anchor(self):
        item_ids = np.asarray([10, 20, 30])
        embeddings = np.asarray([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])

        neighbors = topk_neighbors(item_ids, embeddings, k=2)

        self.assertNotIn(10, neighbors[10]["item_ids"])
        self.assertEqual(neighbors[10]["item_ids"][0], 20)
        self.assertEqual(len(neighbors[10]["scores"]), 2)


class HardnessTest(unittest.TestCase):
    def test_easy_pair_receives_higher_hardness_than_matching_pair(self):
        neighbors = {
            1: {"item_ids": [11, 12], "scores": [0.99, 0.98]},
            2: {"item_ids": [21, 22], "scores": [0.40, 0.39]},
            3: {"item_ids": [31, 32], "scores": [0.80, 0.10]},
            4: {"item_ids": [41, 42], "scores": [0.40, 0.39]},
        }
        examples = [
            {"positive_item_ids": [1], "negative_item_ids": [3]},
            {"positive_item_ids": [2], "negative_item_ids": [4]},
        ]

        hardness = compute_sample_hardness(examples, neighbors)

        self.assertGreater(hardness[0], hardness[1])

    def test_multi_item_sample_averages_pair_deltas(self):
        neighbors = {
            1: {"item_ids": [10, 11], "scores": [0.9, 0.1]},
            2: {"item_ids": [10, 11], "scores": [0.6, 0.4]},
            3: {"item_ids": [10, 11], "scores": [0.5, 0.5]},
            4: {"item_ids": [10, 11], "scores": [0.4, 0.6]},
        }
        examples = [
            {"positive_item_ids": [1, 2], "negative_item_ids": [3, 4]},
            {"positive_item_ids": [2], "negative_item_ids": [2]},
        ]

        hardness = compute_sample_hardness(examples, neighbors)

        self.assertEqual(len(hardness), 2)
        self.assertGreater(hardness[0], hardness[1])

    def test_attach_hardness_does_not_mutate_inputs(self):
        examples = [{"positive_item_ids": [1], "negative_item_ids": [2]}]

        attached = attach_hardness(examples, [0.75])

        self.assertNotIn("hardness", examples[0])
        self.assertEqual(attached[0]["hardness"], 0.75)


class ManifestTest(unittest.TestCase):
    def test_changed_input_file_invalidates_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.json"
            source.write_text(json.dumps([1]), encoding="utf-8")
            cached = build_manifest(
                dataset="demo",
                model_id="model",
                input_files=[source],
                top_k=10,
                seed=2025,
                missing_images=0,
            )
            source.write_text(json.dumps([1, 2]), encoding="utf-8")
            expected = build_manifest(
                dataset="demo",
                model_id="model",
                input_files=[source],
                top_k=10,
                seed=2025,
                missing_images=0,
            )

            with self.assertRaises(StaleArtifactError):
                validate_manifest(cached, expected)

    def test_changed_encoder_model_invalidates_embedding_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            titles = root / "titles.csv"
            images = root / "images"
            titles.write_text("item,title\n1,A\n", encoding="utf-8")
            images.mkdir()
            cached = build_embedding_manifest(
                dataset="demo", model_id="model-a", title_path=titles, image_dir=images
            )
            expected = build_embedding_manifest(
                dataset="demo", model_id="model-b", title_path=titles, image_dir=images
            )

            with self.assertRaises(StaleArtifactError):
                validate_manifest(cached, expected)

    def test_identical_manifest_is_valid(self):
        manifest = {
            "schema_version": 1,
            "dataset": "demo",
            "model_id": "model",
            "top_k": 10,
            "seed": 2025,
            "missing_images": 0,
            "inputs": [],
        }

        validate_manifest(manifest, dict(manifest))


@unittest.skipUnless(
    all(find_spec(name) for name in ("torch", "transformers", "tokenizers", "accelerate", "PIL")),
    "Install the training dependencies to exercise local Qwen models",
)
class QwenCatalogTest(unittest.TestCase):
    def test_tiny_backbones_encode_titles_and_optional_images(self):
        from PIL import Image
        from tests.hanorec.tiny_model import create_model
        from hanorec.hars.encoder import encode_catalog

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            titles = root / "titles.csv"
            titles.write_text("item,title\n1,Sky\n2,Sea\n", encoding="utf-8")
            images = root / "images"
            images.mkdir()
            Image.new("RGB", (56, 56), color="red").save(images / "1.jpg")
            for text in (True, False):
                with self.subTest(text_only=text):
                    model = create_model(root / f"model-{text}", text_only=text)
                    output = root / f"catalog-{text}.npz"
                    report = encode_catalog(
                        title_path=titles, image_dir=None if text else images,
                        model_name_or_path=str(model), output_path=output,
                        text_only=text, device_map="cpu",
                    )
                    self.assertEqual(report["missing_images"], 0 if text else 1)
                    with np.load(output, allow_pickle=False) as cache:
                        self.assertEqual(cache["fused_embeddings"].shape, (2, 32))
                        self.assertTrue(np.isfinite(cache["fused_embeddings"]).all())
                        self.assertTrue(np.any(cache["text_embeddings"][0]))
                        self.assertEqual(bool(np.any(cache["visual_embeddings"][0])), not text)
                        self.assertFalse(np.any(cache["visual_embeddings"][1]))


class HardnessPipelineTest(unittest.TestCase):
    """Exercise cache writes and CLI validation without loading external weights."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data = self.root / "data" / "microlens"
        self.out = self.root / "artifacts" / "hanorec" / "microlens"
        self.model = self.root / "tiny"
        for folder in [self.data, self.out, self.model]:
            folder.mkdir(parents=True)
        self.weights = self.model / "weights.bin"
        self.weights.write_bytes(b"abc")
        self.titles = self.data / "Microlens_titles.csv"
        self.titles.write_text("item,title\n1,A\n2,B\n3,C\n4,D\n", encoding="utf-8")
        for hit, pair in [(1, (1, 2)), (3, (3, 4))]:
            sample = {"positive_item_ids": [pair[0]], "negative_item_ids": [pair[1]]}
            self.prefs(hit).write_text(json.dumps([sample]), encoding="utf-8")
        encoder = patch("hanorec.hars.encoder.QwenVLItemEncoder")
        self.encoder = encoder.start()
        self.addCleanup(encoder.stop)
        self.encoder.return_value.encode_title.side_effect = lambda t: np.array([1, ord(t) - 64])
        self.encoder.return_value.encode_image.return_value = np.array([1, 1])

    def prefs(self, hit):
        return self.out / f"train-mllm_dpo_{hit}.json"

    def run_cli(self, *flags, hit=1, text=True):
        argv = [
            "build_hardness", "--repo-root", str(self.root), "--dataset", "microlens",
            "--model", str(self.model), "--hit", str(hit), "--top-k", "2", *flags,
        ]
        if text:
            argv.append("--text-only")
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as output:
            build_hardness.main()
        return json.loads(output.getvalue())

    def test_two_tasks_share_catalog_and_neighbors_but_keep_distinct_outputs(self):
        first = self.run_cli()
        second = self.run_cli(hit=3)
        self.assertEqual(first["embeddings"], second["embeddings"])
        self.assertEqual(first["neighbors"], second["neighbors"])
        self.assertNotEqual(first["output"], second["output"])
        self.assertTrue(first["output"].endswith("train-llm_hanorec_1.json"))
        self.assertEqual(self.run_cli()["reused"], first["output"])
        self.assertEqual(self.run_cli("--validate-only")["validated"], first["output"])
        self.encoder.assert_called_once()
        self.encoder.return_value.encode_image.assert_not_called()
        self.assertEqual(self.run_cli("--force")["output"], first["output"])
        self.assertEqual(self.encoder.call_count, 2)

    def test_no_image_inputs_required_in_text_mode(self):
        text = self.run_cli()
        image_dir = self.data / "images"
        image_dir.mkdir()
        image = image_dir / "1.jpg"
        image.write_bytes(b"fake")
        multimodal = self.run_cli(text=False)
        self.assertNotEqual(text["embeddings"], multimodal["embeddings"])
        self.assertEqual(multimodal["missing_images"], 3)
        self.assertTrue(multimodal["output"].endswith("train-mllm_hanorec_1.json"))
        image.write_bytes(b"edit")
        with self.assertRaises(StaleArtifactError):
            self.run_cli("--validate-only", text=False)
        self.run_cli("--validate-only")

    def test_changed_model_at_same_path_and_timestamp_rejects_reuse(self):
        first = self.run_cli()
        stat = self.weights.stat()
        self.weights.write_bytes(b"def")
        os.utime(self.weights, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        with self.assertRaises(StaleArtifactError):
            self.run_cli()
        self.assertNotEqual(self.run_cli("--force")["embeddings"], first["embeddings"])

    def test_validate_only_detects_missing_or_changed_artifacts_and_parameters(self):
        with self.assertRaises(StaleArtifactError):
            self.run_cli("--validate-only")
        self.encoder.assert_not_called()
        output = Path(self.run_cli()["output"])
        for flags in [("--seed", "17"), ("--top-k", "3")]:
            with self.subTest(flags=flags), self.assertRaises(StaleArtifactError):
                self.run_cli("--validate-only", *flags)
        for path in (self.prefs(1), self.titles, output):
            before = path.read_bytes()
            path.write_bytes(before + b"\n")
            with self.subTest(file=path), self.assertRaises(StaleArtifactError):
                self.run_cli("--validate-only")
            path.write_bytes(before)
        self.encoder.assert_called_once()

    def test_intermediate_corruption_cannot_enter_a_second_task(self):
        first = self.run_cli()
        for name in ["embeddings", "neighbors"]:
            path = Path(first[name])
            before = path.read_bytes()
            path.write_bytes(b"broken")
            with self.subTest(name=name), self.assertRaises(StaleArtifactError):
                self.run_cli(hit=3)
            path.write_bytes(before)

    def test_force_cannot_overwrite_source_inputs(self):
        for path in (self.prefs(1), self.weights, self.titles):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "distinct paths"):
                self.run_cli("--force", "--output", str(path))
        self.encoder.assert_not_called()


if __name__ == "__main__":
    unittest.main()
