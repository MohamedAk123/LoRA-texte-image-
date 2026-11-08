import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from zellige_lora.common import local_path, read_jsonl, sha256, write_jsonl
from zellige_lora.data import prepare, split_groups, validate_rows, verify_dataset
from zellige_lora.evaluate import paired_deltas
from zellige_lora.train import validate_config


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.rows = []
        rng = np.random.default_rng(42)
        for index in range(20):
            path = cls.root / f"fixture-{index}.png"
            Image.fromarray(rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)).save(path)
            cls.rows.append({"id": f"fixture-{index}", "file_name": path.name,
                "caption": "Synthetic random pixels used only in software tests.",
                "group_id": f"group-{index // 2}", "approved": True, "visual_reviewed": True,
                "license_reviewed": True, "watermark_free": True, "source_url": "https://example.invalid/fixture",
                "author": "Test fixture", "license": "CC0", "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                "title": "Synthetic software test fixture", "sha256": sha256(path)})

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_deterministic_group_split(self):
        split = split_groups(self.rows, 6, 42)
        self.assertEqual(split, split_groups(list(reversed(self.rows)), 6, 42))
        self.assertEqual(sum(value == "test" for value in split.values()), 6)
        for index in range(0, 20, 2):
            self.assertEqual(split[f"fixture-{index}"], split[f"fixture-{index + 1}"])

    def test_impossible_group_split(self):
        with self.assertRaises(ValueError):
            split_groups(self.rows, 5, 42)

    def test_rejects_missing_licence_review_and_wrong_count(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["license_reviewed"] = False
        with self.assertRaisesRegex(ValueError, "Vérifications"):
            validate_rows(rows, self.root)
        with self.assertRaisesRegex(ValueError, "20 à 50"):
            validate_rows(rows[:19], self.root)

    def test_rejects_changed_file_and_unsupported_licence(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "modifié"):
            validate_rows(rows, self.root)
        rows[0]["license"] = "All rights reserved"
        with self.assertRaisesRegex(ValueError, "Licence"):
            validate_rows(rows, self.root)

    def test_preparation_integrity_and_no_overwrite(self):
        manifest = self.root / "manifest.jsonl"
        destination = self.root / "processed"
        write_jsonl(manifest, self.rows)
        info = prepare(manifest, self.root, destination)
        self.assertEqual((info["train_count"], info["test_count"]), (14, 6))
        with self.assertRaises(FileExistsError):
            prepare(manifest, self.root, destination)
        row = read_jsonl(destination / "train" / "metadata.jsonl")[0]
        (destination / "train" / row["file_name"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "modifiée"):
            verify_dataset(destination)

    def test_exact_duplicate_is_rejected(self):
        rows = copy.deepcopy(self.rows)
        duplicate = self.root / "duplicate.png"
        duplicate.write_bytes((self.root / rows[0]["file_name"]).read_bytes())
        rows[1]["file_name"], rows[1]["sha256"] = duplicate.name, sha256(duplicate)
        manifest = self.root / "duplicate_manifest.jsonl"
        write_jsonl(manifest, rows)
        with self.assertRaisesRegex(ValueError, "Doublon"):
            prepare(manifest, self.root, self.root / "duplicate_output")

    def test_path_escape_is_rejected(self):
        with self.assertRaises(ValueError):
            local_path(self.root, "../outside.png")


class ProtocolTests(unittest.TestCase):
    def test_paired_scores_use_prompt_and_seed(self):
        rows = [
            {"variant": "baseline", "prompt_id": "p", "seed": 1, "clip_text_cosine": .2, "safety_filtered": False},
            {"variant": "rank-4", "prompt_id": "p", "seed": 1, "clip_text_cosine": .3, "safety_filtered": False},
            {"variant": "rank-4", "prompt_id": "p", "seed": 2, "clip_text_cosine": .7, "safety_filtered": False},
        ]
        measured = paired_deltas(rows)
        self.assertAlmostEqual(measured[1]["clip_cosine_delta_vs_base"], .1)
        self.assertIsNone(measured[2]["clip_cosine_delta_vs_base"])

    def test_invalid_training_config(self):
        config = {"resolution": 512, "batch_size": 1, "gradient_accumulation_steps": 4, "learning_rate": 1e-4}
        validate_config(config, [4, 8], [250])
        with self.assertRaises(ValueError):
            validate_config(config, [0], [250])
        with self.assertRaises(ValueError):
            validate_config(config, [4], [-1])


if __name__ == "__main__":
    unittest.main()

