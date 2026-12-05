"""Regression checks for compact preparation, retries and shared patch loading."""

import json
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from metastasis.features import load_bag
from metastasis.preparation import preparation_settings, prepare_slide, verify_compact

ROOT = Path(__file__).resolve().parents[1]


class PreparationTest(unittest.TestCase):
    def test_alignment_resume_and_source_cleanup(self):
        with (ROOT / "configs/project.toml").open("rb") as stream:
            settings = preparation_settings(tomllib.load(stream), budget=4, seed=413)
        source_features = np.arange(7 * 1024, dtype="float32").reshape(7, 1024)
        source_coords = np.array([[i * 4, i * 8] for i in range(7)], dtype="int64")
        temporary_paths = []
        committed = []

        def fake_download(settings, remote, destination, file_info, token):
            temporary_paths.append(destination)
            if remote.endswith(".pt"):
                torch.save(torch.from_numpy(source_features), destination)
            else:
                with h5py.File(destination, "w") as file:
                    dataset = file.create_dataset("coords", data=source_coords)
                    dataset.attrs["patch_size"] = 527
            return "fixture"

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "preparation.json").write_text(json.dumps(settings))
            files = {"embeddings/normal_001.pt": None, "patches/patches/normal_001.h5": None}

            def persist():
                self.assertTrue(all(p.exists() for p in temporary_paths))
                verify_compact(root / "slides/normal_001.npz", settings, "normal_001")
                committed.append(True)

            with patch("metastasis.preparation.download_file", side_effect=fake_download) as download:
                self.assertEqual(prepare_slide(root, settings, "normal_001", files, "secret", persist), "prepared")
                self.assertEqual(download.call_count, 2)
                self.assertEqual(prepare_slide(root, settings, "normal_001", files, "secret", persist), "reused")
                self.assertEqual(download.call_count, 2)
            self.assertEqual(len(committed), 1)
            self.assertTrue(all(not p.exists() for p in temporary_paths))
            with np.load(root / "slides/normal_001.npz") as bag:
                np.testing.assert_array_equal(bag["features"], source_features[bag["indices"]])
                np.testing.assert_array_equal(bag["coords"], source_coords[bag["indices"]])
            first = load_bag(root, "normal_001", 4, 413)
            second = load_bag(root, "normal_001", 4, 413)
            torch.testing.assert_close(first[0].mean(0), second[0].mean(0))
            self.assertTrue(torch.isfinite(first[1]).all())
            with self.assertRaises(ValueError):
                load_bag(root, "normal_001", 2, 413)
            with self.assertRaises(FileNotFoundError):
                load_bag(root, "tumor_001", 4, 413)


if __name__ == "__main__":
    unittest.main()
