"""Run from the repository root with python -m unittest discover -s tests."""
from contextlib import nullcontext
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from Code.preprocess import collect_images, image_filenames


class ImageSamplingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.groups = [Path(tmp.name) / name for name in ("cycling", "senescent")]
        for label, group in enumerate(self.groups):
            group.mkdir()
            for index in range(12):
                image = Image.new("L", (4, 4), color=label * 20 + index)
                image.save(group / f"{index:02}.PNG")
            (group / "notes.txt").touch()
            (group / "folder.jpg").mkdir()

    def test_only_regular_image_files_enter_the_sample(self):
        files = image_filenames(self.groups[0])
        self.assertEqual(files, [f"{index:02}.PNG" for index in range(12)])

    def test_balanced_and_full_splits_are_independent_of_directory_order(self):
        real_scandir = os.scandir
        real_listdir = os.listdir

        def run(reverse, selection):
            def scan(path):
                with real_scandir(path) as entries:
                    ordered = sorted(entries, key=lambda entry: entry.name, reverse=reverse)
                return nullcontext(ordered)

            def list_names(path):
                return sorted(real_listdir(path), reverse=reverse)

            with patch("os.scandir", scan), patch("os.listdir", list_names):
                return collect_images(*self.groups, train_ratio=0.75, random_state=42, **selection)

        for selection in ({}, {"train_samples_species": 6, "test_samples_species": 2}):
            with self.subTest(selection=selection):
                rng_state = random.getstate()
                expected = run(False, selection)
                actual = run(True, selection)
                self.assertEqual(random.getstate(), rng_state)
                for first, second in zip(expected, actual):
                    np.testing.assert_array_equal(first, second)
                train, test, train_labels, test_labels = actual
                train_ids = set(train[:, 0, 0].tolist())
                test_ids = set(test[:, 0, 0].tolist())
                self.assertTrue(train_ids.isdisjoint(test_ids))
                count = 8 if selection else 12
                self.assertEqual(len(train_ids | test_ids), 2 * count)
                np.testing.assert_array_equal(np.bincount(train_labels.ravel()), [3 * count // 4] * 2)
                np.testing.assert_array_equal(np.bincount(test_labels.ravel()), [count // 4] * 2)
