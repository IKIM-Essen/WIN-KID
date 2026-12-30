# Copyright 2025 by Miriam Balzer & Julian Welling, University of Duisburg-Essen
# Licensed under the MIT License
# This file may be copied, modified, and distributed under the terms of the MIT License.

import os
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

import preprocessing


class TestPreprocessing(unittest.TestCase):
    def test_organism_mapping(self):
        samples = pd.DataFrame(
            {"Sample_ID_IfH": ["a", "b"], "Organism_Code": ["X", "C"]}
        )
        with TemporaryDirectory() as tmp, patch.object(
            preprocessing, "ORGANISM_MAPPING_PATH", os.path.join(tmp, "mapping.csv")
        ):
            preprocessing.save_organism_mapping({0: "A", 2: "C"})
            with self.assertLogs("preprocessing", level="ERROR") as log:
                result, mapping = preprocessing.load_organism_mapping(samples)
            self.assertIn("Skipping sample a", log.output[0])
            self.assertEqual(mapping, {0: "A", 2: "C"})
            self.assertEqual(result.values.tolist(), [["b", 2]])
            with self.assertLogs("preprocessing", level="ERROR"), self.assertRaises(
                ValueError
            ):
                preprocessing.load_organism_mapping(samples.iloc[:1])


if __name__ == "__main__":
    unittest.main()
