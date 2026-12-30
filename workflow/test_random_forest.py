# Copyright 2025 by Miriam Balzer & Julian Welling, University of Duisburg-Essen
# Licensed under the MIT License
# This file may be copied, modified, and distributed under the terms of the MIT License.

import os
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
import config
from execution_modes import ExecutionMode
import preprocessing
import pandas as pd
import utils
import controller


class TestRandomForest(unittest.TestCase):
    # The prediction fixture contains sample IDs and organisms, but no AST labels.
    @patch.object(config, "EXECUTION_MODE", ExecutionMode.PREDICT_AND_SAVE)
    @patch.object(preprocessing, "EXECUTION_MODE", ExecutionMode.PREDICT_AND_SAVE)
    @patch.object(config, "STACK_MODEL", True)
    @patch.object(config, "CROSS_VALIDATE", False)
    def test_process(self):

        dataset_list = utils.load_dataset_paths(
            "resources/test_data/random_forest_TestSet/DataPaths_predict.csv"
        )

        # Bundled models predate the mapping file. Supply a test-only fixture.
        with TemporaryDirectory() as tmp, patch.object(
            preprocessing, "ORGANISM_MAPPING_PATH", os.path.join(tmp, "mapping.csv")
        ):
            preprocessing.save_organism_mapping({0: "ECO", 1: "EKP", 2: "PTX"})
            controller.process(dataset_list)

        output_path = (
            "resources/test_data/random_forest_TestSet/Result_BVBCR_use_case.csv"
        )
        self.assertTrue(os.path.exists(output_path), f"{output_path} was not created")

        df = pd.read_csv(output_path)

        self.assertFalse(df.empty, "CSV file is empty")
        self.assertGreater(len(df.columns), 0, "CSV file has no columns")


if __name__ == "__main__":
    unittest.main()
