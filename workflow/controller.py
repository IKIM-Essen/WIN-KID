import argparse
from collections import Counter, defaultdict
from datetime import datetime
import time
import logging

import pandas as pd

import os
import config
import preprocessing
import classic_rf
import stacked_rf
import constants
import utils
import shutil
from execution_modes import ExecutionMode
from constants import (
    CLASSIC_RF_SETTINGS,
    MODEL_FOLDER,
    ORGANISM_COLUMN,
    STACKED_RF_SETTINGS,
    RESISTANCE_MAPPING,
)

from log import setup_logging

ANTIBIOTIC_COLUMN = "Antibiotic"
logger = logging.getLogger(__name__)


# TODO: Add Hyperparameter tuning
def process(dataset_list_input):

    # Preprocessing
    data_loader = preprocessing.DataLoader()
    if config.EXECUTION_MODE == ExecutionMode.PREDICT_AND_SAVE:
        preprocessed_data_input = data_loader.get_genotype_data_for_prediction(
            dataset_list_input
        )
    elif config.EXECUTION_MODE == ExecutionMode.PREDICT_AND_EVALUATE:
        preprocessed_data_input = data_loader.get_genotype_data_for_prediction(
            dataset_list_input
        )
    else:
        preprocessed_data_input = data_loader.get_preprocessed_data(dataset_list_input)
        preprocessed_data_input = preprocessing.filter_merged_input(
            preprocessed_data_input, config.MIN_SAMPLE_NUMBER
        )

    start_time = time.time()
    # Compute
    if not config.STACK_MODEL and not config.CROSS_VALIDATE:
        (
            rf_results,
            per_organism_results,
            y_test_count_results,
            y_train_count_results,
        ) = run_classic_rf(preprocessed_data_input)
        utils.display_results(rf_results[0])

    elif not config.STACK_MODEL and config.CROSS_VALIDATE:
        (
            rf_results,
            per_organism_results,
            y_test_count_results,
            y_train_count_results,
        ) = run_classic_rf_cv(preprocessed_data_input)

    elif config.STACK_MODEL and not config.CROSS_VALIDATE:
        (
            rf_results,
            per_organism_results,
            y_test_count_results,
            y_train_count_results,
            per_organism_count,
        ) = run_stacked_rf(dataset_list_input, preprocessed_data_input)

    elif config.STACK_MODEL and config.CROSS_VALIDATE:
        (
            rf_results,
            per_organism_results,
            y_test_count_results,
            y_train_count_results,
            per_organism_count,
        ) = run_stacked_rf_cv(preprocessed_data_input)

    else:
        raise ValueError("Model strategy is invalid")

    if config.EXECUTION_MODE == ExecutionMode.SAVE_TRAINED:
        preprocessing.save_organism_mapping(preprocessed_data_input.organism_mapping)

    # Save Evaluation
    if config.EXECUTION_MODE != ExecutionMode.PREDICT_AND_SAVE:
        utils.per_organism_evaluation_to_csv(per_organism_results)
        utils.evaluation_to_csv(rf_results, y_test_count_results, y_train_count_results)
        if config.STACK_MODEL:
            utils.feature_importance_to_csv(rf_results)
            per_organism_count.to_csv("Evaluation/Per_Organism_Evaluation_count.csv")
    logger.info("--- %s seconds for ML---", (time.time() - start_time))


def run_classic_rf(preprocessed_data_input):
    y_test_count_result, y_train_count_result, rf_result = ({}, {}, {})
    per_organism_results = {}

    for col in preprocessed_data_input.target_cols:
        # Filter and prepare data
        merged_filtered_input = preprocessed_data_input.merged_input
        merged_filtered_input = classic_rf.filter_preprocessed_data(
            merged_filtered_input, col
        )
        # Split data
        y_test, y_train, X_test, X_train = classic_rf.split_train_test(
            merged_filtered_input,
            merged_filtered_input[preprocessed_data_input.feature_cols],
            merged_filtered_input[col],
        )

        y_test_count_result[col] = Counter(y_test)
        y_train_count_result[col] = Counter(y_train)

        # Train and predict
        single_result = classic_rf.run_random_forest(
            X_train,
            y_train,
            X_test,
            y_test,
            col,
            constants.CLASSIC_RF_SETTINGS,
        )
        rf_result[col] = single_result

        # Arrange and evaluate results
        organism_test = merged_filtered_input.loc[y_test.index, ORGANISM_COLUMN]
        per_organism_results[col] = utils.evaluate_per_organism(
            single_result.y_pred, y_test, organism_test, single_result.y_score, col
        )

    return (
        [rf_result],
        per_organism_results,
        [y_test_count_result],
        [y_train_count_result],
    )


def run_classic_rf_cv(preprocessed_data_input):
    rf_results_return, y_test_count_results_return, y_train_count_results_return = (
        [],
        [],
        [],
    )
    per_organism_results_return = {}

    for col in preprocessed_data_input.target_cols:
        # Filter and prepare data
        merged_filtered_input = preprocessed_data_input.merged_input
        merged_filtered_input = classic_rf.filter_preprocessed_data(
            merged_filtered_input, col
        )
        X = merged_filtered_input[preprocessed_data_input.feature_cols]
        y = merged_filtered_input[col]

        # Cross-validation splits
        split_iterator = classic_rf.get_split_iterator(
            X,
            merged_filtered_input[ORGANISM_COLUMN],
        )
        fold_per_organism_results = defaultdict(list)

        skipped_fold_counter = 0
        # Iterate over folds
        for fold_idx, (train_idx, test_idx) in enumerate(split_iterator):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            if set(y_train.unique()) != set(y_test.unique()):
                skipped_fold_counter = +1
                continue

            # Train and predict
            result = classic_rf.run_random_forest(
                X_train,
                y_train,
                X_test,
                y_test,
                col,
                constants.CLASSIC_RF_SETTINGS,
            )

            # Add overall results
            if len(rf_results_return) <= fold_idx:
                rf_results_return.append({})
                y_test_count_results_return.append({})
                y_train_count_results_return.append({})
            (rf_results_return[fold_idx])[col] = result
            (y_test_count_results_return[fold_idx])[col] = y_test.value_counts()
            (y_train_count_results_return[fold_idx])[col] = y_train.value_counts()

            # Add results per organism
            organism_test = merged_filtered_input.iloc[test_idx][ORGANISM_COLUMN]
            per_fold_result = utils.evaluate_per_organism(
                result.y_pred, y_test, organism_test, result.y_score, col
            )
            fold_per_organism_results[col].append(per_fold_result)

        if skipped_fold_counter > 0:
            logger.warning(
                "Skipped fold for %s %s times: y_train and y_test have different classes.",
                col,
                skipped_fold_counter,
            )
        per_organism_results_return[col] = utils.average_per_organism_results(
            fold_per_organism_results[col]
        )

    return (
        rf_results_return,
        per_organism_results_return,
        y_test_count_results_return,
        y_train_count_results_return,
    )


def run_stacked_rf(dataset_list_input, preprocessed_data_input):
    if config.EXECUTION_MODE == ExecutionMode.SAVE_TRAINED and os.path.exists(
        MODEL_FOLDER
    ):
        shutil.rmtree(MODEL_FOLDER)
        print("Folder removed:", MODEL_FOLDER)
    # Prepare for first layer
    merged_filtered_input, X, y = stacked_rf.prepare_first_layer(
        preprocessed_data_input
    )
    X_train, X_test, y_train, y_test = stacked_rf.split_stacked_rf(X, y)

    count_per_organism = merge_count_per_org(
        preprocessed_data_input, X_train, X_test, y_train, y_test
    )

    # Run first and second layer
    # fmt: off
    (
        y_train_count_results,
        y_test_count_results,
        rf_results,
        per_organism_results
    ) = compute_stacked_rf(
        preprocessed_data_input,
        merged_filtered_input,
        X_train,
        X_test,
        y_train,
        y_test,
    )
    # fmt: on

    # Add overall results and evaluate
    rf_results = [rf_results]
    y_test_count_results = [y_test_count_results]
    y_train_count_results = [y_train_count_results]
    if config.EXECUTION_MODE == ExecutionMode.SAVE_TRAINED:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open((MODEL_FOLDER + "run_info.txt"), "w", encoding="utf-8") as f:
            f.write(f"Run executed at: {now}\n")

    if config.EXECUTION_MODE == ExecutionMode.PREDICT_AND_SAVE:
        utils.save_prediction_results(
            dataset_list_input, preprocessed_data_input, rf_results
        )

    if config.EXECUTION_MODE != ExecutionMode.PREDICT_AND_SAVE:
        utils.display_results(rf_results[0])
        utils.feature_importance_to_csv(rf_results)

    return (
        rf_results,
        per_organism_results,
        y_test_count_results,
        y_train_count_results,
        count_per_organism,
    )


def run_stacked_rf_cv(preprocessed_data_input):
    rf_results, y_test_count_results, y_train_count_results, count_per_org_list = (
        [],
        [],
        [],
        [],
    )
    per_organism_results = {}
    fold_per_organism_results = defaultdict(list)
    # Prepare for first layer
    merged_filtered_input, X, y = stacked_rf.prepare_first_layer(
        preprocessed_data_input
    )
    if config.EXECUTION_MODE != ExecutionMode.TRAIN_TEST:
        raise ValueError("--mode shall be TRAIN_TEST for cross validation")

    # Split
    skf, stratify_col = stacked_rf.get_stratified_split(preprocessed_data_input)

    # Run first and second layer
    for train_idx, test_idx in skf.split(X, stratify_col):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        count_per_org_list.append(
            merge_count_per_org(
                preprocessed_data_input, X_train, X_test, y_train, y_test
            )
        )

        (
            y_train_count,
            y_test_count,
            result_dic,
            fold_per_organism_result,
        ) = compute_stacked_rf(
            preprocessed_data_input,
            merged_filtered_input,
            X_train,
            X_test,
            y_train,
            y_test,
        )

        # Add overall results and evaluate
        rf_results.append(result_dic)
        y_test_count_results.append(y_test_count)
        y_train_count_results.append(y_train_count)

        # Add per organism result
        for target, per_target_result in fold_per_organism_result.items():
            fold_per_organism_results[target].append(per_target_result)
    for target, per_target_results in fold_per_organism_results.items():
        per_organism_results[target] = utils.average_per_organism_results(
            per_target_results
        )

    count_per_org_combined = pd.concat(count_per_org_list, ignore_index=True)
    count_cols = [
        c
        for c in count_per_org_combined.columns
        if c not in [ORGANISM_COLUMN, ANTIBIOTIC_COLUMN]
    ]
    per_org_count_averaged = count_per_org_combined.groupby(
        [ORGANISM_COLUMN, ANTIBIOTIC_COLUMN], as_index=False
    )[count_cols].mean()

    return (
        rf_results,
        per_organism_results,
        y_test_count_results,
        y_train_count_results,
        per_org_count_averaged,
    )


def merge_count_per_org(preprocessed_data_input, X_train, X_test, y_train, y_test):
    counts_test = count_per_org(
        X_test, y_test, preprocessed_data_input.organism_mapping
    )
    counts_train = count_per_org(
        X_train, y_train, preprocessed_data_input.organism_mapping
    )

    train_renamed = counts_train.rename(
        columns={c: f"Train_Count_{c}" for c in RESISTANCE_MAPPING}
    )
    test_renamed = counts_test.rename(
        columns={c: f"Test_Count_{c}" for c in RESISTANCE_MAPPING}
    )

    merged_amr = test_renamed.merge(
        train_renamed,
        on=[ORGANISM_COLUMN, ANTIBIOTIC_COLUMN],
        how="inner",
    )

    return merged_amr


def count_per_org(X_input, y_input, organism_mapping):
    count = y_input.copy()
    count[ORGANISM_COLUMN] = X_input[ORGANISM_COLUMN]
    long_df = count.melt(
        id_vars=ORGANISM_COLUMN,
        value_vars=y_input.columns,
        var_name=ANTIBIOTIC_COLUMN,
        value_name="AMR_Result",
    )
    inv_map = {v: k for k, v in RESISTANCE_MAPPING.items()}
    long_df["AMR_Result"] = long_df["AMR_Result"].map(inv_map)
    counts = (
        long_df.dropna(subset=["AMR_Result"])
        .groupby([ORGANISM_COLUMN, ANTIBIOTIC_COLUMN, "AMR_Result"])
        .size()
        .reset_index(name="count")
    )
    amr_table = counts.pivot_table(
        index=[ORGANISM_COLUMN, ANTIBIOTIC_COLUMN],
        columns="AMR_Result",
        values="count",
        fill_value=0,
    ).reset_index()

    expected_cols = list(RESISTANCE_MAPPING.keys())
    amr_table = amr_table.reindex(
        columns=[ORGANISM_COLUMN, ANTIBIOTIC_COLUMN] + expected_cols,
        fill_value=0,
    )

    amr_table[ORGANISM_COLUMN] = amr_table[ORGANISM_COLUMN].map(organism_mapping)

    return amr_table


def compute_stacked_rf(
    preprocessed_data_input, merged_filtered_input, X_train, X_test, y_train, y_test
):
    (
        y_train_count_results,
        y_test_count_results,
        rf_results,
        per_organism_results,
    ) = ({}, {}, {}, {})

    proba_train_joined = pd.DataFrame([])
    proba_test_joined = pd.DataFrame([])

    # first layer
    proba_train_joined, proba_test_joined = stacked_rf.run_first_layer(
        preprocessed_data_input,
        CLASSIC_RF_SETTINGS,
        y_test,
        y_train,
        X_test,
        X_train,
        proba_train_joined,
        y_train_count_results,
        y_test_count_results,
    )

    # Second layer
    (
        y_proba_train,
        X_proba_train,
        y_proba_test,
        X_proba_test,
        organism_test,
    ) = stacked_rf.prepare_second_layer_data(
        preprocessed_data_input,
        merged_filtered_input,
        proba_train_joined,
        proba_test_joined,
    )
    for target in preprocessed_data_input.target_cols:
        # Filter out NA values
        (
            X_train_filtered,
            y_train_filtered,
            X_test_filtered,
            y_test_filtered,
            organism_test_filtered,
        ) = stacked_rf.filter_na_values(
            y_proba_train,
            X_proba_train,
            y_proba_test,
            X_proba_test,
            organism_test,
            target,
        )

        second_layer_result = classic_rf.run_random_forest(
            X_train_filtered,
            y_train_filtered,
            X_test_filtered,
            y_test_filtered,
            target,
            STACKED_RF_SETTINGS,
        )

        # Add results and evaluate
        rf_results[target] = second_layer_result
        y_pred = second_layer_result.y_pred
        per_organism_perf = utils.evaluate_per_organism(
            y_pred,
            y_test_filtered,
            organism_test_filtered,
            second_layer_result.y_score,
            target,
        )

        # Mapping organism name to string
        organism_mapping = preprocessed_data_input.organism_mapping
        per_organism_results[target] = {
            organism_mapping.get(org_code, f"Unknown ({org_code})"): metrics
            for org_code, metrics in per_organism_perf.items()
        }

    return y_train_count_results, y_test_count_results, rf_results, per_organism_results


if __name__ == "__main__":

    logfile = "Evaluation/run.log"

    # Create log directory if it does not exist
    log_dir = os.path.dirname(logfile)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    setup_logging(
        logfile=logfile,
        console_level=config.LOGGING_LEVEL,
        file_level=logging.DEBUG,
    )

    parser = argparse.ArgumentParser(
        description="Run stackPred on multiple datasets from a settings file"
    )
    parser.add_argument("path_file", help="Path to the settings CSV file")

    args = parser.parse_args()

    dataset_list = utils.load_dataset_paths(args.path_file)

    process(dataset_list)
