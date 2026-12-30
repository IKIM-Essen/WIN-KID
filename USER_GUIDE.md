# User Guide

## Phenotype Prediction
### Preprocessing
- Genotypic and phenotypic data are read in directly, preprocessed and fed into an RF model
- Metrics such as ROC are calculated for the results

### Input Data
- Genotypic information needs to be provided as derived RGIs CARD results in .gff format
- Phenotypic information needs to be provided as antibiogram in .csv format

### Sequence information
- Path to folder containing fasta files needs to be provided at FASTA_DIR in constants.py
- files need to be zipped fasta format (fna.gz)
- activate kmere integration by settin KMERE in config.py to TRUE

### Stacked Random Forest Example
Predict antibiogram for PATRIC samples on prepareddata and trained models:
- Set `EXECUTION_MODE = ExecutionMode.PREDICT_AND_SAVE` in the `config.py`
- Run `python workflow/controller.py resources/settings/DataPaths_predict.csv`
- See result at `resources/DataSets/BVBRC_use_case/Result_BVBCR_use_case.csv`

### Stacked Random Forest Instructions
- Set `STACK_MODEL = True` in the `config.py`
- Train and Test:
  - Set `EXECUTION_MODE = ExecutionMode.TRAIN_TEST` in the `config.py`
  - Add the paths to the data records that shall be processed to `resources/settings/DataPaths.csv`
  - Run `python workflow/controller.py resources/settings/DataPaths.csv`
- Train models and save them for later predictions:
  - Set `EXECUTION_MODE = ExecutionMode.SAVE_TRAINED` in `workflow/config.py`.
  - Add the paths to the data records that shall be processed to `resources/settings/DataPaths.csv`
  - Run `python workflow/controller.py resources/settings/DataPaths.csv`
  - Both RF variants save the preprocessing mapping to `rf_models/organism_mapping.csv`. The `Code` column contains the numeric encoding and `Organism` contains the original `Organism_Code` value. Each training run in `SAVE_TRAINED` replaces this file.
- Make predictions with earlier saved models:
  - Set `EXECUTION_MODE = ExecutionMode.PREDICT_AND_SAVE` in `workflow/config.py`.
  - `PREDICT_AND_SAVE` and `PREDICT_AND_EVALUATE` load the mapping saved with the models. Unknown organisms are logged as errors and their samples are skipped. A missing mapping file or no remaining known samples stops the run.
  - Add the paths to the data records that shall be processed to `resources/settings/DataPaths.csv`. The csv corresponding to `PathToCsv` only needs to hold `Sample_ID_IfH` and `Organism_Code`
  - Run `python workflow/controller.py resources/settings/DataPaths.csv`

### Stacked Random Forest Architecture
Relies on two RF layers for prediction
- All antibiotics share the same train/test split within each evaluation fold
- Layer 1:
  - Input: pre-processed data
  - For each AB one RF model
  - Five internal folds generate out-of-fold predictions on the training set. Test probabilities are the median across the five models.
  - Output: Probabilities for each class (S/I/R)
- The Layer 1 results for each AB are combined
- Layer 2:
  - Input: combined probabilities from Layer 1 and the organism code
  - For each AB one RF model
  - Output: The class with the highest probability according to the Layer 2

![alt text](resources/images/Stacked_Diagram.png)
- Reasoning:
- Results of several ABs can be combined with each other despite the RF approach
- Correlations between the AB resistances can be learned
- Combination of multiple ABs is not possible with only one layer, because not all AB resistances are known for any sample and `NaN` is not supported as target value

### One Layer Random Forest
- Set `STACK_MODEL = False` and `EXECUTION_MODE = ExecutionMode.TRAIN_TEST` in `config.py` for evaluation
- Add the paths to the data records that are processed to the `resources/settings/DataPaths.csv`
- Run `python workflow/controller.py resources/settings/DataPaths.csv`

### Evaluate Prediction
- Set `STACK_MODEL = True` and `EXECUTION_MODE = ExecutionMode.PREDICT_AND_EVALUATE` in `config.py` to evaluate saved models against reference results
- The real result csv file needs to contain resistance classification to perform that
- UME test data: `/groups/ds/Win-KID/UKM_Sciebo/Essen_Isolates/subset_0125_UME_Paper`
- UKM test data: `/groups/ds/Win-KID/UKM_Sciebo/Retrospective_Dec22-Jul24_all-species/subset_retro_UKM_Paper`

#### Very major and major error rates

Both rates are calculated per antibiotic. For these metrics, S (susceptible, standard dosing regimen) and I (susceptible, increased exposure) are grouped as susceptible.

- **Very major error (VME) rate** is the percentage of reference-resistant (R) samples incorrectly predicted as S or I.
- **Major error (ME) rate** is the percentage of reference-susceptible (S or I) samples incorrectly predicted as R.

If the corresponding reference group is empty, the rate is undefined (`NaN`).
