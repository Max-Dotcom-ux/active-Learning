# Active learning and UIP–GPR fusion for perovskite recipe design

This source distribution covers sequential random-forest active learning, UIP data augmentation, Gaussian process regression (GPR) with PCE-based fusion, GA selection using out-of-fold predictions, inverse recipe design, and SHAP analysis.

## Models used in the workflow

- **Active learning** uses a committee of three independently trained random forest regressors (RF). Each round fits all three RF configurations specified in the configuration file. Cross-validation reports their errors, and all three models are refitted on the current training set. Each predicts VOC, JSC, and FF. The disagreement among the three models estimates the uncertainty used to rank candidate recipes.
- **Forward prediction** uses Gaussian process regression (GPR) trained with UIP-augmented data. A GPR for VOC, JSC, and FF is combined with a separate GPR for power conversion efficiency (PCE) using the estimated observation noise.
- **Model selection and inverse design** use a genetic algorithm (GA) to select candidate GPR runs from out-of-fold predictions. A hybrid particle swarm and genetic search (PSO–GA) uses the selected GPR ensemble to find recipes that match the specified performance targets.

## Environment

Set up CPython 3.7.16 in an isolated environment and install the pinned dependencies.

    python -m pip install -r requirements.txt

Use the same environment to load models created by a run. The tested release environment uses scikit-learn 0.23.2.

## Input data

Place a training workbook named **raw_data_perovskite.xlsx** and an evaluation workbook named **raw_test_data.xlsx** in the project directory. Each workbook's first sheet must contain numeric columns **X1**, **X2**, **X3**, **X4**, **X5**, **VOC**, **JSC**, and **FF**. Use volts for VOC, mA cm⁻² for JSC, and percent for FF. Supply your own workbooks.

## Private configuration

**config.example.ini** lists each setting as `name=`. Each of the three RF committee members has its own section. Copy the template to **config.local.ini**, fill in the sections used by your stage, and point **UIP_CONFIG** to the copy. Existing private JSON configurations are also supported.

Use one UIP radius per feature in X1–X5 order. The SMOTE section is only needed for SMOTE. Supply GPR kernel families and virtual alphas as lists, GPR bounds and GA initialization probabilities as pairs, and RF settings separately for each member. In a private INI file, use JSON syntax for lists and booleans. To specify unlimited RF depth explicitly, enter `null` for that member’s `max_depth`.

    $env:UIP_CONFIG = 'C:/path/to/config.local.ini'

The public no-GA comparison uses member 1 in configuration order. Earlier code selected the member with the lowest cross-validation error, so the two baselines can give different results. Use the original protocol, inputs and experimental configuration to reproduce a historical comparison. GA population size, generations, crossover probability, mutation probabilities and random seed are read before ensemble selection. The GA uses training out-of-fold predictions to select among the configured GPR members.

## Run the workflow

1. Preprocess the training workbook.

       python run_preprocessing.py

2. Train the three-RF committee, evaluate the round and select the next batch.

       python run_cross_validation.py
       python run_evaluate_round.py
       python run_active_learning.py

   For another round, update the local training workbook with the measured results and rerun these steps, starting with preprocessing.

3. Generate UIP virtual samples, train the fusion candidates, evaluate the first configured member as the prespecified no-GA comparison, and run GA selection.

       python run_fusion.py

   Use **--stage train** for training only or **--stage ga** to reuse a matching completed run. Each run uses one augmentation factor. Set **fusion.numel** in the configuration or pass one positive integer with **--n** before training.

4. Search for recipes matching your performance targets. The following target values demonstrate the command.

       python run_inverse_design.py --voc 1.10 --jsc 23.0 --ff 80.0 --top 5

   X1 is evaluated at 0.01 precision and X2–X5 are evaluated as integers.

5. Generate SHAP outputs from a completed GA run.

       python Shap_analysis.py --plot summary

   Available plot types include **bars**, **dependence**, **pairwise**, **interaction-maps**, and **general**. The interaction maps approximate pairwise interactions with finite differences of model predictions. Use **--ga-results** and **--loader-excel** with inverse design or SHAP to select a specific GA run and its corresponding processed training workbook.

Model files, metrics, plots, and recommendation tables are generated locally. Keep these outputs and any private configuration outside the public package.

## Run regression tests

    python -m unittest discover -s tests

The tests use temporary synthetic data. Set UIP_CONFIG to a completed private configuration before running them.
