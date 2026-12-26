import pickle
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd

from own_package.cross_validation import run_kf
from own_package.active_learning import acquisition_opt, compute_committee_uncertainty
from own_package.data_augmentation import (
    RECIPE_MAX,
    RECIPE_MIN,
    produce_invariant,
    produce_smote,
)
from own_package.features_labels_setup import Features_labels, load_testset_to_fl
from own_package.ga_combination import _load_saved_model, ga_opt
from own_package.ga_combination import _model_files_for_selected_run
from own_package.models import RandomForestRegressionModel
from own_package.models import GaussianProcessRegressionModel
from own_package.pso_ga import pso_ga
from own_package.others import round_sigfigs
from own_package.round_manager import (
    validate_model_data_binding,
    write_model_data_manifest,
)
from run_hparam_opt import clean_virtual_feature_values
from run_inverse_design import canonicalize_inverse_recipe


FEATURE_NAMES = np.asarray(['X1', 'X2', 'X3', 'X4', 'X5'])
LABEL_NAMES = np.asarray(['VOC', 'JSC', 'FF'])


class RegressionFixTests(unittest.TestCase):
    def test_round_sigfigs_nonzero(self):
        self.assertEqual(round_sigfigs(12345, 2), 12000)

    def test_random_generation_handles_unscaled_columns(self):
        features = np.array([
            [0.3, 0.0, 1.0, 3000.0, 10.0, 10.0, 90.0],
            [1.5, 1.0, 0.0, 6000.0, 40.0, 60.0, 150.0],
        ])
        labels = np.array([[1.0], [2.0]])
        fl = Features_labels(features, labels, norm_mask=[1, 2])
        generated = fl.generate_random_examples(10)

        self.assertEqual(generated['gen_features_c_a'].shape, (10, 7))
        self.assertTrue(set(generated['gen_features_c_a'][:, 1]).issubset({0.0, 1.0}))
        self.assertTrue(set(generated['gen_features_c_a'][:, 2]).issubset({0.0, 1.0}))

    def test_fold_label_scaler_is_fitted_on_training_rows_only(self):
        features = np.column_stack([
            np.linspace(0.3, 1.5, 10),
            np.linspace(3000, 6000, 10),
            np.linspace(10, 40, 10),
            np.linspace(10, 60, 10),
            np.linspace(90, 150, 10),
        ])
        labels = np.column_stack([
            np.arange(10.0),
            np.arange(10.0) + 20.0,
            np.arange(10.0) + 80.0,
        ])
        fl = Features_labels(
            features,
            labels,
            features_c_names=FEATURE_NAMES,
            labels_names=LABEL_NAMES,
            normalise_labels=True,
        )

        for train_fl, val_fl in fl.create_kf(5, shuffle=False):
            np.testing.assert_allclose(train_fl.labels_scaler.data_min_, train_fl.labels.min(axis=0))
            np.testing.assert_allclose(train_fl.labels_scaler.data_max_, train_fl.labels.max(axis=0))
            self.assertIs(train_fl.labels_scaler, val_fl.labels_scaler)

    def test_normalized_model_serialization_restores_original_scale(self):
        features = np.column_stack([
            np.linspace(0.3, 1.5, 12),
            np.linspace(3000, 6000, 12),
            np.linspace(10, 40, 12),
            np.linspace(10, 60, 12),
            np.linspace(90, 150, 12),
        ])
        labels = np.column_stack([
            np.linspace(1.0, 1.2, 12),
            np.linspace(20.0, 25.0, 12),
            np.linspace(70.0, 85.0, 12),
        ])
        fl = Features_labels(features, labels, normalise_labels=True)
        model = RandomForestRegressionModel(fl, n_estimators=5, random_state=1, n_jobs=1)
        model.train_model(fl)
        serialized = model.serializable_model()
        prediction = serialized.predict(fl.features_c_norm[:2])

        self.assertEqual(prediction.shape, (2, 3))
        self.assertGreater(float(prediction[:, 1].mean()), 10.0)

    def test_test_loader_rejects_missing_features(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workbook = Path(temp_dir) / 'missing.xlsx'
            pd.DataFrame({'X1': [0.3], 'X2': [3000]}).to_excel(workbook, index=False)
            with self.assertRaisesRegex(KeyError, 'Missing feature columns'):
                load_testset_to_fl(workbook)

    def test_virtual_cleaning_reports_nonnumeric_before_integer_cast(self):
        bad = pd.DataFrame({
            'X1': [0.3],
            'X2': ['bad'],
            'X3': [10],
            'X4': [10],
            'X5': [90],
        })
        with self.assertRaisesRegex(ValueError, 'X2'):
            clean_virtual_feature_values(bad)

    def test_augmentation_keeps_all_recipe_features_continuous_and_bounded(self):
        features = np.array([
            [0.3, 3000.0, 10.0, 10.0, 90.0],
            [0.5, 3300.0, 20.0, 20.0, 100.0],
            [0.8, 3600.0, 30.0, 30.0, 110.0],
        ])
        labels = np.array([
            [1.0, 20.0, 80.0],
            [1.1, 21.0, 81.0],
            [1.2, 22.0, 82.0],
        ])

        smote_features, _ = produce_smote(features, labels, numel=3, random_state=7)
        uip_features, _ = produce_invariant(features, labels, numel=3, random_state=7)
        for generated in (smote_features, uip_features):
            self.assertTrue(np.all(generated >= RECIPE_MIN))
            self.assertTrue(np.all(generated <= RECIPE_MAX))
            self.assertTrue(np.any(np.modf(generated[:, 1:])[0] != 0.0))
        self.assertTrue(np.any(np.mod(smote_features[:, 1] - 3000.0, 300.0) != 0.0))
        self.assertTrue(np.any(np.mod(uip_features[:, 2] - 10.0, 10.0) != 0.0))

    def test_committee_uncertainty_is_normalized_disagreement_sum(self):
        prediction_std = np.array([[0.1, 2.0, 8.0], [0.1, 2.0, 4.0]])
        disagreement, normalized_std = compute_committee_uncertainty(
            prediction_std,
            label_scale=np.array([1.0, 10.0, 20.0]),
        )
        np.testing.assert_allclose(normalized_std[0], [0.1, 0.2, 0.4])
        np.testing.assert_allclose(disagreement, np.sum(normalized_std, axis=1))

    def test_augmented_gpr_trains_on_continuous_virtual_recipes(self):
        features = np.column_stack([
            np.linspace(0.3, 1.5, 12),
            np.linspace(3000.0, 6000.0, 12),
            np.linspace(10.0, 40.0, 12),
            np.linspace(10.0, 60.0, 12),
            np.linspace(90.0, 150.0, 12),
        ])
        labels = np.column_stack([
            1.0 + features[:, 0] * 0.1,
            20.0 + features[:, 1] / 1000.0,
            70.0 + features[:, 2] * 0.2,
        ])
        fl = Features_labels(
            features,
            labels,
            features_c_names=FEATURE_NAMES,
            labels_names=LABEL_NAMES,
        )
        augmented = fl.create_full_augmented('uip', numel=1, random_state=17)
        self.assertEqual(augmented.count, 24)
        self.assertTrue(np.any(np.modf(augmented.features_c[12:, 1:])[0] != 0.0))

        model = GaussianProcessRegressionModel(augmented, real_training_count=fl.count)
        model.train_model(augmented)
        prediction = model.predict(augmented.features_c_norm[:2])
        self.assertEqual(prediction.shape, (2, 3))
        self.assertTrue(np.isfinite(prediction).all())

    def test_pso_ga_keeps_continuous_dimensions_continuous(self):
        evaluated = []

        def fitness(values):
            evaluated.append(list(values))
            return (float(np.sum(np.square(values))),)

        state = random.getstate()
        random.seed(5)
        try:
            pso_ga(
                func=fitness,
                pmin=[0.3, 3000.0],
                pmax=[1.5, 6000.0],
                smin=[0.001, 1.0],
                smax=[0.2, 300.0],
                int_idx=None,
                params={
                    'c1': 1.5, 'c2': 1.5, 'wmin': 0.4, 'wmax': 0.9,
                    'ga_iter_min': 1, 'ga_iter_max': 1, 'iter_gamma': 1,
                    'ga_num_min': 2, 'ga_num_max': 2, 'num_beta': 1,
                    'tourn_size': 2, 'cxpd': 0.5, 'mutpd': 0.1,
                    'indpd': 0.5, 'eta': 0.5, 'pso_iter': 1, 'swarm_size': 8,
                },
                ga=False,
            )
        finally:
            random.setstate(state)
        self.assertTrue(evaluated)
        self.assertTrue(any(abs(row[0] - round(row[0])) > 1e-8 for row in evaluated))
        self.assertTrue(any(abs(row[1] - round(row[1])) > 1e-8 for row in evaluated))

    def test_inverse_recipe_precision_is_applied_before_prediction(self):
        recipe = canonicalize_inverse_recipe([0.3149, 3123.7, 19.6, 24.4, 101.8])
        np.testing.assert_allclose(recipe, [0.31, 3124.0, 20.0, 24.0, 102.0])
        self.assertEqual(float(recipe[0]), round(float(recipe[0]), 2))
        self.assertTrue(np.all(recipe[1:] == np.rint(recipe[1:])))

    def test_pso_ga_accepts_float_bounds_for_integer_dimensions(self):
        evaluated = []

        def fitness(values):
            evaluated.append(list(values))
            return (float(np.sum(np.square(values))),)

        state = random.getstate()
        random.seed(9)
        try:
            pso_ga(
                func=fitness,
                pmin=[0.3, 3000.0],
                pmax=[1.5, 3010.0],
                smin=[0.001, 1.0],
                smax=[0.2, 2.0],
                int_idx=[1],
                params={
                    'c1': 1.5, 'c2': 1.5, 'wmin': 0.4, 'wmax': 0.9,
                    'ga_iter_min': 1, 'ga_iter_max': 1, 'iter_gamma': 1,
                    'ga_num_min': 2, 'ga_num_max': 2, 'num_beta': 1,
                    'tourn_size': 2, 'cxpd': 0.5, 'mutpd': 0.1,
                    'indpd': 0.5, 'eta': 0.5, 'pso_iter': 1, 'swarm_size': 8,
                },
                ga=False,
            )
        finally:
            random.setstate(state)
        self.assertTrue(evaluated)
        self.assertTrue(all(row[1] == round(row[1]) for row in evaluated))

    def test_active_learning_selects_sequential_ranked_batch(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            models_dir = root / 'models'
            models_dir.mkdir()
            features = np.array([
                [0.31, 3101.0, 11.0, 11.0, 91.0],
                [0.41, 3202.0, 12.0, 12.0, 92.0],
                [0.61, 3403.0, 13.0, 13.0, 93.0],
                [0.71, 3504.0, 14.0, 14.0, 94.0],
                [0.91, 3705.0, 15.0, 15.0, 95.0],
                [1.11, 3906.0, 16.0, 16.0, 96.0],
            ])
            labels = np.column_stack((
                1.0 + features[:, 0] * 0.1,
                20.0 + features[:, 1] / 1000.0,
                75.0 + features[:, 2] * 0.2,
            ))
            workbook = root / 'processed.xlsx'
            with pd.ExcelWriter(workbook, engine='openpyxl') as writer:
                pd.DataFrame(features, columns=FEATURE_NAMES).to_excel(
                    writer, sheet_name='features', index=False
                )
                pd.DataFrame(labels, columns=LABEL_NAMES).to_excel(
                    writer, sheet_name='cutoff', index=False
                )

            fl = Features_labels(
                features,
                labels,
                features_c_names=FEATURE_NAMES,
                labels_names=LABEL_NAMES,
            )
            for idx, seed in enumerate((11, 22, 33)):
                model = RandomForestRegressionModel(
                    fl,
                    n_estimators=7,
                    max_depth=3,
                    random_state=seed,
                    n_jobs=1,
                )
                model.train_model(fl)
                joblib.dump(model.serializable_model(), models_dir / f'rf_{idx}.pkl')

            summary, output_file = acquisition_opt(
                bounds=[[0, 2], [0, 2], [0, 0], [0, 0], [0, 0]],
                loader_file=str(workbook),
                normalise_labels=False,
                write_dir=str(root),
                opt_mode='random_search',
                opt_params={'random_search_size': 5},
                batch_size=2,
                random_state=123,
            )
            self.assertEqual(len(summary), 2)
            self.assertEqual(summary['Selection_Order'].tolist(), [1, 2])
            self.assertEqual(summary['Known_Set_Size_Before'].tolist(), [6, 7])
            self.assertEqual(summary['Known_Set_Size_After'].tolist(), [7, 8])
            self.assertEqual(len(summary.drop_duplicates(subset=list(FEATURE_NAMES))), 2)
            with pd.ExcelFile(output_file) as output_workbook:
                self.assertEqual(
                    output_workbook.sheet_names,
                    ['Batch_1', 'Batch_2', 'Sequential_Batch_Summary'],
                )
                ranked = pd.read_excel(output_workbook, sheet_name='Batch_1')
                self.assertTrue(ranked['A_score'].is_monotonic_decreasing)
                np.testing.assert_allclose(
                    ranked['A_score'],
                    ranked['disagreement'] * ranked['L2'],
                )

    def test_extra_dataset_with_labels_runs_through_cv(self):
        features = np.column_stack([
            np.linspace(0.3, 1.5, 10),
            np.linspace(3000, 6000, 10),
            np.linspace(10, 40, 10),
            np.linspace(10, 60, 10),
            np.linspace(90, 150, 10),
        ])
        labels = np.column_stack([
            np.linspace(1.0, 1.2, 10),
            np.linspace(20.0, 25.0, 10),
            np.linspace(70.0, 85.0, 10),
        ])
        fl = Features_labels(
            features,
            labels,
            features_c_names=FEATURE_NAMES,
            labels_names=LABEL_NAMES,
        )
        score, results = run_kf(
            model_mode='rf',
            fl=fl,
            fl_store=fl.create_kf(2, shuffle=False),
            hparams={'n_estimators': 3, 'random_state': 1, 'n_jobs': 1},
            scoring='mre',
            other_fl_dict={'test': fl},
        )
        self.assertTrue(np.isfinite(score))
        self.assertEqual(results['test']['df'].shape[1], 11)

    def test_prespecified_reference_uses_its_fold_models(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            load_dir = Path(temp_dir)
            models_dir = load_dir / 'models'
            models_dir.mkdir()
            for name in ('mre_gpr_run1_1.pkl', 'mre_gpr_run1_2.pkl',
                         'mre_gpr_run1_full.pkl', 'mre_gpr_run2_1.pkl'):
                (models_dir / name).touch()
            files = _model_files_for_selected_run(f'{load_dir}_run1', [str(load_dir)])
            self.assertEqual([Path(path).name for path in files],
                             ['mre_gpr_run1_1.pkl', 'mre_gpr_run1_2.pkl'])

    def test_model_loader_preserves_failure_context(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_file = Path(temp_dir) / 'broken.pkl'
            model_file.write_bytes(b'not a model')
            with self.assertRaises(RuntimeError) as context:
                _load_saved_model(str(model_file))
            self.assertIsNotNone(context.exception.__cause__)

    def test_model_data_manifest_detects_wrong_workbook(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            models_dir = root / 'models'
            models_dir.mkdir()
            joblib.dump({'model': 1}, models_dir / 'model.pkl')
            data_file = root / 'train.xlsx'
            other_file = root / 'other.xlsx'
            data_file.write_bytes(b'training workbook')
            other_file.write_bytes(b'different workbook')
            fl = SimpleNamespace(
                count=2,
                features_c_names=FEATURE_NAMES,
                labels_names=LABEL_NAMES,
            )
            write_model_data_manifest(str(models_dir), str(data_file), fl)
            manifest = validate_model_data_binding(str(models_dir), str(data_file))
            self.assertEqual(manifest['n_samples'], 2)
            with self.assertRaisesRegex(RuntimeError, 'different processed workbook'):
                validate_model_data_binding(str(models_dir), str(other_file))

    def test_ga_reports_legacy_pooled_oof_mre(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            load_dir = root / 'hparam'
            data_store_dir = load_dir / 'data_store'
            models_dir = load_dir / 'models'
            data_store_dir.mkdir(parents=True)
            models_dir.mkdir()

            labels = np.array([
                [1.0, 20.0, 80.0], [1.1, 21.0, 81.0],
                [1.2, 22.0, 82.0], [1.3, 23.0, 83.0],
                [1.4, 24.0, 84.0], [1.5, 25.0, 85.0],
                [1.6, 26.0, 86.0], [1.7, 27.0, 87.0],
            ])
            folds = np.array([0, 0, 0, 0, 1, 1, 1, 1])
            records = []
            offsets = [0.00, 0.01, -0.01, 0.03]
            validation_features = np.column_stack([
                np.linspace(0.3, 1.5, len(labels)),
                np.linspace(3000.0, 6000.0, len(labels)),
                np.linspace(10.0, 40.0, len(labels)),
                np.linspace(10.0, 60.0, len(labels)),
                np.linspace(90.0, 150.0, len(labels)),
            ])
            for run_number, offset in enumerate(offsets, start=1):
                prediction = labels * (1.0 + offset)
                val_df = pd.DataFrame(
                    np.hstack((folds.reshape(-1, 1), validation_features, labels, prediction)),
                    columns=['folds'] + list(FEATURE_NAMES) + list(LABEL_NAMES) + ['P_VOC', 'P_JSC', 'P_FF'],
                )
                final_name = f'{load_dir}_run{run_number}_full'
                records.append({
                    'val': {'df': val_df, 'mre': abs(offset)},
                    'info': {
                        'final_model_name': final_name,
                        'model_name': f'{load_dir}_run{run_number}',
                        'model_mode': 'gpr',
                        'data_augmentation': 'uip',
                        'augmentation_numel': 2,
                    },
                })
                for fold_number in range(2):
                    (models_dir / f'mre_gpr_run{run_number}_{fold_number}.pkl').touch()

            with open(data_store_dir / 'data_store_5.pkl', 'wb') as handle:
                pickle.dump(records, handle)

            result_dir = ga_opt(
                [str(load_dir)],
                hparams={
                    'n_selected_models': 3,
                    'n_gen': 2,
                    'n_pop': 8,
                    'random_state': 7,
                },
                results_dir=str(root / 'ga'),
            )
            val_result = pd.read_excel(
                Path(result_dir) / 'ga_results.xlsx',
                sheet_name='val',
            )
            allocation = pd.read_excel(
                Path(result_dir) / 'ga_results.xlsx',
                sheet_name='av',
            )
            self.assertFalse(val_result.empty)
            self.assertIn('mre', val_result.columns)
            self.assertGreater(int(allocation['av'].astype(int).sum()), 0)
            with pd.ExcelFile(Path(result_dir) / 'ga_results.xlsx') as workbook:
                self.assertNotIn('cross_fit_selection', workbook.sheet_names)


if __name__ == '__main__':
    unittest.main()
