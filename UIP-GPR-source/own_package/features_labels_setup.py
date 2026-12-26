import numpy as np
import numpy.random as rng
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import KFold
from own_package.data_augmentation import produce_smote, produce_invariant


def _build_scale_mask(features_dim, norm_mask=None):
    """Return a boolean mask where True means the column will be min-max scaled."""
    if features_dim == 5:
        # After removing solvent X2, all remaining 5 features are numeric and should be scaled.
        return np.ones(features_dim, dtype=bool)

    if norm_mask is not None:
        mask = np.ones(features_dim, dtype=bool)
        valid_idx = [idx for idx in np.asarray(norm_mask, dtype=int).tolist() if 0 <= idx < features_dim]
        if len(valid_idx) > 0:
            mask[np.asarray(valid_idx, dtype=int)] = False
        return mask

    if features_dim == 7:
        return np.array([
            True,
            False,
            False,
            True,
            True,
            True,
            True,
        ], dtype=bool)

    return np.ones(features_dim, dtype=bool)


def build_global_feature_scaler(features_dim, norm_mask=None):
    """Build a fixed global scaler so all rounds share the same geometry."""
    scale_mask = _build_scale_mask(features_dim, norm_mask)

    if features_dim == 5:
        feature_min = np.array([0.3, 3000.0, 10.0, 10.0, 90.0], dtype=float)
        feature_max = np.array([1.5, 6000.0, 40.0, 60.0, 150.0], dtype=float)
    elif features_dim == 7:
        feature_min = np.array([0.3, 0.0, 0.0, 3000.0, 10.0, 10.0, 90.0], dtype=float)
        feature_max = np.array([1.5, 1.0, 1.0, 6000.0, 40.0, 60.0, 150.0], dtype=float)
    else:
        raise ValueError(f"No fixed global scaler configured for features_dim={features_dim}")

    scaler = MinMaxScaler()
    scaler.fit(np.vstack([feature_min[scale_mask], feature_max[scale_mask]]))
    return scaler


class Shortcut_fl:
    def __init__(self, features_c, labels, scaler, feature_names, label_names, norm_mask=None):
        self.features_c_names = feature_names
        self.features_c = features_c
        self.features_c_dim = features_c.shape[1]
        self.count = features_c.shape[0]
        self.norm_mask = norm_mask
        self.scale_mask = _build_scale_mask(self.features_c_dim, norm_mask)

        if features_c[:, self.scale_mask].shape[1] == 0:
            self.scaler = 0
            self.features_c_norm = features_c
        else:
            if scaler is None:
                self.scaler = MinMaxScaler()
                self.scaler.fit(features_c[:, self.scale_mask])
            else:
                self.scaler = scaler
            features_c_norm = self.scaler.transform(features_c[:, self.scale_mask])
            self.features_c_norm = np.copy(features_c)
            self.features_c_norm[:, self.scale_mask] = features_c_norm

        self.labels = labels
        self.labels_names = label_names


def load_testset_to_fl(testset_excel_file, norm_mask=None, scaler=None, train_feature_names=None, train_label_names=None):
    df = pd.read_excel(testset_excel_file, engine='openpyxl')

    if train_feature_names is None:
        feature_cols = ['X1', 'X2', 'X3', 'X4', 'X5']
    else:
        feature_cols = list(train_feature_names)

    missing_features = [column for column in feature_cols if column not in df.columns]
    if missing_features:
        raise KeyError(
            f'Missing feature columns in test file: {missing_features}. '
            f'Available columns: {list(df.columns)}'
        )

    label_names = [] if train_label_names is None else list(train_label_names)
    present_labels = [column for column in label_names if column in df.columns]
    if present_labels and len(present_labels) != len(label_names):
        missing_labels = [column for column in label_names if column not in df.columns]
        raise KeyError(
            f'Test file contains only part of the expected label schema; missing {missing_labels}. '
            f'Available columns: {list(df.columns)}'
        )

    required_cols = feature_cols + present_labels
    if len(required_cols) > 0:
        df[required_cols] = df[required_cols].apply(pd.to_numeric, errors='coerce')

    df_features = df.reindex(columns=feature_cols)

    if len(label_names) > 0 and len(present_labels) == len(label_names):
        df_labels = df.reindex(columns=label_names)
        combined = pd.concat([df_features, df_labels], axis=1)
        combined = combined.dropna(axis=0, how='any').reset_index(drop=True)
        df_features = combined[feature_cols]
        df_labels = combined[label_names]
        labels = df_labels.values.astype(float)
    else:
        df_features = df_features.dropna(axis=0, how='any').reset_index(drop=True)
        labels = np.zeros((df_features.shape[0], len(label_names)))

    features = df_features.values.astype(float)

    return Shortcut_fl(
        features_c=features,
        labels=labels,
        scaler=scaler,
        feature_names=np.asarray(feature_cols),
        label_names=np.asarray(label_names),
        norm_mask=norm_mask,
    )


def load_data_to_fl(data_loader_excel_file, normalise_labels, scaler=None, norm_mask=None):
    xls = pd.ExcelFile(data_loader_excel_file, engine='openpyxl')

    df_features = pd.read_excel(xls, sheet_name='features', engine='openpyxl')
    df_labels = pd.read_excel(xls, sheet_name='cutoff', engine='openpyxl')

    feature_names = ['X1', 'X2', 'X3', 'X4', 'X5']
    label_names = ['VOC', 'JSC', 'FF']

    missing_features = [c for c in feature_names if c not in df_features.columns]
    missing_labels = [c for c in label_names if c not in df_labels.columns]
    if missing_features:
        raise KeyError(f'Missing feature columns in processed file: {missing_features}')
    if missing_labels:
        raise KeyError(f'Missing label columns in processed file: {missing_labels}')

    df_features = df_features[feature_names].apply(pd.to_numeric, errors='coerce')
    df_labels = df_labels[label_names].apply(pd.to_numeric, errors='coerce')

    combined = pd.concat([df_features, df_labels], axis=1)
    bad_rows = combined[combined.isna().any(axis=1)]
    if len(bad_rows) > 0:
        print('>>> dropping invalid processed rows:')
        print(bad_rows)
    combined = combined.dropna(axis=0, how='any').reset_index(drop=True)

    features_c = combined[feature_names].values.astype(float)
    labels = combined[label_names].values.astype(float)
    features_c_names = np.asarray(feature_names)
    labels_names = np.asarray(label_names)
    print("features shape =", features_c.shape)
    print("labels shape =", labels.shape)

    fl = Features_labels(
        features_c, labels,
        features_c_names=features_c_names,
        labels_names=labels_names,
        scaler=scaler,
        norm_mask=norm_mask,
        normalise_labels=normalise_labels,
    )
    return fl


class Features_labels:
    def __init__(self, features_c, labels, features_c_names=None, labels_names=None, scaler=None,
                 norm_mask=None, normalise_labels=False, labels_scaler=None, idx=None):
        """
        Creates fl class with a lot useful attributes
        :param features_c: Continuous features. Np array, no. of examples x continous features
        :param labels: Labels as np array, no. of examples x dim
        :param scaler: Scaler to transform features c. If given, use given MinMax scaler from sklearn,
        else create scaler based on given features c.
        """
        # Setting up features
        self.count = features_c.shape[0]
        # idx is for when doing k-fold cross validation, to keep track of which examples are in the val. set
        if isinstance(idx, np.ndarray):
            self.idx = idx
        else:
            self.idx = np.arange(self.count)
        self.features_c = np.copy(features_c)
        self.features_c_dim = features_c.shape[1]
        self.features_c_names = features_c_names

        self.norm_mask = norm_mask
        self.scale_mask = _build_scale_mask(self.features_c_dim, norm_mask)

        if not np.any(self.scale_mask):
            self.scaler = None
            self.features_c_norm = np.copy(features_c)
        else:
            if scaler is None:
                try:
                    self.scaler = build_global_feature_scaler(self.features_c_dim, norm_mask)
                except ValueError:
                    self.scaler = MinMaxScaler()
                    self.scaler.fit(features_c[:, self.scale_mask])
            else:
                self.scaler = scaler

            self.features_c_norm = np.copy(features_c)
            self.features_c_norm[:, self.scale_mask] = self.scaler.transform(features_c[:, self.scale_mask])

        # Setting up labels
        self.labels = labels
        if len(labels.shape) == 2:
            self.labels_dim = labels.shape[1]
        else:
            self.labels_dim = 1
        self.labels_names = labels_names

        if normalise_labels:
            self.normalise_labels = normalise_labels
            if labels_scaler is None:
                self.labels_scaler = MinMaxScaler(feature_range=(0, 1))
                self.labels_scaler.fit(labels)
            else:
                self.labels_scaler = labels_scaler
            self.labels_norm = self.labels_scaler.transform(labels)
        else:
            self.normalise_labels = False
            self.labels_scaler = None
            self.labels_norm = None

    def apply_scaling(self, features_c):
        features_c = np.asarray(features_c, dtype=float)
        if features_c.ndim == 1:
            features_c = features_c.reshape((1, -1))
        if features_c.ndim != 2 or features_c.shape[1] != self.features_c_dim:
            raise ValueError(
                f'Expected 2D features with {self.features_c_dim} columns, got {features_c.shape}'
            )

        features_c_norm = np.copy(features_c)
        if np.any(self.scale_mask):
            features_c_norm[:, self.scale_mask] = self.scaler.transform(features_c[:, self.scale_mask])
        return features_c_norm

    def generate_random_examples(self, numel):
        numel = int(numel)
        if numel < 0:
            raise ValueError(f'numel must be non-negative, got {numel}.')

        gen_features_c_norm_a = np.empty((numel, self.features_c_dim), dtype=float)
        if np.any(self.scale_mask):
            gen_features_c_norm_a[:, self.scale_mask] = rng.random_sample(
                (numel, int(np.sum(self.scale_mask)))
            )
        for column_idx in np.flatnonzero(~self.scale_mask):
            gen_features_c_norm_a[:, column_idx] = rng.choice(
                self.features_c[:, column_idx],
                size=numel,
            )

        gen_features_c_a = np.copy(gen_features_c_norm_a)
        if np.any(self.scale_mask):
            gen_features_c_a[:, self.scale_mask] = self.scaler.inverse_transform(
                gen_features_c_norm_a[:, self.scale_mask]
            )

        # Creating dic for SNN prediction
        gen_dic = dict(
            zip(('gen_features_c_a', 'gen_features_c_norm_a'), (gen_features_c_a, gen_features_c_norm_a)))
        return gen_dic

    def _make_fold_pair(self, xtrain, ytrain, xval, yval, xval_idx):
        """Build a fold without fitting the label scaler on validation labels."""
        train_labels_scaler = None if self.normalise_labels else self.labels_scaler
        train_fl = Features_labels(
            xtrain,
            ytrain,
            scaler=self.scaler,
            normalise_labels=self.normalise_labels,
            labels_scaler=train_labels_scaler,
            labels_names=self.labels_names,
            features_c_names=self.features_c_names,
            norm_mask=self.norm_mask,
        )
        val_fl = Features_labels(
            xval,
            yval,
            idx=xval_idx,
            scaler=self.scaler,
            normalise_labels=self.normalise_labels,
            labels_scaler=train_fl.labels_scaler,
            labels_names=self.labels_names,
            features_c_names=self.features_c_names,
            norm_mask=self.norm_mask,
        )
        return train_fl, val_fl

    def create_kf(self, k_folds, shuffle=True, random_state=None):
        '''
        Almost the same as skf except can work for regression labels and folds are not stratified.
        Create list of tuples containing (fl_train,fl_val) fl objects for k fold cross validation
        :param k_folds: Number of folds
        :return: List of tuples
        '''
        fl_store = []
        # Instantiate the cross validator
        skf = KFold(n_splits=k_folds, shuffle=shuffle, random_state=random_state if shuffle else None)
        # Loop through the indices the split() method returns
        for _, (train_indices, val_indices) in enumerate(skf.split(self.features_c, self.labels)):
            # Generate batches from indices
            xval_idx = self.idx[val_indices]
            xtrain, xval = self.features_c[train_indices], self.features_c[val_indices]
            ytrain, yval = self.labels[train_indices], self.labels[val_indices]
            fl_store.append(self._make_fold_pair(xtrain, ytrain, xval, yval, xval_idx))
        return fl_store

    def fold_smote_kf_augment(self, numel, k_folds, shuffle=True, random_state=None):
        """
        Same as kf above. But appends all smote data to each fold's training examples. Validation examples no change.
        :param smote_excel:
        :param k_folds:
        :param shuffle:
        :return:
        """
        fl_store = []
        # Instantiate the cross validator
        skf = KFold(
            n_splits=k_folds,
            shuffle=shuffle,
            random_state=random_state if shuffle else None,
        )
        # Loop through the indices the split() method returns
        for fold_idx, (train_indices, val_indices) in enumerate(skf.split(self.features_c, self.labels)):
            # Generate batches from indices
            xval_idx = self.idx[val_indices]
            smote_features, smote_labels = produce_smote(self.features_c[train_indices],
                                                         self.labels[train_indices], numel=numel,
                                                         random_state=None if random_state is None else random_state + fold_idx)
            xtrain, xval = np.concatenate((self.features_c[train_indices], smote_features), axis=0), self.features_c[val_indices]
            ytrain, yval = np.concatenate((self.labels[train_indices], smote_labels), axis=0), self.labels[val_indices]
            fl_store.append(self._make_fold_pair(xtrain, ytrain, xval, yval, xval_idx))
        return fl_store

    def fold_invariant_kf_augment(self, numel, k_folds, shuffle=True, random_state=None):
        """
        Same as kf above. But appends invariant-augmented data to each fold's training examples.
        Validation examples no change.
        :param numel:
        :param k_folds:
        :param shuffle:
        :return:
        """
        fl_store = []
        # Instantiate the cross validator
        skf = KFold(
            n_splits=k_folds,
            shuffle=shuffle,
            random_state=random_state if shuffle else None,
        )
        # Loop through the indices the split() method returns
        for fold_idx, (train_indices, val_indices) in enumerate(skf.split(self.features_c, self.labels)):
            # Generate batches from indices
            xval_idx = self.idx[val_indices]
            invariant_features, invariant_labels = produce_invariant(self.features_c[train_indices],
                                                                     self.labels[train_indices], numel=numel,
                                                                     random_state=None if random_state is None else random_state + fold_idx)
            xtrain, xval = np.concatenate((self.features_c[train_indices], invariant_features), axis=0), self.features_c[val_indices]
            ytrain, yval = np.concatenate((self.labels[train_indices], invariant_labels), axis=0), self.labels[val_indices]
            fl_store.append(self._make_fold_pair(xtrain, ytrain, xval, yval, xval_idx))
        return fl_store

    def create_full_augmented(self, method, numel, random_state=None):
        """Return one full-data training object with optional virtual samples."""
        method = str(method).lower()
        if method == 'smote':
            virtual_features, virtual_labels = produce_smote(
                self.features_c,
                self.labels,
                numel=numel,
                random_state=random_state,
            )
        elif method in ('uip', 'invariant'):
            virtual_features, virtual_labels = produce_invariant(
                self.features_c,
                self.labels,
                numel=numel,
                random_state=random_state,
            )
        elif method in ('none', '', 'null'):
            return self
        else:
            raise ValueError(f'Unsupported augmentation method: {method}')

        full_features = np.concatenate((self.features_c, virtual_features), axis=0)
        full_labels = np.concatenate((self.labels, virtual_labels), axis=0)
        return Features_labels(
            full_features,
            full_labels,
            scaler=self.scaler,
            normalise_labels=self.normalise_labels,
            labels_scaler=self.labels_scaler,
            labels_names=self.labels_names,
            features_c_names=self.features_c_names,
            norm_mask=self.norm_mask,
        )
