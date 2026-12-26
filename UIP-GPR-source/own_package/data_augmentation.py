import numpy as np

from own_package.settings import load_section


RECIPE_MIN = np.array([0.3, 3000.0, 10.0, 10.0, 90.0], dtype=float)
RECIPE_MAX = np.array([1.5, 6000.0, 40.0, 60.0, 150.0], dtype=float)
RECIPE_SPAN = RECIPE_MAX - RECIPE_MIN


def _validate_regression_augmentation_inputs(features, labels, numel):
    features = np.asarray(features, dtype=float)
    labels = np.asarray(labels, dtype=float)
    numel = int(numel)

    if features.ndim != 2 or labels.ndim != 2:
        raise ValueError(
            f'features and labels must both be 2D, got {features.shape} and {labels.shape}'
        )
    if features.shape[0] != labels.shape[0]:
        raise ValueError(
            f'feature/label row mismatch: {features.shape[0]} vs {labels.shape[0]}'
        )
    if features.shape[0] < 2:
        raise ValueError('Regression augmentation requires at least two real training samples.')
    if numel < 0:
        raise ValueError(f'numel must be non-negative, got {numel}.')
    if not np.isfinite(features).all() or not np.isfinite(labels).all():
        raise ValueError('Regression augmentation cannot use NaN or infinite values.')
    return features, labels, numel


def _clip_five_feature_recipe(feature):
    feature = np.asarray(feature, dtype=float).copy()
    return np.clip(feature, RECIPE_MIN, RECIPE_MAX)


def produce_smote(features, labels, numel, k_neighbors=None, random_state=None):
    """Generate regression-SMOTE samples for the current recipe/label schema.

    For each real training point, one of its nearest neighbours is selected and
    both the five recipe features and the three continuous labels are
    interpolated. Synthetic features stay continuous inside the physical
    bounds and are deliberately not snapped to the active-learning grid.

    ``numel`` is the number of virtual samples generated per real sample, which
    matches the meaning used by ``produce_invariant``. ``random_state`` can be
    set for reproducible model training; active-learning point selection is a
    separate workflow and remains unseeded.
    """
    features, labels, numel = _validate_regression_augmentation_inputs(
        features, labels, numel
    )
    numpy_rng = np.random if random_state is None else np.random.RandomState(random_state)
    if numel == 0:
        return (
            np.empty((0, features.shape[1]), dtype=float),
            np.empty((0, labels.shape[1]), dtype=float),
        )

    settings = load_section('smote')
    if k_neighbors is None:
        k_neighbors = settings['k_neighbors']
    low, high = settings['interpolation_bounds']
    if not 0 <= low <= high <= 1:
        raise ValueError('smote.interpolation_bounds must be ordered within [0, 1].')
    if features.shape[1] == 5:
        distance_span = RECIPE_SPAN
    else:
        distance_span = np.ptp(features, axis=0)
        distance_span = np.where(distance_span == 0.0, 1.0, distance_span)

    features_norm = features / distance_span
    pairwise_distance = np.linalg.norm(
        features_norm[:, None, :] - features_norm[None, :, :],
        axis=2,
    )
    np.fill_diagonal(pairwise_distance, np.inf)
    neighbour_count = min(max(1, int(k_neighbors)), features.shape[0] - 1)
    neighbour_indices = np.argsort(pairwise_distance, axis=1)[:, :neighbour_count]

    synthetic_features = []
    synthetic_labels = []
    for anchor_idx in range(features.shape[0]):
        anchor_feature = features[anchor_idx]
        anchor_label = labels[anchor_idx]
        for _ in range(numel):
            neighbour_idx = int(numpy_rng.choice(neighbour_indices[anchor_idx]))
            neighbour_feature = features[neighbour_idx]
            neighbour_label = labels[neighbour_idx]
            interpolation = float(numpy_rng.uniform(low, high))

            generated_feature = anchor_feature + interpolation * (
                neighbour_feature - anchor_feature
            )
            if features.shape[1] == 5:
                generated_feature = _clip_five_feature_recipe(generated_feature)

            generated_label = anchor_label + interpolation * (
                neighbour_label - anchor_label
            )
            synthetic_features.append(generated_feature)
            synthetic_labels.append(generated_label)

    return (
        np.asarray(synthetic_features, dtype=float),
        np.asarray(synthetic_labels, dtype=float),
    )


def produce_invariant(features, labels, numel, random_state=None):
    features, labels, numel = _validate_regression_augmentation_inputs(
        features,
        labels,
        numel,
    )
    if numel == 0:
        return (
            np.empty((0, features.shape[1]), dtype=float),
            np.empty((0, labels.shape[1]), dtype=float),
        )
    radius = np.asarray(load_section('uip')['radius'], dtype=float)
    if radius.shape != (features.shape[1],) or not np.isfinite(radius).all() or np.any(radius < 0):
        raise ValueError('uip.radius requires one finite nonnegative value per feature.')
    numpy_rng = np.random if random_state is None else np.random.RandomState(random_state)
    feature_store = []
    label_store = []
    for feature, label in zip(features.tolist(), labels.tolist()):
        for _ in range(numel):
            new_feature = np.asarray(feature) + numpy_rng.uniform(-radius, radius)
            if len(feature) == 5:
                new_feature = np.clip(new_feature, RECIPE_MIN, RECIPE_MAX)
            else:
                new_feature = np.maximum(new_feature, 0)
            feature_store.append(new_feature)
            label_store.append(label)
    return np.array(feature_store), np.array(label_store)
