import numpy as np
import inspect
import copy
import hashlib
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF, WhiteKernel
from own_package.settings import load_section


class LabelScaleAwareEstimator:
    """Serializable estimator that returns predictions in the original label scale."""

    def __init__(self, estimator, labels_scaler):
        if labels_scaler is None:
            raise ValueError('labels_scaler is required for a normalized-label model.')
        self.estimator = estimator
        self.labels_scaler = labels_scaler

    def predict(self, features):
        prediction = np.asarray(self.estimator.predict(features), dtype=float)
        if prediction.ndim == 1:
            prediction = prediction.reshape(-1, 1)
        return self.labels_scaler.inverse_transform(prediction)


def create_hparams(
    loss='mre',
    n_estimators=None,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features=1.0,
    bootstrap=True,
    criterion=None,
    random_state=42,
    n_jobs=-1,
    **legacy_kwargs,
):
    """Create a hyperparameter dictionary for the current model pipelines.

    Legacy arguments are accepted so older scripts that still pass unused
    values do not fail at import time.
    """
    hparams = {
        'loss': loss,
        'n_estimators': n_estimators,
        'max_depth': max_depth,
        'min_samples_split': min_samples_split,
        'min_samples_leaf': min_samples_leaf,
        'max_features': max_features,
        'bootstrap': bootstrap,
        'criterion': criterion,
        'random_state': random_state,
        'n_jobs': n_jobs,
    }
    hparams.update(legacy_kwargs)
    return hparams


def _sklearn_version_tuple():
    version_parts = str(sklearn_version).split('.')[:2]
    parsed_parts = []
    for part in version_parts:
        digits = ''.join(ch for ch in part if ch.isdigit())
        parsed_parts.append(int(digits) if digits else 0)
    while len(parsed_parts) < 2:
        parsed_parts.append(0)
    return tuple(parsed_parts)


def _normalise_rf_criterion(criterion):
    if criterion is None:
        return None

    version_tuple = _sklearn_version_tuple()
    if version_tuple >= (1, 0):
        if criterion == 'mse':
            return 'squared_error'
        if criterion == 'mae':
            return 'absolute_error'
    else:
        if criterion == 'squared_error':
            return 'mse'
        if criterion == 'absolute_error':
            return 'mae'
    return criterion


class RandomForestRegressionModel:
    """Project wrapper backed by sklearn RandomForestRegressor."""

    def __init__(
        self,
        fl,
        n_estimators=None,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=1.0,
        bootstrap=True,
        criterion=None,
        random_state=42,
        n_jobs=-1,
        **_,
    ):
        removed_options = {'feature_noise_std', 'label_scale', 'label_noise_fraction'}.intersection(_)
        if removed_options:
            raise ValueError(f'Unsupported RF training options: {sorted(removed_options)}')
        self.labels_dim = fl.labels_dim
        self.labels_scaler = getattr(fl, 'labels_scaler', None)
        self.normalise_labels = getattr(fl, 'normalise_labels', False)
        self.params = {
            'n_estimators': n_estimators,
            'max_depth': max_depth,
            'min_samples_split': min_samples_split,
            'min_samples_leaf': min_samples_leaf,
            'max_features': max_features,
            'bootstrap': bootstrap,
            'criterion': _normalise_rf_criterion(criterion),
            'random_state': random_state,
            'n_jobs': n_jobs,
        }
        self.model = self._build_model(self.params)

    @staticmethod
    def _build_model(params):
        supported_params = inspect.signature(RandomForestRegressor).parameters
        model_params = {
            key: value
            for key, value in params.items()
            if key in supported_params and value is not None
        }
        return RandomForestRegressor(**model_params)

    def train_model(self, fl, *args, **kwargs):
        training_features = fl.features_c_norm
        training_labels = fl.labels_norm if self.normalise_labels else fl.labels
        self.model.fit(np.asarray(training_features, dtype=float), np.asarray(training_labels, dtype=float))
        return self

    def predict(self, eval_fl):
        if hasattr(eval_fl, 'features_c_norm'):
            features = eval_fl.features_c_norm
        else:
            features = eval_fl
        y_pred = self.model.predict(features)
        y_pred = np.asarray(y_pred, dtype=float)
        if y_pred.ndim == 1:
            y_pred = y_pred.reshape(-1, 1)
        return y_pred

    def serializable_model(self):
        if self.normalise_labels:
            return LabelScaleAwareEstimator(self.model, self.labels_scaler)
        return self.model


class CompactGPRMean:
    """保存精确 GPR 后验均值，省去仅用于不确定度计算的大型矩阵。"""

    def __init__(self, fitted_gp):
        self.kernel_ = copy.deepcopy(fitted_gp.kernel_)
        self.X_train_ = np.array(fitted_gp.X_train_, copy=True)
        self.alpha_ = np.array(fitted_gp.alpha_, copy=True)
        self.y_mean_ = np.array(fitted_gp._y_train_mean, copy=True)
        self.y_std_ = np.array(fitted_gp._y_train_std, copy=True)
        self.n_features_in_ = self.X_train_.shape[1]

    def predict(self, features, verbose=0, return_std=False, return_cov=False):
        if return_std or return_cov:
            raise ValueError('精简模型仅保存后验均值，不提供不确定度。')
        features = np.asarray(features, dtype=float)
        if features.ndim != 2 or features.shape[1] != self.n_features_in_:
            raise ValueError('输入列数必须与训练特征一致，并使用训练时的特征归一化。')
        mean = self.kernel_(features, self.X_train_).dot(self.alpha_)
        return mean * self.y_std_ + self.y_mean_


class PCEConsistentGPRMean:
    """学习 VOC、JSC、真实 PCE，再由物理恒等式给出 FF 点预测。"""

    def __init__(self, fitted_models):
        if len(fitted_models) != 3:
            raise ValueError('物理一致模式需要 VOC、JSC、PCE 三个 GPR。')
        self.components_ = [model if isinstance(model, CompactGPRMean) else CompactGPRMean(model)
                            for model in fitted_models]

    def predict(self, features, verbose=0):
        values = np.column_stack([model.predict(features) for model in self.components_])
        values[:, 2] = values[:, 2] * 100.0 / (values[:, 0] * values[:, 1])
        return values


class PCEFusionGPRMean:
    """三标签 GPR 与真实效率 GPR 按训练噪声权重实施物理一致融合。"""

    def __init__(self, base_model, pce_model, noise_variance):
        self.components_ = [model if isinstance(model, CompactGPRMean) else CompactGPRMean(model)
                            for model in (base_model, pce_model)]
        self.noise_variance_ = np.maximum(np.asarray(noise_variance, dtype=float), 1e-12)
        if self.noise_variance_.shape != (3,) or not np.isfinite(self.noise_variance_).all():
            raise ValueError('噪声方差必须对应 VOC、JSC、FF 三列。')

    def predict(self, features, verbose=0):
        labels = self.components_[0].predict(features)
        pce = self.components_[1].predict(features)
        # 融合目标由效率 GPR 学习真实数据得到，不接收反向搜索的效率阈值。
        delta = np.log(pce * 100.0 / np.prod(labels, axis=1))
        relative_variance = self.noise_variance_[None, :] / labels ** 2
        weights = relative_variance / np.sum(relative_variance, axis=1, keepdims=True)
        return labels * np.exp(weights * delta[:, None])


class GaussianProcessRegressionModel:
    """默认共享核预测三标签；可选模式融合三标签 GPR 与真实效率 GPR。"""

    def __init__(self, fl, kernel_family=None, virtual_alpha=None,
                 random_state=None, n_restarts_optimizer=0,
                 real_training_count=None, kernel_cache=None,
                 pce_consistent=False, pce_fusion=False, **_):
        self.kernel_settings = load_section('gpr')
        if kernel_family is None:
            kernel_family = self.kernel_settings['kernel_families'][0]
        if virtual_alpha is None:
            virtual_alpha = self.kernel_settings['virtual_alphas'][0]
        if kernel_family not in ('matern15', 'matern25', 'rbf'):
            raise ValueError('不支持的 GPR 核：{}'.format(kernel_family))
        if not np.isfinite(virtual_alpha) or virtual_alpha < 0:
            raise ValueError('virtual_alpha 必须是非负有限数值。')
        self.kernel_family = kernel_family
        self.virtual_alpha = float(virtual_alpha)
        self.random_state = random_state
        self.n_restarts_optimizer = n_restarts_optimizer
        self.real_alpha = float(self.kernel_settings['real_alpha'])
        self.real_training_count = fl.count if real_training_count is None else int(real_training_count)
        self.kernel_cache = {} if kernel_cache is None else kernel_cache
        self.labels_scaler = getattr(fl, 'labels_scaler', None)
        self.normalise_labels = getattr(fl, 'normalise_labels', False)
        self.pce_fusion = bool(pce_fusion)
        self.pce_consistent = bool(pce_consistent or pce_fusion)
        self.model = None

    def _initial_kernel(self, features_dim):
        settings = self.kernel_settings
        length_scale = np.full(features_dim, settings['length_scale'])
        length_bounds = tuple(settings['length_scale_bounds'])
        if self.kernel_family == 'rbf':
            smooth = RBF(length_scale, length_bounds)
        else:
            smooth = Matern(length_scale, length_bounds,
                            nu=1.5 if self.kernel_family == 'matern15' else 2.5)
        scale = ConstantKernel(settings['constant_value'], tuple(settings['constant_value_bounds']))
        noise = WhiteKernel(settings['noise_level'], tuple(settings['noise_level_bounds']))
        return scale * smooth + noise

    def train_model(self, fl, *args, **kwargs):
        features = np.asarray(fl.features_c_norm, dtype=float)
        labels = np.asarray(fl.labels_norm if self.normalise_labels else fl.labels, dtype=float)
        n_real = self.real_training_count
        if n_real < 1 or n_real > len(features):
            raise ValueError('真实训练样本数必须介于 1 和训练总样本数之间。')
        if self.pce_fusion:
            return self._train_pce_fusion(fl, features, n_real)
        if self.pce_consistent:
            return self._train_pce_consistent(fl, features, n_real)
        # 原增强函数把真实样本放在前面；核拟合只使用这些样本，排除验证折和虚拟标签。
        real_x, real_y = features[:n_real], labels[:n_real]
        digest = hashlib.sha256(real_x.tobytes() + real_y.tobytes()).hexdigest()
        cache_key = (self.kernel_family, self.random_state, self.n_restarts_optimizer,
                     real_x.shape, real_y.shape, digest)
        if cache_key not in self.kernel_cache:
            real_gp = GaussianProcessRegressor(
                kernel=self._initial_kernel(features.shape[1]), normalize_y=True,
                alpha=self.real_alpha, n_restarts_optimizer=self.n_restarts_optimizer,
                random_state=self.random_state,
            ).fit(real_x, real_y)
            self.kernel_cache[cache_key] = copy.deepcopy(real_gp.kernel_)
        # 增强后冻结真实折拟合的核；虚拟样本的 alpha 与已验证的 GPR 候选配置一致。
        alpha = np.r_[np.full(n_real, self.real_alpha),
                      np.full(len(features) - n_real, self.virtual_alpha)]
        self.model = GaussianProcessRegressor(
            kernel=self.kernel_cache[cache_key], normalize_y=True,
            optimizer=None, alpha=alpha,
        ).fit(features, labels)
        return self

    def _train_pce_consistent(self, fl, features, n_real):
        # 效率标签来自原始实验三标签的乘积，不使用反向搜索希望达到的效率。
        original = np.asarray(fl.labels, dtype=float)
        if original.ndim != 2 or original.shape[1] != 3:
            raise ValueError('物理一致模式要求原始 VOC、JSC、FF 三列标签。')
        targets = original.copy()
        targets[:, 2] = np.prod(original, axis=1) / 100.0
        alpha = np.r_[np.full(n_real, self.real_alpha),
                      np.full(len(features) - n_real, self.virtual_alpha)]
        fitted = []
        for column in range(3):
            real_x, real_y = features[:n_real], targets[:n_real, column]
            digest = hashlib.sha256(real_x.tobytes() + real_y.tobytes()).hexdigest()
            key = ('pce_consistent', self.kernel_family, column, self.random_state,
                   self.n_restarts_optimizer, real_x.shape, digest)
            if key not in self.kernel_cache:
                gp = GaussianProcessRegressor(
                    kernel=self._initial_kernel(features.shape[1]), normalize_y=True,
                    alpha=self.real_alpha, n_restarts_optimizer=self.n_restarts_optimizer,
                    random_state=self.random_state,
                ).fit(real_x, real_y)
                self.kernel_cache[key] = copy.deepcopy(gp.kernel_)
            fitted.append(GaussianProcessRegressor(
                kernel=self.kernel_cache[key], normalize_y=True, optimizer=None, alpha=alpha,
            ).fit(features, targets[:, column]))
        self.model = PCEConsistentGPRMean(fitted)
        return self

    def _train_pce_fusion(self, fl, features, n_real):
        original = np.asarray(fl.labels, dtype=float)
        if original.ndim != 2 or original.shape[1] != 3:
            raise ValueError('效率融合模式要求原始 VOC、JSC、FF 三列标签。')
        pce = np.prod(original, axis=1) / 100.0
        alpha = np.r_[np.full(n_real, self.real_alpha),
                      np.full(len(features) - n_real, self.virtual_alpha)]
        fitted, noise_variance = [], None
        for role, target in (('components', original), ('pce', pce)):
            real_x, real_y = features[:n_real], target[:n_real]
            digest = hashlib.sha256(real_x.tobytes() + real_y.tobytes()).hexdigest()
            key = ('pce_fusion', role, self.kernel_family, self.random_state,
                   self.n_restarts_optimizer, real_x.shape, real_y.shape, digest)
            if key not in self.kernel_cache:
                gp = GaussianProcessRegressor(
                    kernel=self._initial_kernel(features.shape[1]), normalize_y=True,
                    alpha=self.real_alpha, n_restarts_optimizer=self.n_restarts_optimizer,
                    random_state=self.random_state,
                ).fit(real_x, real_y)
                self.kernel_cache[key] = copy.deepcopy(gp.kernel_)
            if role == 'components':
                # 权重仅使用真实训练折估计的观测噪声，验证折和测试标签均不参与。
                noise_variance = (float(self.kernel_cache[key].k2.noise_level)
                                  * np.var(original[:n_real], axis=0))
            fitted.append(GaussianProcessRegressor(
                kernel=self.kernel_cache[key], normalize_y=True, optimizer=None, alpha=alpha,
            ).fit(features, target))
        self.model = PCEFusionGPRMean(fitted[0], fitted[1], noise_variance)
        return self

    def predict(self, eval_fl):
        features = getattr(eval_fl, 'features_c_norm', eval_fl)
        prediction = np.asarray(self.model.predict(features), dtype=float)
        if self.pce_consistent and self.normalise_labels:
            prediction = self.labels_scaler.transform(prediction)
        return prediction.reshape(-1, 1) if prediction.ndim == 1 else prediction

    def serializable_model(self):
        if self.pce_consistent:
            return self.model
        compact = CompactGPRMean(self.model)
        if self.normalise_labels:
            return LabelScaleAwareEstimator(compact, self.labels_scaler)
        return compact
