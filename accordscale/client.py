"""Train-only local fitting and label-free application of AccordScale."""
from copy import deepcopy
import numpy as np
from sklearn.preprocessing import StandardScaler
from .profile import Schema, digest, require_keys, validate_profile


class Client:
    def __init__(self, client_id, schema):
        if not isinstance(client_id, str) or not client_id:
            raise ValueError('client_id must be a nonempty string')
        if not isinstance(schema, Schema):
            raise ValueError('schema must be a Schema')
        self.client_id, self.schema = client_id, schema
        self._profile = self._policy = None

    def _prepare(self, values, names):
        x = self.schema.check(values, names, finite=False).astype(np.float64, copy=True)
        mask = np.zeros(x.shape, bool)
        for j in self.schema.numeric:
            mask[:, j] = np.isnan(x[:, j]) | (x[:, j] == 0)
            if self.schema.transforms[j] == 'log1p':
                if (x[:, j] < 0).any():
                    raise ValueError('log1p coordinates must be nonnegative')
                x[:, j] = np.log1p(x[:, j])
            x[np.isnan(x[:, j]), j] = 0
        return x, mask

    def fit_train(self, values, labels, groups, *, feature_names, role):
        """Native numeric values + pre-encoded one-hot coordinates; NaN means missing."""
        x, mask = self._prepare(values, feature_names)
        return self._fit(x, labels, groups, mask, role)

    def fit_prepared_train(self, values, labels, groups, preserve_zero_mask, *, feature_names, role):
        """Explicit adapter for already logged, zero-imputed (NOT standardized) data."""
        x = self.schema.check(values, feature_names).astype(np.float64, copy=True)
        mask = np.asarray(preserve_zero_mask)
        if mask.dtype != bool or mask.shape != x.shape:
            raise ValueError('invalid original zero/missing mask')
        cats = [i for i in range(x.shape[1]) if i not in self.schema.numeric]
        numeric = self.schema.numeric
        if (mask[:, cats].any()
                or (mask[:, numeric] != (x[:, numeric] == 0)).any()):
            raise ValueError('mask contradicts zero-imputed numeric values')
        return self._fit(x, labels, groups, mask, role)

    def _fit(self, x, labels, groups, mask, role):
        if role != 'train' or self._profile is not None:
            raise ValueError('fit exactly once using Local Train only')
        y, group = np.asarray(labels), np.asarray(groups)
        if (y.shape != (len(x),) or group.shape != y.shape or len(x) == 0
                or not np.isin(y, [0, 1]).all() or not (y == 0).any() or not (y == 1).any()):
            raise ValueError('aligned binary labels and both classes are required')
        if group.dtype.kind not in 'USiu' or any(str(g).strip() == '' for g in group):
            raise ValueError('group IDs must be nonempty strings or integers')
        scaler = StandardScaler().fit(x)
        self._mean, self._scale = scaler.mean_, scaler.scale_
        local = self._standardize(x)
        positions = self.schema.numeric
        gaps = local[y == 1][:, positions].mean(0) - local[y == 0][:, positions].mean(0)
        selected = [[(y == label) & ~mask[:, j] for j in positions] for label in (0, 1)]
        self._profile = dict(version=1, client_id=self.client_id,
            schema=self.schema.to_dict(), schema_id=self.schema.id, gaps=gaps.tolist(),
            support_rows=[[int(m.sum()) for m in s] for s in selected],
            support_groups=[[len(np.unique(group[m])) for m in s] for s in selected])
        validate_profile(self._profile)
        return deepcopy(self._profile)

    def _standardize(self, prepared):
        x = np.array(prepared, dtype=np.float64, copy=True)
        # Same subtract-then-divide order as sklearn StandardScaler.
        positions = self.schema.numeric
        x[:, positions] -= self._mean[positions]
        x[:, positions] /= self._scale[positions]
        return x

    def bind(self, policy, *, expected_clients):
        """Bind the trusted server response to this exact local profile and roster."""
        if self._profile is None:
            raise ValueError('fit before binding')
        require_keys(policy, ('version', 'schema', 'schema_id', 'clients', 'profile_hashes',
            'active', 'target', 'min_abs_gap', 'min_support_rows', 'min_support_groups', 'gain_bounds'))
        ids = list(expected_clients)
        if (not ids or len(set(ids)) != len(ids) or self.client_id not in ids
                or policy['clients'] != ids or policy['version'] != 1
                or policy['schema'] != self.schema.to_dict() or policy['schema_id'] != self.schema.id
                or set(policy['profile_hashes']) != set(ids)
                or policy['profile_hashes'][self.client_id] != digest(self._profile)):
            raise ValueError('policy schema, roster or local profile binding mismatch')
        active, target = np.asarray(policy['active']), np.asarray(policy['target'], float)
        bounds = np.asarray(policy['gain_bounds'], float)
        width = len(self.schema.numeric)
        if width == 0 and active.shape == (0,):
            active = active.astype(bool)
        if (active.shape != (width,) or active.dtype != bool or target.shape != (width,)
                or not np.isfinite(target).all() or bounds.shape != (2,)
                or not np.isfinite(bounds).all() or not 0 < bounds[0] <= 1 <= bounds[1]):
            raise ValueError('invalid policy arrays')
        gap = policy['min_abs_gap']
        rows, groups = policy['min_support_rows'], policy['min_support_groups']
        if (not np.isfinite(gap) or gap <= 0 or type(rows) is not int or rows < 1
                or type(groups) is not int or groups < 1):
            raise ValueError('invalid policy thresholds')
        g = np.asarray(self._profile['gaps'])
        eligible = ((np.abs(g) >= gap) & (np.abs(target) >= gap) & (g * target > 0)
            & (np.asarray(self._profile['support_rows']) >= rows).all(0)
            & (np.asarray(self._profile['support_groups']) >= groups).all(0))
        if (active & ~eligible).any():
            raise ValueError('server activated a locally ineligible feature')
        gain = np.ones(len(self.schema.names), dtype=float)
        numeric_gain = np.ones(width)
        numeric_gain[active] = np.clip(target[active] / g[active], *bounds)
        gain[self.schema.numeric] = numeric_gain
        self._gain, self._policy = gain, deepcopy(policy)
        return self

    @property
    def gains(self):
        if self._policy is None:
            raise ValueError('bind before requesting gains')
        return self._gain.copy()

    def _apply(self, standardized):
        if self._policy is None:
            raise ValueError('bind before transform')
        # Preserve the paper's cast order: float32 LocalStd before float64 gain.
        local = np.asarray(standardized, dtype=np.float32)
        result = (local.astype(np.float64) * self._gain).astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError('nonfinite transformed values')
        return result

    def transform(self, values, *, feature_names):
        """No labels; do not refit for validation or test inputs."""
        if self._profile is None:
            raise ValueError('fit before transform')
        x, _ = self._prepare(values, feature_names)
        return self._apply(self._standardize(x))

    def transform_prepared(self, values, *, feature_names):
        if self._profile is None:
            raise ValueError('fit before transform')
        x = self.schema.check(values, feature_names)
        return self._apply(self._standardize(x))

    def to_dict(self):
        if self._profile is None:
            raise ValueError('no fitted state')
        return deepcopy(dict(version=1, client_id=self.client_id, schema=self.schema.to_dict(),
            mean=self._mean.tolist(), scale=self._scale.tolist(),
            profile=self._profile, policy=self._policy))

    @classmethod
    def from_dict(cls, state):
        require_keys(state, ('version', 'client_id', 'schema', 'mean', 'scale', 'profile', 'policy'))
        obj = cls(state['client_id'], Schema.from_dict(state['schema']))
        if (state['version'] != 1 or validate_profile(state['profile']) != obj.schema
                or state['profile']['client_id'] != obj.client_id):
            raise ValueError('invalid saved identity')
        obj._mean, obj._scale = np.asarray(state['mean'], float), np.asarray(state['scale'], float)
        if (obj._mean.shape != (len(obj.schema.names),) or obj._scale.shape != obj._mean.shape
                or not np.isfinite(obj._mean).all() or not np.isfinite(obj._scale).all()
                or (obj._scale <= 0).any()):
            raise ValueError('invalid saved standardization state')
        obj._profile = deepcopy(state['profile'])
        if state['policy'] is not None:
            obj.bind(state['policy'], expected_clients=state['policy']['clients'])
        return obj
