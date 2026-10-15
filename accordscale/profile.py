"""Versioned JSON exchange contracts. Never transmit individual training rows."""
from dataclasses import dataclass
import hashlib
import json
import numpy as np


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def require_keys(value, keys):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError('unexpected or missing fields')


@dataclass(frozen=True)
class Schema:
    """Ordered, predeclared Common-FS coordinates; no feature selection here.

    categorical coordinates must already be fixed-vocabulary one-hot columns.
    Numeric inputs are native values (not already log-transformed).
    """
    names: tuple
    kinds: tuple
    transforms: tuple
    dtype: str = 'float32'

    def __post_init__(self):
        for field in ('names', 'kinds', 'transforms'):
            object.__setattr__(self, field, tuple(getattr(self, field)))
        if (not self.names or len(set(self.names)) != len(self.names)
                or any(not isinstance(n, str) or not n for n in self.names)
                or len(self.kinds) != len(self.names) or len(self.transforms) != len(self.names)
                or self.dtype not in ('float32', 'float64')):
            raise ValueError('invalid ordered schema')
        forbidden = {'label', 'client_id', 'dataset_id', 'source_file', 'slice_id',
                     'scenario_id', 'group_id', 'split', 'session_id', 'attack_id',
                     'srcip', 'dstip', 'sport', 'dport', 'ip', 'port'}
        if any(n.lower().split('==')[0] in forbidden for n in self.names):
            raise ValueError('metadata must not be an input feature')
        for kind, transform in zip(self.kinds, self.transforms):
            if kind not in ('numeric', 'one_hot') or transform not in ('identity', 'log1p'):
                raise ValueError('unsupported feature semantics')
            if kind == 'one_hot' and transform != 'identity':
                raise ValueError('categorical values cannot be scaled or logged')

    @property
    def numeric(self):
        return [i for i, kind in enumerate(self.kinds) if kind == 'numeric']

    def to_dict(self):
        return dict(names=list(self.names), kinds=list(self.kinds),
                    transforms=list(self.transforms), dtype=self.dtype)

    @property
    def id(self):
        return digest(self.to_dict())

    @classmethod
    def from_dict(cls, value):
        require_keys(value, ('names', 'kinds', 'transforms', 'dtype'))
        return cls(**value)

    def check(self, values, names, *, finite=True):
        x = np.asarray(values)
        if (tuple(names) != self.names or x.ndim != 2 or x.shape[1] != len(self.names)
                or x.dtype != np.dtype(self.dtype)):
            raise ValueError('feature order, dimension or dtype mismatch')
        if np.isinf(x).any() or (finite and not np.isfinite(x).all()):
            raise ValueError('nonfinite input')
        categorical = [i for i in range(len(self.names)) if i not in self.numeric]
        if categorical and not np.isin(x[:, categorical], [0, 1]).all():
            raise ValueError('one-hot coordinates must be finite binary values')
        return x


PROFILE_KEYS = ('version', 'client_id', 'schema', 'schema_id', 'gaps',
                'support_rows', 'support_groups')


def validate_profile(profile):
    require_keys(profile, PROFILE_KEYS)
    schema = Schema.from_dict(profile['schema'])
    if (profile['version'] != 1 or profile['schema_id'] != schema.id
            or not isinstance(profile['client_id'], str) or not profile['client_id']):
        raise ValueError('invalid profile identity')
    width = len(schema.numeric)
    gaps = np.asarray(profile['gaps'], dtype=float)
    if gaps.shape != (width,) or not np.isfinite(gaps).all():
        raise ValueError('invalid gaps')
    counts = []
    for key in ('support_rows', 'support_groups'):
        raw = np.asarray(profile[key])
        if raw.shape != (2, width) or (width and raw.dtype.kind not in 'iu') or (raw < 0).any():
            raise ValueError('support counts must be nonnegative integers')
        counts.append(raw)
    if (counts[1] > counts[0]).any():
        raise ValueError('support groups exceed rows')
    return schema
