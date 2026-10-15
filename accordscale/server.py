"""Pure server-side aggregation of summaries, without networking."""
import numpy as np
from .profile import digest, validate_profile


def aggregate(profiles, expected_clients, *, min_abs_gap=.1,
              min_support_rows=50, min_support_groups=10, gain_bounds=(.5, 2.)):
    """All declared participants must satisfy support and same-sign gap gates."""
    ids = list(expected_clients)
    if not ids or len(set(ids)) != len(ids) or any(not isinstance(i, str) or not i for i in ids):
        raise ValueError('invalid declared client roster')
    if (not np.isfinite(min_abs_gap) or min_abs_gap <= 0
            or type(min_support_rows) is not int or min_support_rows < 1
            or type(min_support_groups) is not int or min_support_groups < 1):
        raise ValueError('invalid eligibility thresholds')
    bounds = np.asarray(gain_bounds, float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or not 0 < bounds[0] <= 1 <= bounds[1]:
        raise ValueError('invalid gain bounds')
    profiles = list(profiles)
    schemas = [validate_profile(p) for p in profiles]
    received = [p['client_id'] for p in profiles]
    if len(received) != len(ids) or len(set(received)) != len(received) or set(received) != set(ids):
        raise ValueError('missing, duplicate or unexpected client profile')
    if any(s != schemas[0] for s in schemas):
        raise ValueError('profile schema/order/dtype mismatch')
    by_id = {p['client_id']: p for p in profiles}
    ordered = [by_id[i] for i in ids]
    g = np.asarray([p['gaps'] for p in ordered], float)
    n = np.asarray([p['support_rows'] for p in ordered])
    q = np.asarray([p['support_groups'] for p in ordered])
    active = (((g >= min_abs_gap).all(0) | (g <= -min_abs_gap).all(0))
              & (n >= min_support_rows).all((0, 1)) & (q >= min_support_groups).all((0, 1)))
    return dict(version=1, schema=schemas[0].to_dict(), schema_id=schemas[0].id,
                clients=ids, profile_hashes={p['client_id']: digest(p) for p in ordered},
                active=active.tolist(), target=np.median(g, axis=0).tolist(),
                min_abs_gap=float(min_abs_gap), min_support_rows=min_support_rows,
                min_support_groups=min_support_groups, gain_bounds=bounds.tolist())
