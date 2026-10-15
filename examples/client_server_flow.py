"""Synthetic example only: no dataset, model, network or federated runtime."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from accordscale import Client, Schema, aggregate


def main():
    schema = Schema(('duration', 'protocol_tcp'), ('numeric', 'one_hot'),
                    ('log1p', 'identity'), 'float64')
    labels = np.repeat([0, 1], 60)
    groups = np.asarray([f'group-{i // 3}' for i in range(120)])
    clients, profiles, inputs = [], [], []
    for i in range(3):
        values = np.column_stack((np.r_[np.linspace(1, 2, 60),
            np.linspace(5 + i, 9 + i, 60)], np.arange(120) % 2)).astype(np.float64)
        client = Client(f'client-{i}', schema)
        profile = client.fit_train(values, labels, groups,
                                   feature_names=schema.names, role='train')
        profiles.append(json.loads(json.dumps(profile, allow_nan=False)))
        clients.append(client)
        inputs.append(values)
    roster = [c.client_id for c in clients]
    policy = aggregate(profiles, roster)
    for client, values in zip(clients, inputs):
        client.bind(json.loads(json.dumps(policy)), expected_clients=roster)
        transformed = client.transform(values, feature_names=schema.names)
        restored = Client.from_dict(json.loads(json.dumps(client.to_dict())))
        np.testing.assert_array_equal(transformed, restored.transform(values, feature_names=schema.names))
        print(client.client_id, 'gains=', client.gains.tolist(), 'shape=', transformed.shape)
    print('active=', policy['active'], 'synthetic example complete')


if __name__ == '__main__':
    main()
