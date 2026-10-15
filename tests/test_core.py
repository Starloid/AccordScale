import copy
import json
import unittest
import numpy as np
from accordscale import Client, Schema, aggregate


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.schema = Schema(('value', 'category'), ('numeric', 'one_hot'),
                             ('identity', 'identity'), 'float64')
        self.x = np.array([[0., 0], [2, 1], [4, 0], [6, 1]])
        self.y = np.array([0, 0, 1, 1])

    def fitted(self, name='a', x=None, y=None):
        c = Client(name, self.schema)
        p = c.fit_train(self.x if x is None else x, self.y if y is None else y,
                        ['g0', 'g1', 'g2', 'g3'], feature_names=self.schema.names, role='train')
        return c, p

    def policy(self, profiles, **kw):
        return aggregate(profiles, [p['client_id'] for p in profiles],
                         min_support_rows=kw.pop('min_support_rows', 1),
                         min_support_groups=kw.pop('min_support_groups', 1), **kw)

    def test_all_class_means_not_support_only(self):
        c, p = self.fitted()
        self.assertAlmostEqual(p['gaps'][0], 4 / np.std(self.x[:, 0]))
        self.assertEqual(p['support_rows'], [[1], [2]])
        self.assertEqual(p['support_groups'], [[1], [2]])
        self.assertNotIn('groups', p)
        c.bind(self.policy([p]), expected_clients=['a'])
        z = c.transform(self.x, feature_names=self.schema.names)
        np.testing.assert_array_equal(z[:, 1], self.x[:, 1])
        self.assertNotEqual(z[0, 0], 0)

    def test_gates(self):
        _, a = self.fitted('a')
        _, b = self.fitted('b', y=1-self.y)
        self.assertEqual(self.policy([a, b])['active'], [False])
        self.assertEqual(self.policy([a], min_support_rows=2)['active'], [False])
        self.assertEqual(self.policy([a], min_support_groups=2)['active'], [False])
        self.assertEqual(self.policy([a], min_abs_gap=3)['active'], [False])

    def test_roster_schema_validation(self):
        _, a = self.fitted()
        for ps, ids in [([a, a], ['a']), ([a], ['a', 'b']), ([a], ['b'])]:
            with self.assertRaises(ValueError):
                aggregate(ps, ids)
        b = copy.deepcopy(a)
        b['client_id'] = 'b'
        b['schema']['dtype'] = 'float32'
        b['schema_id'] = Schema.from_dict(b['schema']).id
        with self.assertRaises(ValueError):
            aggregate([a, b], ['a', 'b'])
        b = copy.deepcopy(a)
        b['row_labels'] = self.y.tolist()
        with self.assertRaises(ValueError):
            aggregate([b], ['a'])

    def test_input_validation(self):
        for x, names in [(self.x.astype('float32'), self.schema.names),
                         (self.x, self.schema.names[::-1])]:
            with self.assertRaises(ValueError):
                Client('a', self.schema).fit_train(x, self.y, list('abcd'),
                    feature_names=names, role='train')
        with self.assertRaises(ValueError):
            Client('a', self.schema).fit_train(self.x, self.y, list('abcd'),
                feature_names=self.schema.names, role='test')
        c, _ = self.fitted()
        with self.assertRaises(ValueError):
            c.fit_train(self.x, self.y, list('abcd'), feature_names=self.schema.names, role='train')

    def test_save_restore_and_tamper(self):
        c, p = self.fitted()
        c.bind(self.policy([p]), expected_clients=['a'])
        state = json.loads(json.dumps(c.to_dict(), allow_nan=False))
        restored = Client.from_dict(state)
        np.testing.assert_array_equal(c.transform(self.x, feature_names=self.schema.names),
                                     restored.transform(self.x, feature_names=self.schema.names))
        state['profile']['gaps'][0] += 1
        with self.assertRaises(ValueError):
            Client.from_dict(state)
        state = c.to_dict()
        state['scale'][0] = 0
        with self.assertRaises(ValueError):
            Client.from_dict(state)

    def test_missing_and_prepared_agree(self):
        schema = Schema(('x',), ('numeric',), ('log1p',), 'float64')
        x = np.array([[np.nan], [2.], [4.], [6.]])
        c = Client('a', schema)
        p = c.fit_train(x, self.y, list('abcd'), feature_names=schema.names, role='train')
        prepared = np.log1p(np.nan_to_num(x))
        d = Client('a', schema)
        q = d.fit_prepared_train(prepared, self.y, list('abcd'), np.isnan(x),
                                 feature_names=schema.names, role='train')
        self.assertEqual(p, q)
        pol = self.policy([p])
        c.bind(pol, expected_clients=['a'])
        d.bind(pol, expected_clients=['a'])
        np.testing.assert_array_equal(c.transform(x, feature_names=schema.names),
            d.transform_prepared(prepared, feature_names=schema.names))
        with self.assertRaises(ValueError):
            c.transform(np.array([[-1.]]), feature_names=schema.names)

    def test_arbitrary_dimensions_and_clients(self):
        for count, dim in [(1, 1), (2, 3), (4, 8)]:
            schema = Schema(tuple(f'x{i}' for i in range(dim)), ('numeric',)*dim,
                            ('identity',)*dim, 'float64')
            x = np.tile(np.array([[1.], [2.], [4.], [6.]]), (1, dim))
            clients = [Client(str(i), schema) for i in range(count)]
            profiles = [c.fit_train(x, self.y, list('abcd'), feature_names=schema.names,
                        role='train') for c in clients]
            pol = self.policy(profiles)
            for c in clients:
                c.bind(pol, expected_clients=[v.client_id for v in clients])
                self.assertEqual(c.transform(x, feature_names=schema.names).shape, x.shape)

    def test_bounded_gains_and_inactive_identity(self):
        c, p = self.fitted()
        profiles = [p]
        for i, factor in enumerate([10, 20]):
            q = copy.deepcopy(p)
            q['client_id'] = str(i)
            q['gaps'][0] *= factor
            profiles.append(q)
        pol = self.policy(profiles)
        c.bind(pol, expected_clients=['a', '0', '1'])
        np.testing.assert_array_equal(c.gains, [2, 1])
        pol = self.policy([p], min_support_rows=3)
        c.bind(pol, expected_clients=['a'])
        np.testing.assert_array_equal(c.gains, [1, 1])
        z = c.transform(np.array([[3., 1.]]), feature_names=self.schema.names)
        self.assertEqual(z[0, 0], 0)

    def test_negative_gaps_lower_bound(self):
        c, p = self.fitted(y=1-self.y)
        profiles = [p]
        for i, factor in enumerate([.1, .2]):
            q = copy.deepcopy(p)
            q['client_id'] = str(i)
            q['gaps'][0] *= factor
            profiles.append(q)
        pol = self.policy(profiles)
        self.assertEqual(pol['active'], [True])
        c.bind(pol, expected_clients=['a', '0', '1'])
        np.testing.assert_array_equal(c.gains, [.5, 1])

    def test_categorical_only_identity(self):
        schema = Schema(('category',), ('one_hot',), ('identity',), 'float64')
        x = np.array([[0.], [1.], [0.], [1.]])
        c = Client('a', schema)
        p = c.fit_train(x, self.y, list('abcd'), feature_names=schema.names, role='train')
        c.bind(self.policy([p]), expected_clients=['a'])
        np.testing.assert_array_equal(c.transform(x, feature_names=schema.names), x.astype('float32'))


if __name__ == '__main__':
    unittest.main()
