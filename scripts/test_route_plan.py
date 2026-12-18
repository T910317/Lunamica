"""In-memory routing changes must be exact, reversible, and explicit."""
import copy
import unittest

if __package__:
    from .route_plan import Destination, Target, stage
else:
    from route_plan import Destination, Target, stage


class Plan(unittest.TestCase):
    def setUp(self):
        self.old = 'http://127.0.0.1:31121/v1'
        self.dst = Destination('lmc-test', 'test/model', 'http://127.0.0.1:31211/v1', 196608)
        row = dict(provider='original', model='selected')
        self.channel = ('platforms', 'a2a', 'channel_overrides', 'pair-one')
        self.profile = {
            'model': dict(provider='original', default='selected', context_length=524288,
                          base_url=self.old),
            'providers': {'original': dict(base_url=self.old, model='other',
                                           models={'other': {}, 'selected': {}})},
            'auxiliary': {'compression': dict(row, timeout=180, base_url=self.old),
                          'title_generation': dict(row, model='selected-extra', timeout=30)},
            'platforms': {'a2a': {'channel_overrides': {'pair-one': row, 'keep': row}}},
            'fallback_providers': [dict(row, provider='elsewhere'), row],
        }
        self.items = [Target(path, 'original', 'selected', self.old) for path in
                      [('model',), ('auxiliary', 'compression'), self.channel, ('fallback_providers', 1)]]

    def test_changes_only_selected_paths_including_shared_objects(self):
        original = copy.deepcopy(self.profile)
        edit = stage(self.profile, self.items, self.dst)
        new = edit.candidate()
        self.assertEqual(self.profile, original)
        self.assertEqual(new['model']['context_length'], 196608)
        self.assertEqual(new['model']['default'], self.dst.model)
        self.assertEqual(new['auxiliary']['compression']['timeout'], 180)
        self.assertEqual(new['auxiliary']['compression']['base_url'], self.dst.url)
        self.assertEqual(new['auxiliary']['title_generation'], original['auxiliary']['title_generation'])
        self.assertEqual(new['providers']['original'], original['providers']['original'])
        self.assertEqual(new['providers'][self.dst.provider]['models'][self.dst.model]['context_length'], 196608)
        channels = new['platforms']['a2a']['channel_overrides']
        self.assertEqual(channels['keep']['provider'], 'original')
        self.assertEqual(channels['pair-one'], dict(model=self.dst.model, provider=self.dst.provider))
        self.assertEqual(new['fallback_providers'][1], channels['pair-one'])
        self.assertEqual(new['fallback_providers'][0], original['fallback_providers'][0])
        self.assertEqual(edit.restore(new), original)
        self.assertEqual(edit.restore(original), original)
        self.assertEqual(new['model']['base_url'], self.dst.url)
        self.assertNotIn('base_url', edit.restore(new)['fallback_providers'][1])

    def test_mismatch_or_collision_aborts_whole_change(self):
        for mutate in (
            lambda d: d['providers'].update({'lmc-test': {}}),
            lambda d: d['providers'].update({'LMC-TEST': {}}),
            lambda d: d['providers']['original'].update(base_url='http://elsewhere'),
            lambda d: d['model'].update(base_url='http://elsewhere'),
            lambda d: d['model'].update(default='selected-extra'),
            lambda d: d['model'].update(api_key='placeholder'),
            lambda d: d['model'].update(api_mode='other'),
            lambda d: d['fallback_providers'].reverse(),
        ):
            obj = copy.deepcopy(self.profile)
            mutate(obj)
            snap = copy.deepcopy(obj)
            with self.assertRaises(ValueError):
                stage(obj, self.items, self.dst)
            self.assertEqual(obj, snap)

    def test_fail_closed_on_drift_before_restore(self):
        edit = stage(self.profile, self.items, self.dst)
        new = edit.candidate()
        new['other_setting'] = True
        with self.assertRaises(ValueError):
            edit.restore(new)
        self.assertNotIn('other_setting', edit.candidate())

    def test_duplicate_negative_index_and_unauthorized_target(self):
        for path in [('fallback_providers', -1), ('providers', 'original'),
                     ('model',), ('fallback_providers', True), ('auxiliary', 'vision')]:
            with self.assertRaises(ValueError):
                stage(self.profile, self.items + [Target(path, 'original', 'selected', self.old)], self.dst)

    def test_unknown_references_and_ambiguous_provider_metadata(self):
        for mutate in (
            lambda d: d.update(inactive=dict(provider='custom:lmc-test')),
            lambda d: d['auxiliary']['title_generation'].update(provider='LMC-TEST'),
            lambda d: d['providers']['original'].update(models='selected-extra'),
            lambda d: d['providers'].update(ORIGINAL={}),
            lambda d: d['providers']['original'].update(api_mode='other'),
        ):
            with self.subTest(mutate=mutate):
                obj = copy.deepcopy(self.profile)
                mutate(obj)
                with self.assertRaises(ValueError):
                    stage(obj, self.items, self.dst)

    def test_wrong_port_or_type_only_drift(self):
        with self.assertRaises(ValueError):
            stage(self.profile, self.items, Destination('new-lab', 'm', 'http://host:wrong/v1', 1))
        self.profile['flags'] = [1]
        change = stage(self.profile, self.items, self.dst)
        new = change.candidate()
        new['flags'][0] = True
        with self.assertRaises(ValueError):
            change.restore(new)


if __name__ == '__main__':
    unittest.main()
