import copy
import unittest
from test_versioned_pipelines import single_output, client, case, config, engine, p
m=p.single


def fixture():
    v=single_output();a=copy.deepcopy(v['tumors'][0]);a.update(tumor_id='Z3',site='胸骨上窝左侧',histology='')
    b=copy.deepcopy(a);b.update(site='食管25cm前壁',histology='高级别上皮内瘤变',evidence=[v['events'][0]['evidence'][0]])
    a['evidence']=[v['events'][1]['evidence'][0]]
    v['tumors'] += [a,b]
    for row in [a,b]:
        event=copy.deepcopy(v['events'][0]);event.update(tumor_id='Z3',site=row['site'],histology=row['histology'],evidence=row['evidence'])
        v['events'].append(event)
    return v


class SingleIdRecoveryTests(unittest.TestCase):
    def test_exact_duplicates_only_are_deduplicated(self):
        v=single_output();v['tumors'].append(copy.deepcopy(v['tumors'][0]));before=copy.deepcopy(v);log=[]
        out=m.normalize_ids(v,log)
        self.assertEqual(len(out['tumors']),1);self.assertEqual(v,before)
        self.assertEqual(log[0]['code'],'identical_tumor_summary_deduplicated')

    def test_different_lesions_and_unique_relation_relinked(self):
        v=fixture();before=copy.deepcopy(v)
        v['relations']=[dict(tumor_a='Z3',tumor_b='Z1',relation='indeterminate',basis='model_inference',
            support=v['tumors'][1]['evidence'],opposition=[],reason='test',missing_information='')]
        out,log=m.recover_id_collisions(v)
        self.assertEqual(len({t['tumor_id'] for t in out['tumors']}),3)
        self.assertNotEqual(out['events'][-1]['tumor_id'],out['events'][-2]['tumor_id'])
        self.assertEqual(out['relations'][0]['tumor_a'],out['tumors'][1]['tumor_id'])
        self.assertEqual(out['final'],v['final']);self.assertEqual(v['tumors'],before['tumors'])

    def test_ambiguous_selected_pair_and_alias_fail_closed(self):
        for mode in ['selected','alias']:
            v=fixture()
            if mode=='selected':v['final']['index_tumor_id']='Z3'
            else:v['tumors'][0]['merged_into']='Z3'
            before=copy.deepcopy(v)
            with self.assertRaisesRegex(m.s.TechnicalFailure,'ambiguous_duplicate'):
                m.recover_id_collisions(v)
            self.assertEqual(v,before)

    def test_unmatched_event_is_not_guessed(self):
        v=fixture();v['events'][-1]['site']='未知部位'
        with self.assertRaisesRegex(m.s.TechnicalFailure,'ambiguous_duplicate_event'):
            m.recover_id_collisions(v)

    def test_unsupported_auxiliary_relation_archived_and_single_call_preserved(self):
        v=fixture();v['relations']=[dict(tumor_a='Z3',tumor_b='Z1',relation='indeterminate',basis='model_inference',support=[],opposition=[],reason='unclear',missing_information='')]
        # Z1 is selected, so even an uncertain relationship cannot be silently detached.
        with self.assertRaisesRegex(m.s.TechnicalFailure,'ambiguous_duplicate_relation'):
            m.recover_id_collisions(v)
        v['relations'][0]['tumor_b']='Z4'
        t=copy.deepcopy(v['tumors'][0]);t['tumor_id']='Z4';v['tumors'].append(t)
        inference,api=client('TIMELINE',[v]);result=engine.process_case(case(),config('TIMELINE'),inference)
        self.assertEqual(len(api.calls),1);self.assertTrue(result['review_required'])
        self.assertEqual(len(result['unresolved_id_relations']),1)
        self.assertEqual(result['unresolved_id_relations'][0],v['relations'][0])
        self.assertEqual(result['relations'],[]);self.assertEqual(result['final'],v['final'])

    def test_supported_but_ambiguous_relation_still_fails(self):
        v=fixture();v['relations']=[dict(tumor_a='Z3',tumor_b='Z9',relation='indeterminate',basis='model_inference',support=[r for t in v['tumors'][1:] for r in t['evidence']],opposition=[],reason='unclear',missing_information='')]
        with self.assertRaisesRegex(m.s.TechnicalFailure,'ambiguous_duplicate_relation'):
            m.recover_id_collisions(v)

    def test_fresh_ids_do_not_collide_with_orphan_event_ids(self):
        v=fixture();extra=copy.deepcopy(v['events'][0]);extra['tumor_id']='Z2';v['events'].append(extra)
        out,log=m.recover_id_collisions(v)
        self.assertNotIn(out['tumors'][-1]['tumor_id'],{'Z1','Z2','Z3'})
