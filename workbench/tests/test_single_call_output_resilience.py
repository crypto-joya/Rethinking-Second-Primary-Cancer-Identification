import copy
import unittest
from test_versioned_pipelines import single_output, client, case, config, engine


class SingleOutputResilienceTests(unittest.TestCase):
    def test_auxiliary_missing_event_is_preserved_not_invented(self):
        value=single_output();extra=copy.deepcopy(value['events'][0]);extra['tumor_id']='Z9';value['events'].append(extra)
        inference,api=client('TIMELINE',[value]);result=engine.process_case(case(),config('TIMELINE'),inference)
        self.assertEqual(len(api.calls),1)
        self.assertIn('Z9',[e['tumor_id'] for e in result['events']])
        self.assertNotIn('Z9',[t['tumor_id'] for t in result['tumors']])
        self.assertTrue(result['reference_issues']);self.assertTrue(result['review_required'])

    def test_missing_decision_tumor_still_fails(self):
        value=single_output();value['final'].update(is_spc=True,SPC_type=2,second_primary_tumor_id='Z9')
        inference,_=client('TIMELINE',[value])
        with self.assertRaisesRegex(engine.RunError,'invalid_spc_pair'):
            engine.process_case(case(),config('TIMELINE'),inference)

    def test_type_mismatch_preserves_raw_values_and_single_call(self):
        value=single_output();t=copy.deepcopy(value['tumors'][0]);t['tumor_id']='Z2';t['site']='肺';value['tumors'].append(t)
        value['final'].update(is_spc=True,SPC_type=0,second_primary_tumor_id='Z2')
        inference,api=client('TIMELINE',[value]);result=engine.process_case(case(),config('TIMELINE'),inference)
        self.assertTrue(result['final']['is_spc']);self.assertEqual(result['final']['SPC_type'],0)
        self.assertEqual(result['type_validation_status'],'needs_review');self.assertTrue(result['review_required'])
        self.assertEqual(len(api.calls),1)

    def test_missing_relationship_endpoint_is_not_guessed(self):
        value=single_output();value['relations']=[dict(tumor_a='Z1',tumor_b='Z9',relation='independent_primary',
          basis='explicit_documentation',support=[],opposition=[],reason='test',missing_information='')]
        inference,_=client('TIMELINE',[value])
        with self.assertRaisesRegex(engine.RunError,'invalid_relation_pair'):
            engine.process_case(case(),config('TIMELINE'),inference)
