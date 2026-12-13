import copy
import unittest
from test_versioned_pipelines import single_output, client, case, config, engine, p
m=p.single


class AliasRecoveryTests(unittest.TestCase):
    def test_explicit_chain_flattened_without_losing_rows_or_clinical_values(self):
        value=single_output();row=value['tumors'][0]
        value['tumors']=[dict(copy.deepcopy(row),tumor_id='Z1',merged_into='Z2'),
                         dict(copy.deepcopy(row),tumor_id='Z2',merged_into='Z3'),
                         dict(copy.deepcopy(row),tumor_id='Z3',merged_into='')]
        value['final']['index_tumor_id']='Z3';before=copy.deepcopy(value)
        out,audit=m.recover_id_collisions(value);out,changes=m.normalize_explicit_aliases(out)
        self.assertEqual([t['merged_into'] for t in out['tumors']],['Z3','Z3',''])
        self.assertEqual(out['final'],value['final']);self.assertEqual(value,before)
        self.assertTrue(changes)
        inference,api=client('TIMELINE',[value]);result=engine.process_case(case(),config('TIMELINE'),inference)
        self.assertEqual(len(api.calls),1);self.assertEqual(len(result['tumors']),3)

    def test_reflexive_same_lesion_retained_in_audit_only(self):
        value=single_output();rel=dict(tumor_a='Z1',tumor_b='Z1',relation='same_lesion',
           basis='explicit_documentation',support=[],opposition=[],reason='same lesion',missing_information='')
        value['relations']=[rel];before=copy.deepcopy(value)
        log=[];out=m.normalize_ids(value,log)
        self.assertEqual(out['relations'],[]);self.assertEqual(log[0]['original_relation'],rel)
        self.assertEqual(value,before);self.assertEqual(out['final'],value['final'])

    def test_other_self_relations_are_not_treated_as_noops(self):
        value=single_output();value['relations']=[dict(tumor_a='Z1',tumor_b='Z1',relation='independent_primary',
           basis='model_inference',support=[],opposition=[],reason='bad relation',missing_information='')]
        inference,_=client('TIMELINE',[value])
        with self.assertRaisesRegex(engine.RunError,'invalid_relation_pair'):
            engine.process_case(case(),config('TIMELINE'),inference)

    def test_missing_targets_and_cycles_fail_without_mutating_input(self):
        for cycle in [False,True]:
            value=single_output();row=value['tumors'][0]
            row['merged_into']='Z2'
            if cycle:value['tumors'].append(dict(copy.deepcopy(row),tumor_id='Z2',merged_into='Z1'))
            before=copy.deepcopy(value)
            with self.assertRaisesRegex(m.s.TechnicalFailure,'cyclic_tumor_alias|missing_tumor_alias_target'):
                m.normalize_ids(value)
            self.assertEqual(value,before)
