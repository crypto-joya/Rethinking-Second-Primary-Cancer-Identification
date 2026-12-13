import json
import unittest
from test_versioned_pipelines import single_output, client, case, config, engine, app, p
m=p.single


class SinglePartialOutputTests(unittest.TestCase):
    def test_missing_reason_preserves_verdict_without_inventing_explanation(self):
        value=single_output();value['final']['reason']=''
        inference,api=client('TIMELINE',[value]);result=engine.process_case(case(),config('TIMELINE'),inference)
        self.assertEqual(len(api.calls),1);self.assertEqual(result['final'],value['final'])
        self.assertEqual(result['reason_validation_status'],'missing');self.assertTrue(result['review_required'])

    def test_missing_positive_pair_displays_model_verdict_with_conflict(self):
        value=single_output();value['final'].update(is_spc=True,SPC_type=1,second_primary_tumor_id='',reason='No second primary cancer.')
        inference,api=client('TIMELINE',[value]);result=engine.process_case(case(),config('TIMELINE'),inference)
        self.assertEqual(result['final'],value['final']);self.assertEqual(result['model_final'],value['final'])
        self.assertEqual(result['binary_validation_status'],'needs_review')
        reviewed=app.review_ui_result(dict(result,status='success'))
        self.assertEqual(reviewed['status'],'classification_conflict');self.assertEqual(reviewed['final'],value['final'])
        self.assertTrue(reviewed['review_required'])
        self.assertEqual(len(api.calls),1)

    def test_existing_saved_conflict_gets_model_verdict_on_read(self):
        value=single_output()['final'];value.update(is_spc=True,SPC_type=1,second_primary_tumor_id='',reason='No second primary cancer.')
        saved=dict(binary_validation_status='needs_review',model_final=value,status='classification_conflict')
        reviewed=app.review_ui_result(saved)
        self.assertEqual(reviewed['final'],value)
        self.assertNotIn('final',saved)
        self.assertEqual(app.review_ui_result(reviewed),reviewed)

    def test_empty_negative_second_id_remains_normal_negative(self):
        value=single_output();inference,_=client('TIMELINE',[value])
        result=engine.process_case(case(),config('TIMELINE'),inference)
        self.assertFalse(result['final']['is_spc']);self.assertEqual(result['binary_validation_status'],'structurally_valid')

    def test_exact_dictionary_roundtrip_preserves_each_record_and_negation(self):
        text='既往食管癌病史，复查未见复发。' * 15
        cat={'E'+str(i):dict(record_id='R'+str(i),quote=text) for i in range(20)}
        cat['E20']=dict(record_id='R20',quote='未见癌。')
        cat['E21']=dict(record_id='R21',quote='见癌。')
        packed,stats=m.compact_catalog(cat);self.assertTrue(stats['enabled'])
        refs=json.loads(packed.rsplit('\n',1)[1])
        def decode(eid):
            value=refs[eid][1]
            return decode(value[0]) if isinstance(value,list) else value
        for eid,ref in cat.items():
            self.assertEqual(decode(eid),ref['quote']);self.assertEqual(refs[eid][0],ref['record_id'])
        self.assertNotEqual(decode('E20'),decode('E21'));self.assertLess(len(packed),stats['original_catalog_chars'])

    def test_no_duplicate_catalog_not_inflated(self):
        cat={'E1':dict(record_id='R1',quote='食管癌。')}
        packed,stats=m.compact_catalog(cat);self.assertFalse(stats['enabled'])
        self.assertEqual(json.loads(packed),{'E1':['R1','食管癌。']})
