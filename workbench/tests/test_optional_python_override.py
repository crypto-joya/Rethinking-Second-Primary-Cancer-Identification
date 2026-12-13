import copy,csv,io,json,tempfile,unittest
from unittest.mock import patch

import app,engine
from app import validate_config
from engine import process_case
from vendor.clinical_override import apply_override


PAIR = '2024.02.25 病理：（食管）鳞状细胞癌，（胃窦）腺癌。'
NEGATIVE = dict(final=dict(is_spc=False, SPC_type=0, Evidence_level='A', reason='模型原判。'))


class OptionalOverrideTests(unittest.TestCase):
    def test_off_by_default_and_inapplicable_methods_ignore_opt_in(self):
        for method in ('E0', 'H1_UI', 'ITERATIVE'):
            config = validate_config(dict(method=method, model='local', python_override=True))
            self.assertFalse(config['python_override'])
        for method in ('E1','E1_UI','H0','H1','TIMELINE','TIMELINE_V2'):
            self.assertFalse(validate_config(dict(method=method, model='local'))['python_override'])
            self.assertTrue(validate_config(dict(method=method, model='local',python_override=True))['python_override'])
            self.assertTrue(engine.METHOD_MAP[method]['supports_python_override'])

    def test_enabled_methods_share_the_same_source_only_result(self):
        case = dict(timeline_text=PAIR)
        for method in ('E1', 'E1_UI', 'H0', 'H1', 'TIMELINE'):
            with self.subTest(method=method), patch('engine.infer_case', return_value=NEGATIVE):
                self.assertIs(process_case(case, dict(method=method), None), NEGATIVE)
                corrected = process_case(case, dict(method=method, python_override=True), None)
                self.assertTrue(corrected['final']['is_spc'])
                self.assertEqual(corrected['final']['SPC_type'], 3)
                self.assertFalse(corrected['model_final']['is_spc'])
                span = corrected['final_field_reconciliation']['pathology_proofs'][0]
                self.assertEqual(PAIR[span['start']:span['end']], span['quote'])

    def test_e1_opt_in_keeps_the_original_model_call_and_missing_ui_citations(self):
        class FakeInference:
            def __init__(self,value):self.value=value;self.calls=[]
            def generate(self,*args,**kwargs):
                self.calls.append((args,kwargs));return copy.deepcopy(self.value)
        for method in ('E1','E1_UI'):
            with self.subTest(method=method):
                output=copy.deepcopy(NEGATIVE['final'])
                if method=='E1_UI':
                    output.pop('is_spc');output.update(evidence=[],review_required=True,uncertainty_summary='Synthetic citation gap.')
                off=FakeInference(output);on=FakeInference(output)
                config=validate_config(dict(method=method,model='local'))
                original=process_case(dict(timeline_text=PAIR),config,off)
                corrected=process_case(dict(timeline_text=PAIR),dict(config,python_override=True),on)
                self.assertEqual(off.calls,on.calls);self.assertEqual(len(on.calls),1)
                self.assertFalse(original['final']['is_spc']);self.assertTrue(corrected['final']['is_spc'])
                self.assertEqual(corrected['model_final'],original['final'])
                self.assertEqual(corrected['conclusion_source'],'python_override')
                self.assertTrue(corrected['review_required'])
                self.assertTrue(corrected['final_field_reconciliation']['pathology_proofs'])
                if method=='E1_UI':
                    self.assertEqual(corrected['evidence_status'],'missing')
                    self.assertEqual(corrected['model_final']['evidence'],[])

    def test_e1_no_rule_match_never_uses_a_reference_card_as_the_current_diagnosis(self):
        for method in ('E1','E1_UI'):
            with self.subTest(method=method),patch('engine.infer_case',return_value=NEGATIVE):
                result=process_case(dict(timeline_text='食管癌术后复查。'),
                    dict(method=method,python_override=True,experience_cards=[dict(id='EXAMPLE',lesson=PAIR)]),None)
                self.assertIs(result,NEGATIVE)

    def test_e1_override_csv_keeps_both_verdicts_and_audit(self):
        for method in ('E1','E1_UI'):
            with self.subTest(method=method),tempfile.TemporaryDirectory() as directory:
                work=app.Workbench(directory);case=dict(patient_id='SYNTHETIC',timeline_text=PAIR,original_chars=len(PAIR))
                config=validate_config(dict(method=method,model='local',python_override=True))
                run=dict(id='synthetic',config=config,method=engine.METHOD_MAP[method],cases=[case],status='completed')
                work.runs[run['id']]=run
                with patch('engine.infer_case',return_value=NEGATIVE):result=process_case(case,config,None)
                result=dict(result,status='success');app.atomic(work.case_path(run['id'],0),result)
                before=work.case_path(run['id'],0).read_bytes()
                row=next(csv.DictReader(io.StringIO(app.export_csv(work,run).decode('utf-8-sig'))))
                self.assertEqual(row['python_override_enabled'],'True')
                self.assertEqual(row['is_spc'],'True');self.assertEqual(row['model_is_spc'],'False')
                self.assertEqual(row['conclusion_source'],'python_override')
                self.assertEqual(json.loads(row['python_override_audit'])['original'],NEGATIVE['final'])
                self.assertEqual(work.case_path(run['id'],0).read_bytes(),before)

    def test_ambiguous_pathology_does_not_override(self):
        for source in (
            PAIR.replace('胃窦', '胃食管结合部'),
            PAIR.replace('腺癌', '考虑腺癌'),
            PAIR.replace('腺癌', '腺癌转移'),
            PAIR.replace('，', '，\n'),
            PAIR + '另有检查记录提示食管癌转移至胃窦。',
        ):
            with self.subTest(source=source):
                self.assertIs(apply_override(source, NEGATIVE), NEGATIVE)

    def test_timeline_override_exposes_original_model_fields(self):
        final = dict(NEGATIVE['final'], is_spc=True, SPC_type=2)
        output = dict(final=final, final_field_reconciliation=dict(original=NEGATIVE['final']))
        with patch('engine.infer_case', return_value=output):
            result = process_case({}, dict(method='TIMELINE_V2', python_override=True), None)
        self.assertIs(result['final'], final)
        self.assertFalse(result['model_final']['is_spc'])
        self.assertEqual(result['conclusion_source'], 'python_override')
