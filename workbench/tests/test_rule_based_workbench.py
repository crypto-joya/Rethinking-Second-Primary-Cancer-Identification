"""Model-free baseline integration; synthetic inputs only."""
import ast
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app
import engine
import pipelines
from vendor import regex_mechanism as rules

SOURCE = '2021-01-01 食管活检病理提示鳞状细胞癌。\n2023-02-01 前列腺活检病理提示腺癌。'


class RuleBasedTests(unittest.TestCase):
    def test_original_clinical_functions_are_preserved(self):
        source = ast.parse((pipelines.SOURCES/'script_rule-based_spc_v5r.py').read_text())
        actual = ast.parse(Path(rules.__file__).read_text())
        functions = {n.name:n for n in actual.body if isinstance(n, ast.FunctionDef)}
        for node in source.body:
            if isinstance(node, ast.FunctionDef) and node.name != 'main':
                self.assertEqual(ast.dump(node), ast.dump(functions[node.name]), node.name)

    def test_regex_config_does_not_validate_or_retain_model_settings(self):
        with patch.object(app, 'Ollama', side_effect=AssertionError('Ollama must not be constructed')):
            cfg=app.validate_config(dict(method='RULE_BASED', model='cloud:model', ollama_url='invalid',
                timeout='invalid',options={'num_ctx':-1},use_builtin_experience=True,
                experience_cards='invalid',python_override=True))
        self.assertEqual(cfg['model'], '')
        self.assertEqual(cfg['experience_cards'], [])
        self.assertFalse(cfg['python_override'])

    def test_complete_offline_batch_export_and_resume_without_any_model(self):
        with tempfile.TemporaryDirectory() as directory:
            work=app.Workbench(directory)
            cases=[dict(patient_id='SYNTHETIC_RULE',timeline_text=SOURCE,original_chars=len(SOURCE),source_sha256=engine.sha(SOURCE))]
            work.datasets['data']=dict(filename='synthetic.csv', cases=cases)
            with patch.object(app,'Ollama',side_effect=AssertionError('unexpected model access')), \
                 patch.object(app,'Inference',side_effect=AssertionError('unexpected inference')), \
                 patch.object(app,'external_job',return_value='another GPU job is active'), \
                 patch.object(work.library,'cards',side_effect=AssertionError('unexpected case-library read')):
                state=work.start('data',dict(method='RULE_BASED',use_builtin_experience=True,python_override=True))
                rid=state['id'];work.threads[rid].join(timeout=3)
                run=work.runs[rid]
                self.assertEqual(run['status'],'completed')
                result=work.case_result(rid,0)
                self.assertEqual(result['status'],'success')
                self.assertEqual(result['conclusion_source'],'regex_rules')
                self.assertEqual(result['model_calls'],0)
                self.assertEqual(result['submitted_chars'],0)
                self.assertEqual(result['processed_chars'],len(SOURCE))
                self.assertEqual(result['truncation'],'local_regex_complete')
                self.assertTrue(result['final']['is_spc'])
                self.assertTrue(all(SOURCE[x['start']:x['end']]==x['quote'] for x in result['evidence']))
                rows=list(csv.DictReader(io.StringIO(app.export_csv(work,run).decode('utf-8-sig'))))
                self.assertEqual(rows[0]['model'],'')
                self.assertEqual(rows[0]['model_is_spc'],'')
                self.assertEqual(rows[0]['model_status'],'not_applicable')
                self.assertEqual(rows[0]['model_calls'],'0')
                self.assertEqual(rows[0]['rule_applied'],'regex_supported_pair')
                self.assertEqual(run['model_info'],[])
                self.assertIsNone(run['ollama_version'])
                self.assertTrue((Path(directory)/'runs'/rid/'source_snapshot/script_rule-based_spc_v5r.py').is_file())
                saved=work.case_path(rid,0).read_bytes()
                run['status']='paused'
                work.control(rid,'resume');work.threads[rid].join(timeout=3)
                self.assertEqual(work.case_path(rid,0).read_bytes(),saved)

    def test_no_regex_candidate_is_a_rule_prediction_not_a_model_failure(self):
        result=engine.process_case(dict(timeline_text='没有相关临床诊断。'),dict(method='RULE_BASED'),None)
        self.assertFalse(result['final']['is_spc'])
        self.assertEqual(result['rule_applied'],'regex_no_candidate')
        self.assertEqual(result['model_calls'],0)


if __name__=='__main__':unittest.main()
