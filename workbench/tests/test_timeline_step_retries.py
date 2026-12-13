"""Synthetic protocol recovery checks; no model calls or patient records."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pipelines as p
from test_upstream_timeline_v2 import action, step, Fake

m = p.chronology
SOURCE = '【2024-01-01】\n内容: 食管肿物，活检鳞癌。'


class RetryTests(unittest.TestCase):
    def setUp(self):
        self.record = m.records_from_source(SOURCE)[0]
        self.ledger = m.empty_ledger()
        self.good = step(self.record, [action(self.record)])
        self.final = dict(is_spc=False, SPC_type=0, Evidence_level='C', reason='测试',
            index_tumor_id='Z1', second_primary_tumor_id='', review_required=False,
            uncertainty_summary='')

    def run_stage(self, outputs, ledger=None, state=None, root=None):
        ledger = self.ledger if ledger is None else ledger
        state = {} if state is None else state
        client = Fake(outputs)
        checkpoint = Path(root)/'checkpoint.json'
        value = m.validated_stage('SYNTHETIC_RETRY', 'chronological_R0001',
            m.step_prompt(ledger, self.record),
            lambda v: m.validate_step(v, ledger, self.record, {'R0001': self.record}),
            client, state, checkpoint, ledger)
        return value, client, state

    def test_mismatched_record_retries_without_altering_rejected_response(self):
        bad = copy.deepcopy(self.good); bad['record_id'] = 'R0099'
        with tempfile.TemporaryDirectory() as root:
            value, client, state = self.run_stage([bad, self.good], root=root)
            self.assertEqual(value['record_id'], 'R0001')
            self.assertEqual(json.loads(state['chronological_R0001_raw_output'])['record_id'], 'R0099')
            self.assertEqual(client.calls[1][0], 'chronological_R0001_validation_retry_1')
            self.assertIn('"expected_record_id":"R0001"', client.calls[1][1])
            self.assertTrue(state['chronological_R0001_validation_retries'][0]['accepted'])
            self.assertEqual(self.ledger, m.empty_ledger())

    def test_unknown_update_is_reassessed_by_model_not_converted_by_program(self):
        bad = copy.deepcopy(self.good); bad['actions'][0]['action'] = 'update'
        with tempfile.TemporaryDirectory() as root:
            value, client, state = self.run_stage([bad, self.good], root=root)
            self.assertEqual(value['actions'][0]['action'], 'create')
            self.assertIn('"active_tumor_ids":[]', client.calls[1][1])
            self.assertIn('Do not invent a lesion or blindly change update to', client.calls[1][1])
            self.assertEqual(json.loads(state['chronological_R0001_raw_output'])['actions'][0]['action'], 'update')

    def test_merged_id_retry_uses_model_selected_active_target(self):
        ledger = m.empty_ledger()
        ledger['tumors'] = {'Z1': dict(merged_into='Z2', evidence=[]), 'Z2': dict(merged_into=None, evidence=[])}
        bad = copy.deepcopy(self.good); bad['actions'][0]['action'] = 'update'
        good = copy.deepcopy(bad); good['actions'][0]['tumor_id'] = 'Z2'
        before = copy.deepcopy(ledger)
        with tempfile.TemporaryDirectory() as root:
            value, client, _ = self.run_stage([bad, good], ledger=ledger, root=root)
            self.assertEqual(value['actions'][0]['tumor_id'], 'Z2')
            self.assertIn('"merged_tumor_ids":{"Z1":"Z2"}', client.calls[1][1])
            self.assertEqual(ledger, before)

    def test_two_retries_limit_and_no_partial_ledger_writes(self):
        bad = copy.deepcopy(self.good); bad['actions'][0]['action'] = 'update'
        client = Fake([bad, bad, bad, self.final])
        with tempfile.TemporaryDirectory() as root:
            state = m.process_case('SYNTHETIC_LIMIT', SOURCE, client, Path(root)/'case.json')
            self.assertEqual(state['status'], 'technical_failure')
            self.assertEqual(state['failure_code'], 'update_unknown_or_merged_tumor')
            self.assertEqual(len(client.calls), 3)
            self.assertEqual(state['ledger']['tumors'], {})
            self.assertEqual(state['steps'], [])
            self.assertEqual(len(state['chronological_R0001_validation_retries']), 2)
            self.assertTrue(all(not a['accepted'] for a in state['chronological_R0001_validation_retries']))

    def test_cached_failed_retries_do_not_repeat_model_calls_on_resume(self):
        bad = copy.deepcopy(self.good); bad['record_id'] = 'R0099'
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'case.json'
            m.process_case('SYNTHETIC_RESUME', SOURCE, Fake([bad]*3), path)
            resumed = Fake([])
            state = m.process_case('SYNTHETIC_RESUME', SOURCE, resumed, path)
            self.assertEqual(resumed.calls, [])
            self.assertEqual(state['status'], 'technical_failure')

    def test_accepted_retry_is_audited_and_final_stays_model_value(self):
        bad = copy.deepcopy(self.good); bad['record_id'] = 'R0099'
        with tempfile.TemporaryDirectory() as root:
            state = m.process_case('SYNTHETIC_SUCCESS', SOURCE, Fake([bad, self.good, self.final]), Path(root)/'case.json')
            self.assertEqual(state['status'], 'classified_flagged')
            self.assertEqual(state['final'], self.final)
            self.assertIn('step_validation_retry', state['program_flags'])
            result = p._timeline_result(state, SOURCE, [self.record], False)
            self.assertTrue(result['step_validation_retries']['chronological_R0001'][0]['accepted'])
            outputs = result['step_validation_outputs']['chronological_R0001']
            self.assertEqual(json.loads(outputs['chronological_R0001_raw_output'])['record_id'], 'R0099')
            self.assertEqual(json.loads(outputs['chronological_R0001_validation_retry_1_raw_output'])['record_id'], 'R0001')

    def test_unrelated_integrity_failure_is_not_retried(self):
        with tempfile.TemporaryDirectory() as root:
            client = Fake([self.good]); state = {}
            def reject(_):
                raise m.TechnicalFailure('exact_token_count_mismatch')
            with self.assertRaisesRegex(m.TechnicalFailure, 'exact_token_count_mismatch'):
                m.validated_stage('SYNTHETIC_INTEGRITY', 'chronological_R0001',
                    m.step_prompt(self.ledger, self.record), reject, client, state, Path(root)/'case.json', self.ledger)
            self.assertEqual(len(client.calls), 1)

    def test_adapter_preserves_record_scope_on_retry_and_format_repair(self):
        from unittest.mock import patch
        record = self.record
        received = []
        class Inference:
            def generate_raw(self, model, prompt, stage, count, schema):
                self_schema = schema['properties']['record_id']['enum']
                if self_schema != ['R0001']:
                    raise AssertionError(self_schema)
                received.append((stage, count, copy.deepcopy(self.source_representation)))
                return '{}'
        def process(case_id, source, client, checkpoint):
            for name in ['chronological_R0001_validation_retry_1', 'chronological_R0001_validation_retry_2_format_repair']:
                client.generate(case_id, name, m.step_prompt(m.empty_ledger(), record))
            return dict(status='classified', ledger=m.empty_ledger(), steps=[], final=self.final)
        with tempfile.TemporaryDirectory() as root, patch.object(m, 'process_case', process):
            inference = Inference(); inference.case_directory = Path(root)
            p.timeline_case(dict(patient_id='SYNTHETIC_SCOPE', timeline_text=SOURCE),
                dict(method='TIMELINE_V2', model='synthetic'), inference)
        self.assertEqual(len(received), 2)
        for _, count, representation in received:
            self.assertGreater(count, 0)
            self.assertEqual(representation['record_scope_span'], [record['start'], record['end']])


if __name__ == '__main__':
    unittest.main()
