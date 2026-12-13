"""Evidence retention and bounded audits: no gold labels or model calls."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from test_upstream_timeline_v2 import m, action, step, Fake


class EvidenceMemoryTests(unittest.TestCase):
    def record(self, text):
        return m.records_from_source('【2024-01-01】\n内容: ' + text)[0]

    def test_update_preserves_exact_evidence_and_conflicting_histology(self):
        r = self.record('食管活检鳞癌。')
        first = step(r, [action(r)])
        first['actions'][0]['histology'] = '鳞癌'
        ledger = m.apply_step(m.empty_ledger(), first, r)
        original = copy.deepcopy(ledger)
        later = self.record('食管治疗后复查。')
        update = step(later, [action(later, kind='update')])
        update['actions'][0]['histology'] = 'unknown'
        result = m.apply_step(ledger, update, later)
        self.assertEqual(ledger, original)
        self.assertEqual(len(result['tumors']['Z1']['evidence']), 2)
        self.assertEqual(result['tumor_history'][0]['action']['histology'], '鳞癌')
        self.assertEqual(result['tumor_history'][1]['action']['histology'], 'unknown')
        self.assertIn('鳞癌', m.final_prompt(result))

    def test_history_and_hematology_mentions_trigger_without_inventing_events(self):
        r = self.record('食管癌。既往前列腺癌未见复发。慢性淋巴细胞白血病。')
        value = step(r, [action(r)])
        before = copy.deepcopy(value)
        issues = m.evidence_audit(value, m.empty_ledger(), r)
        signals = {x for i in issues for x in i.get('site_signals', [])}
        self.assertTrue({'prostate', 'hematologic'} <= signals)
        self.assertEqual(value, before)
        # Negation remains a review signal, never a malignant diagnosis.
        negative = self.record('食管癌，未见肺癌。')
        self.assertTrue(m.evidence_audit(step(negative, [action(negative)]), m.empty_ledger(), negative))

    def test_wrong_organ_quote_and_identity_drift_flagged(self):
        r = self.record('食管癌。肺恶性肿瘤个人史。')
        value = step(r, [action(r)])
        value['actions'][0]['evidence'] = [dict(record_id=r['record_id'], quote='肺恶性肿瘤个人史。')]
        issues = m.evidence_audit(value, m.empty_ledger(), r)
        self.assertIn('possible_evidence_site_mismatch', [i['code'] for i in issues])

    def test_final_contradiction_does_not_flip_label(self):
        value = dict(is_spc=False, SPC_type=0, Evidence_level='A', reason='符合异时性SPC条件。',
                     index_tumor_id='Z1', second_primary_tumor_id='Z2', review_required=False, uncertainty_summary='')
        before = copy.deepcopy(value)
        issues = m.final_consistency_audit(value, m.empty_ledger())
        self.assertIn('non_spc_with_selected_second_primary', [i['code'] for i in issues])
        self.assertEqual(value, before)

    def test_bounded_coverage_review_can_keep_negative_and_resume_without_calls(self):
        source = '【2024-01-01】\n内容: 食管癌。未见肺癌。'
        r = m.records_from_source(source)[0]
        out = step(r, [action(r)])
        final = dict(is_spc=False, SPC_type=0, Evidence_level='C', reason='未见肺癌。',
                     index_tumor_id='Z1', second_primary_tumor_id='', review_required=False, uncertainty_summary='')
        client = Fake([out, out, final])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'case.json'
            state = m.process_case('SYNTHETIC_AUDIT', source, client, path)
            self.assertEqual(len(client.calls), 3)
            self.assertFalse(state['final']['is_spc'])
            self.assertTrue(state['evidence_reviews'])
            self.assertNotEqual(state['status'], 'technical_failure')
            resumed = Fake([])
            m.process_case('SYNTHETIC_AUDIT', source, resumed, path)
            self.assertEqual(resumed.calls, [])

    def test_final_review_bounded_and_raw_initial_preserved(self):
        r = self.record('食管癌。')
        out = step(r, [action(r)])
        final = dict(is_spc=False, SPC_type=0, Evidence_level='C', reason='单一病灶。',
                     index_tumor_id='Z1', second_primary_tumor_id='Z2', review_required=False, uncertainty_summary='')
        fixed = dict(final, second_primary_tumor_id='')
        client = Fake([out, final, fixed])
        with tempfile.TemporaryDirectory() as tmp:
            state = m.process_case('SYNTHETIC_FINAL', r['text'], client, Path(tmp)/'case.json')
        self.assertEqual(len(client.calls), 3)
        self.assertEqual(state['final_consistency_review']['initial_output'], final)
        self.assertEqual(state['final']['second_primary_tumor_id'], '')
        self.assertFalse(state['final']['is_spc'])
