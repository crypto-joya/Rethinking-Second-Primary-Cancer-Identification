# Upstream synthetic regression suite; import routed to the bundled version.
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import unittest
from unittest.mock import patch
from vendor import iterative_mechanism as m


SOURCE = '既往慢性淋巴细胞白血病CLL/SLL，治疗后未见复发。食管胃结合部癌全胃切除术后，胃癌与吻合口病灶待核查。'


class PriorityReviewTests(unittest.TestCase):
    def test_all_three_focus_categories_have_original_quotes_no_proposals(self):
        checks = m.priority_review_checks(SOURCE)
        self.assertEqual({c['rule_id'] for c in checks},
            {'SC_PRIORITY_HISTORY', 'SC_PRIORITY_JUNCTION', 'SC_PRIORITY_HEMATOLOGIC'})
        for check in checks:
            self.assertIsNone(check['suggested_prediction'])
            self.assertTrue(all(quote in SOURCE for quote in check['source_quotes']))

    def test_no_focus_in_unrelated_source(self):
        self.assertEqual(m.priority_review_checks('食管活检鳞癌。'), [])

    def test_missing_extracted_history_reaches_reflection(self):
        prompt = m.reflection_prompt([], {}, m.priority_review_checks(SOURCE), 2)
        self.assertIn('既往慢性淋巴细胞白血病CLL/SLL，治疗后未见复发。', prompt)
        self.assertIn('even if that cancer was omitted', prompt)
        self.assertIn('cannot negate an otherwise established', prompt)

    def test_focus_triggers_model_review_without_overwriting_negative(self):
        calls = []
        reason = '\n'.join(c['rule_id'] + ' AGREE: 已核查，保持原判断。' for c in m.priority_review_checks(SOURCE))
        def call(prompt, stage):
            calls.append(stage)
            return json.dumps(dict(is_spc=False, SPC_type=0, Evidence_level='B',
                reason='初始判断' if stage=='reasoning' else reason))
        with patch.object(m, 'study_program_check', return_value=[]):
            final, _, trace = m.process_reasoning([], SOURCE, call)
        self.assertEqual(calls, ['reasoning', 'reflection'])
        self.assertFalse(final['is_spc'])
        self.assertEqual(trace['program_corrections'], 0)
        self.assertTrue(trace['advisory_dispositions_complete'])

    def test_unchanged_label_does_not_stop_before_focus_is_addressed(self):
        calls = []
        def call(prompt, stage):
            calls.append(stage)
            return json.dumps(dict(is_spc=False, SPC_type=0, Evidence_level='B', reason='未逐项回应'))
        with patch.object(m, 'study_program_check', return_value=[]):
            _, _, trace = m.process_reasoning([], SOURCE, call)
        self.assertEqual(len(calls), m.MAX_ITERATIONS)
        self.assertFalse(trace['advisory_dispositions_complete'])
        self.assertEqual(trace['stop_reason'], 'advisory_prediction_budget_exhausted')

    def test_family_history_and_negation_are_review_not_auto_positive(self):
        checks = m.priority_review_checks('否认白血病。母亲有胃癌家族病史。')
        self.assertTrue(checks)
        self.assertTrue(all(c['suggested_prediction'] is None for c in checks))
        self.assertIn('family history', checks[0]['message'])


if __name__ == '__main__':
    unittest.main()
