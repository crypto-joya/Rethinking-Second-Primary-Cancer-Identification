# Upstream synthetic regression suite; import routed to the bundled version.
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import copy
import json
from pathlib import Path
import tempfile
import unittest

from pipelines import chronology as m


SOURCE = '【2021-01-01】\n类型: unknown\n来源: clinical\n内容: 食管肿物，活检高级别上皮内瘤变。\n【2021-02-01】\n内容: 同一食管病灶活检鳞状细胞癌。\n【2022-01-01】\n内容: 食管癌治疗中，右肺结节性质待定。'


def action(record, tid='Z1', status='suspected', kind='create'):
    return dict(tumor_id=tid, action=kind, merged_from=[], record_relation='initial_observation',
                site='食管', histology='', current_status=status, tumor_type='uncertain',
                type_basis='unresolved', diagnosis_date_text='', diagnosis_date_basis='unknown', Evidence_level='C',
                change_summary='按当前记录更新。', evidence=[dict(record_id=record['record_id'], quote=next(q['quote'] for q in m.evidence_catalog(m.empty_ledger(), record).values() if '食管' in q['quote']))])


def step(record, actions):
    return dict(record_id=record['record_id'], assessment='记录审核。', actions=actions, relations=[])


class Fake:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def generate(self, case, stage, prompt):
        self.calls.append((stage, prompt))
        value = copy.deepcopy(next(self.outputs))
        if not stage.startswith('classification'):
            for action in value['actions']:
                action['evidence'] = [m.evidence_id(q['record_id'], q['quote']) for q in action['evidence']]
            for relation in value['relations']:
                for key in ['support', 'opposition']:
                    relation[key] = [m.evidence_id(q['record_id'], q['quote']) for q in relation[key]]
        return json.dumps(value, ensure_ascii=False)


class Tests(unittest.TestCase):
    def test_focus_guidance_reaches_each_step_and_final_once(self):
        record = m.records_from_source(SOURCE)[0]
        for prompt in [m.step_prompt(m.empty_ledger(), record), m.final_prompt(m.empty_ledger())]:
            self.assertEqual(prompt.count('MANDATORY LONGITUDINAL IDENTITY AND COVERAGE REVIEW:'), 1)
            self.assertIn('same operation and', prompt)
            self.assertIn('CLL/SLL', prompt)
            self.assertIn('Uncertainty about a third lesion cannot invalidate', prompt)
            self.assertIn('account explicitly for each documented prior', prompt)
            self.assertIn('Shared histology', prompt)

    def test_z_ids_preserve_tnm_staging_and_verbatim_evidence(self):
        source = '【2024-01-01】\n内容: 食管癌，分期Ta2 N0M0；另记cT2N0M0。'
        record = m.records_from_source(source)[0]
        original = action(record)
        normalized, _ = m.normalize_step_ids(step(record, [original]), m.empty_ledger())
        self.assertEqual(normalized['actions'][0]['tumor_id'], 'Z1')
        self.assertEqual(normalized['actions'][0]['evidence'], original['evidence'])
        prompt = m.step_prompt(m.empty_ledger(), record)
        self.assertIn('NEXT UNUSED TUMOR ID: Z1', prompt)
        self.assertIn('Ta2 N0M0', prompt)
        self.assertIn('cT2N0M0', prompt)
        self.assertNotIn('cZ2N0M0', prompt)
        self.assertIn('index_tumor_id=Z0', m.final_prompt(m.empty_ledger()))

    def test_new_suffixed_labels_are_renamed_consistently_without_merging(self):
        record = m.records_from_source(SOURCE)[0]
        ledger = m.empty_ledger()
        ledger['tumors'] = {'Z1': {}, 'Z2': {}}
        value = step(record, [action(record, 'Z2a'), action(record, 'Z3a')])
        value['relations'] = [dict(tumor_a='Z2a', tumor_b='Z3a', relation='indeterminate',
            basis='unresolved', support=[], opposition=[], reason='不确定', missing_information='待查')]
        normalized, changes = m.normalize_step_ids(value, ledger)
        self.assertEqual([a['tumor_id'] for a in normalized['actions']], ['Z3', 'Z4'])
        self.assertEqual(normalized['relations'][0]['tumor_a'], 'Z3')
        self.assertEqual(normalized['relations'][0]['tumor_b'], 'Z4')
        self.assertEqual(normalized['actions'][0]['site'], value['actions'][0]['site'])
        self.assertEqual(value['actions'][0]['tumor_id'], 'Z2a')
        self.assertTrue(changes)

    def test_leading_zero_update_reuses_same_id_and_self_merge_is_noop(self):
        record = m.records_from_source(SOURCE)[0]
        ledger = m.apply_step(m.empty_ledger(), step(record, [action(record)]), record)
        a = action(record, 'Z001', kind='merge'); a['merged_from'] = ['Z1']
        normalized, changes = m.normalize_step_ids(step(record, [a]), ledger)
        m.validate_step(normalized, ledger, record, {record['record_id']: record})
        self.assertEqual(normalized['actions'][0]['tumor_id'], 'Z1')
        self.assertEqual(normalized['actions'][0]['action'], 'update')
        self.assertEqual(normalized['actions'][0]['merged_from'], [])
        self.assertTrue(changes)

    def test_ambiguous_update_suffix_is_never_guessed(self):
        record = m.records_from_source(SOURCE)[0]
        value, _ = m.normalize_step_ids(step(record, [action(record, 'Z1a', kind='update')]), m.empty_ledger())
        with self.assertRaises(m.TechnicalFailure):
            m.validate_step(value, m.empty_ledger(), record, {record['record_id']: record})

    def test_duplicate_valid_ids_still_fail_without_guessing(self):
        record = m.records_from_source(SOURCE)[0]
        value, _ = m.normalize_step_ids(step(record, [action(record), action(record)]), m.empty_ledger())
        with self.assertRaises(m.TechnicalFailure):
            m.validate_step(value, m.empty_ledger(), record, {record['record_id']: record})

    def test_missing_relation_endpoint_is_reviewed_and_not_invented(self):
        record = m.records_from_source(SOURCE)[0]
        value = step(record, [action(record)])
        value['relations'] = [dict(tumor_a='Z1', tumor_b='Z2', relation='metastasis',
            basis='explicit_documentation', support=[], opposition=[], reason='原模型关系', missing_information='')]
        ledger = m.empty_ledger()
        m.validate_step(value, ledger, record, {record['record_id']: record})
        issues = m.step_review_issues(value, record, {record['record_id']: record}, ledger)
        self.assertEqual(issues[0]['code'], 'unresolved_relation_reference')
        self.assertEqual(issues[0]['missing_tumor_ids'], ['Z2'])
        updated = m.apply_step(ledger, value, record)
        self.assertNotIn('Z2', updated['tumors'])
        self.assertEqual(updated['relations']['Z1|Z2']['reason'], '原模型关系')

    def test_wire_schema_constrains_every_tumor_label(self):
        schema = m.wire_schema({'E1': {}})
        props = schema['properties']['actions']['items']['properties']
        self.assertEqual(props['tumor_id']['pattern'], '^Z[1-9][0-9]*$')
        self.assertEqual(props['merged_from']['items'], props['tumor_id'])
        self.assertEqual(schema['properties']['relations']['items']['properties']['tumor_b'], props['tumor_id'])

    def test_final_references_are_normalized_without_changing_classification(self):
        final = dict(is_spc=False, SPC_type=0, Evidence_level='C', reason='原模型结论',
            index_tumor_id='Z001', second_primary_tumor_id='', review_required=True, uncertainty_summary='待核实')
        with tempfile.TemporaryDirectory() as directory:
            state = {}
            result = m.validated_stage('SYNTHETIC_FINAL_ID', 'classification', 'test',
                lambda v: m.validate_final(v, m.empty_ledger()), Fake([final]), state, Path(directory)/'case.json')
            self.assertEqual(result['index_tumor_id'], 'Z1')
            self.assertFalse(result['is_spc'])
            self.assertEqual(json.loads(state['classification_raw_output'])['index_tumor_id'], 'Z001')
            self.assertTrue(state['classification_id_normalization'])

    def exact_client(self, root, count):
        from types import SimpleNamespace
        client = m.LocalClient(root, 'http://127.0.0.1:11434')
        client.check_loaded = lambda: None
        client.encoder = SimpleNamespace(single_user_prompt_count=lambda prompt: count)
        return client

    def test_exact_budget_boundary_and_large_character_input(self):
        with tempfile.TemporaryDirectory() as root:
            limit = m.OPTIONS['num_ctx'] - m.OPTIONS['num_predict']
            client = self.exact_client(root, limit)
            self.assertEqual(client.measure('癌' * 20000), limit)
            client = self.exact_client(root, limit + 1)
            with self.assertRaisesRegex(m.TechnicalFailure, 'context_budget_exceeded'):
                client.measure('x')
            audit = [json.loads(line) for line in (Path(root)/'token_measurements.jsonl').read_text().splitlines()]
            self.assertEqual(audit[0]['method'], 'pinned_GGUF_BPE_exact')
            self.assertEqual(audit[0]['input_tokens'], limit)
            self.assertFalse(audit[1]['fits'])

    def test_exact_count_disagreement_is_detected(self):
        with tempfile.TemporaryDirectory() as root:
            client = self.exact_client(root, 2)
            client.request = lambda *args, **kwargs: dict(prompt_eval_count=3, eval_count=1,
                done=True, done_reason='stop', response='{}')
            with self.assertRaisesRegex(m.TechnicalFailure, 'exact_token_count_mismatch'):
                client.generate('SYNTHETIC', 'classification', 'x')

    def test_no_unverified_byte_count_fallback(self):
        with tempfile.TemporaryDirectory() as root:
            client = self.exact_client(root, 2); client.encoder = None
            with self.assertRaisesRegex(m.TechnicalFailure, 'exact_tokenizer_not_prepared'):
                client.measure('x')

    def test_review_export_preserves_variable_details_without_extra_csv_columns(self):
        import csv
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = dict(case_id='SYNTHETIC_EXPORT', status='technical_failure',
                failure_code='transport_failure', steps=[], ledger=m.empty_ledger(),
                review_issues=[dict(category='time_uncertain', code='unsupported_date',
                    record_id='R0001', tumor_id='Z1', model_date='2014', model_basis='documented_diagnosis_date'),
                    dict(category='evidence_unverified', code='unknown_source', record_id='R0001', source_id='E_UNKNOWN')])
            m.atomic(root/'cases'/(m.digest(state['case_id'])[:24]+'.json'), state)
            m.export_results(root)
            with (root/'review_issues.csv').open(encoding='utf-8-sig') as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual(json.loads(rows[0]['details'])['model_date'], '2014')
            self.assertEqual(json.loads(rows[1]['details'])['source_id'], 'E_UNKNOWN')

    def test_equivalent_calendar_dates_are_accepted_without_changing_original(self):
        source = '【2024-03-01】\n2024年02月25日食管活检鳞癌。'
        record = m.records_from_source(source)[0]
        value = step(record, [action(record)])
        value['actions'][0].update(diagnosis_date_text='2024-02-25', diagnosis_date_basis='documented_diagnosis_date')
        m.validate_step(value, m.empty_ledger(), record, {record['record_id']: record})
        self.assertEqual(m.step_review_issues(value, record, {record['record_id']: record}), [])
        self.assertEqual(value['actions'][0]['evidence'][0]['quote'], '2024年02月25日食管活检鳞癌。')
        self.assertEqual(m.date_keys('2018-5-9 2024.02.25'), {'2018-05-09','2024-02-25'})

    def test_relative_history_is_flagged_without_inventing_a_date(self):
        record = m.records_from_source('【2023-08-17】\n9+年前确诊食管癌。')[0]
        value = step(record, [action(record)])
        value['actions'][0].update(diagnosis_date_text='2014', diagnosis_date_basis='documented_diagnosis_date')
        m.validate_step(value, m.empty_ledger(), record, {record['record_id']: record})
        issues = m.step_review_issues(value, record, {record['record_id']: record})
        self.assertEqual(issues[0]['category'], 'time_uncertain')
        self.assertEqual(value['actions'][0]['diagnosis_date_text'], '2014')

    def test_ids_hydrate_exact_original_spans_and_export_offsets(self):
        record = m.records_from_source(SOURCE)[0]
        value = step(record, [action(record)])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outputs = [value, *[step(r, []) for r in m.records_from_source(SOURCE)[1:]],
                step(m.records_from_source(SOURCE)[2], []),
                dict(is_spc=False, SPC_type=0, Evidence_level='C', reason='测试', index_tumor_id='Z1',
                     second_primary_tumor_id='', review_required=False, uncertainty_summary='')]
            state = m.process_case('SYNTHETIC_TRACE', SOURCE, Fake(outputs), root/'cases'/(m.digest('SYNTHETIC_TRACE')[:24]+'.json'))
            self.assertNotEqual(state['status'], 'technical_failure')
            m.export_results(root)
            import csv
            with (root/'evidence_spans.csv').open(encoding='utf-8-sig') as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(rows)
            for row in rows:
                self.assertEqual(SOURCE[int(row['start']):int(row['end'])], row['quote'])

    def test_missing_evidence_is_review_issue_and_does_not_discard_diagnosis(self):
        record = m.records_from_source(SOURCE)[0]
        value = step(record, [action(record)])
        value['actions'][0]['evidence'] = []
        m.validate_step(value, m.empty_ledger(), record, {record['record_id']:record})
        self.assertEqual(m.step_review_issues(value, record, {record['record_id']:record})[0]['category'], 'evidence_unverified')

    def test_explicit_absorption_with_create_operation_keeps_conflict_for_review(self):
        record = m.records_from_source(SOURCE)[0]
        ledger = m.apply_step(m.empty_ledger(), step(record, [action(record),action(record,tid='Z2')]), record)
        item = action(record,tid='Z3'); item['merged_from'] = ['Z1','Z2']
        value = step(record,[item])
        m.validate_step(value,ledger,record,{record['record_id']:record})
        self.assertEqual(m.step_review_issues(value,record,{record['record_id']:record})[-1]['category'], 'relationship_conflict')
        after = m.apply_step(ledger,value,record)
        self.assertEqual(after['tumors']['Z1']['merged_into'],'Z3')
        self.assertEqual(after['tumors']['Z2']['merged_into'],'Z3')
        self.assertEqual(value['actions'][0]['action'],'create')

    def test_unresolved_id_is_not_fabricated_as_verified_evidence(self):
        record = m.records_from_source(SOURCE)[0]; value = step(record, [action(record)])
        value['actions'][0]['evidence'] = ['E_UNKNOWN']
        class Raw:
            def generate(self, *args): return json.dumps(value)
        with tempfile.TemporaryDirectory() as directory:
            state = {}; result = m.validated_stage('SYNTHETIC', 'chronological_R0001',
                m.step_prompt(m.empty_ledger(), record),
                lambda v:m.validate_step(v,m.empty_ledger(),record,{record['record_id']:record}),
                Raw(), state, Path(directory)/'state.json')
            self.assertEqual(result['actions'][0]['evidence'], [])
            self.assertEqual(state['chronological_R0001_unverified_source_ids'], ['E_UNKNOWN'])

    def test_complete_date_blocks_preserve_spans(self):
        records = m.records_from_source(SOURCE)
        self.assertEqual(len(records), 3)
        self.assertEqual(''.join(r['text'] for r in records), SOURCE)
        for r in records:
            self.assertEqual(SOURCE[r['start']:r['end']], r['text'])
        self.assertIn('来源: clinical', records[0]['text'])

    def test_study_criteria_unchanged_and_s4_preserved(self):
        criteria = (Path(__file__).parent / 'STUDY_CRITERIA.txt').read_text().strip()
        self.assertEqual(m.study_criteria(), criteria)
        self.assertIn('NO CLINICAL REASONING IN EXTRACTION', m.s4_rules())
        prompt = m.step_prompt(m.empty_ledger(), m.records_from_source(SOURCE)[0])
        self.assertIn('FACT-EXTRACTION SUBTASK ONLY', prompt)
        for name in m.STATUSES:
            self.assertIn(name, prompt)

    def test_no_future_source_in_step_prompt(self):
        prompt = m.step_prompt(m.empty_ledger(), m.records_from_source(SOURCE)[0])
        self.assertNotIn('右肺结节性质待定', prompt)

    def test_update_and_history_archived(self):
        records = m.records_from_source(SOURCE)
        ledger = m.empty_ledger()
        for i, status in enumerate(['in_situ_or_hgin_only', 'confirmed_malignancy']):
            output = step(records[i], [action(records[i], status=status, kind='create' if i == 0 else 'update')])
            m.validate_step(output, ledger, records[i], {r['record_id']: r for r in records[:i+1]})
            ledger = m.apply_step(ledger, output, records[i])
        self.assertEqual(len(ledger['tumors']), 1)
        self.assertEqual(ledger['tumors']['Z1']['current_status'], 'confirmed_malignancy')
        self.assertEqual(ledger['trajectory'][0]['current_status'], 'in_situ_or_hgin_only')

    def test_fabricated_and_future_quotes_fail(self):
        records = m.records_from_source(SOURCE)
        output = step(records[0], [action(records[0])])
        output['actions'][0]['evidence'][0]['quote'] = '不存在的诊断'
        with self.assertRaisesRegex(m.TechnicalFailure, 'quote_not_in_named_record'):
            m.validate_step(output, m.empty_ledger(), records[0], {records[0]['record_id']: records[0]})
        output['actions'][0]['evidence'] = [dict(record_id=records[2]['record_id'], quote=records[2]['text'])]
        with self.assertRaisesRegex(m.TechnicalFailure, 'future_record'):
            m.validate_step(output, m.empty_ledger(), records[0], {records[0]['record_id']: records[0]})

    def test_quote_typography_matches_but_negation_and_numbers_do_not(self):
        source = '报告：“食管新生物” 小活检组织，查见鳞状细胞癌。大小1.5cm。'
        quoted = '报告："食管新生物"小活检组织，查见鳞状细胞癌。'
        self.assertEqual(m.source_quote_span(quoted, source), source[:source.index('大小')])
        self.assertIsNone(m.source_quote_span('未查见鳞状细胞癌。', source))
        self.assertIsNone(m.source_quote_span('大小2.5cm。', source))
    def test_reused_tumor_id_fails(self):
        r = m.records_from_source(SOURCE)[0]
        out = step(r, [action(r)])
        ledger = m.apply_step(m.empty_ledger(), out, r)
        with self.assertRaisesRegex(m.TechnicalFailure, 'create_existing_tumor'):
            m.validate_step(out, ledger, r, {r['record_id']: r})

    def test_unresolved_relationship_is_a_clinical_audit_not_technical_failure(self):
        r = m.records_from_source(SOURCE)[0]
        output = step(r, [action(r), action(r, tid='Z2')])
        output['relations'] = [dict(tumor_a='Z1', tumor_b='Z2', relation='independent_primary',
                                   basis='unresolved', support=[], opposition=[], reason='Uncertain.',
                                   missing_information='Independent origin not established.')]
        self.assertEqual(m.validate_step(output, m.empty_ledger(), r, {r['record_id']: r}), output)

    def test_enum_status_is_not_treatment_state(self):
        r = m.records_from_source(SOURCE)[0]
        out = step(r, [action(r, status='treated')])
        with self.assertRaisesRegex(m.TechnicalFailure, 'schema_enum'):
            m.validate_step(out, m.empty_ledger(), r, {r['record_id']: r})

    def test_document_proxy_date_is_explicit_and_sourced(self):
        r = m.records_from_source(SOURCE)[0]
        out = step(r, [action(r)])
        out['actions'][0].update(diagnosis_date_text='2021-01-01', diagnosis_date_basis='document_date_proxy')
        self.assertEqual(m.validate_step(out, m.empty_ledger(), r, {r['record_id']: r}), out)
        out['actions'][0]['diagnosis_date_text'] = '1999-01-01'
        m.validate_step(out, m.empty_ledger(), r, {r['record_id']: r})
        self.assertTrue(m.step_review_issues(out, r, {r['record_id']: r}))

    def test_empty_proxy_date_is_uncertainty_not_technical_failure(self):
        r = m.records_from_source(SOURCE)[0]
        output = step(r, [action(r)])
        output['actions'][0]['diagnosis_date_basis'] = 'document_date_proxy'
        self.assertEqual(m.validate_step(output, m.empty_ledger(), r, {r['record_id']: r}), output)

    def test_positive_requires_two_valid_ids(self):
        ledger = m.empty_ledger()
        r = m.records_from_source(SOURCE)[0]
        ledger = m.apply_step(ledger, step(r, [action(r)]), r)
        final = dict(is_spc=True, SPC_type=2, Evidence_level='A', reason='测试', index_tumor_id='Z1',
                     second_primary_tumor_id='Z1', review_required=False, uncertainty_summary='')
        m.validate_final(final, ledger)
        self.assertEqual(m.final_review_issues(final, ledger)[0]['code'], 'invalid_clinical_spc_pair')

    def test_mock_full_run_resume_and_csv_exports(self):
        records = m.records_from_source(SOURCE)
        outputs = [step(records[0], [action(records[0], status='in_situ_or_hgin_only')]),
                   step(records[1], [action(records[1], status='confirmed_malignancy', kind='update')]),
                   step(records[2], [action(records[2], tid='Z2')]),
                   step(records[2], [action(records[2], tid='Z2')]),
                   dict(is_spc=False, SPC_type=0, Evidence_level='A', reason='肺结节未定性。',
                        index_tumor_id='Z1', second_primary_tumor_id='', review_required=True,
                        uncertainty_summary='肺结节性质待定。')]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            checkpoint = root / 'cases' / (m.digest('SYNTHETIC_1')[:24] + '.json')
            client = Fake(outputs)
            state = m.process_case('SYNTHETIC_1', SOURCE, client, checkpoint)
            self.assertEqual(state['status'], 'classified_flagged')
            self.assertEqual(len(client.calls), 5)  # one bounded coverage review, no full pre-extraction
            self.assertEqual(len(state['steps']), 3)
            m.export_results(root)
            for name in ['predictions.csv', 'tumor_events.csv', 'tumor_summary.csv', 'tumor_relations.csv']:
                self.assertTrue((root / name).exists())
            resumed = Fake([])
            m.process_case('SYNTHETIC_1', SOURCE, resumed, checkpoint)
            self.assertEqual(resumed.calls, [])



    def test_memory_does_not_mutate_previous_state(self):
        r = m.records_from_source(SOURCE)[0]
        ledger = m.empty_ledger()
        before = copy.deepcopy(ledger)
        m.apply_step(ledger, step(r, [action(r)]), r)
        self.assertEqual(ledger, before)


if __name__ == '__main__':
    unittest.main()
