"""Synthetic transport tests; no clinical records or real model calls."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import subprocess
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import app
import engine
import pipelines as p
from vendor import iterative_mechanism as iterative

SOURCE='【2021-01-01】\n食管活检高级别上皮内瘤变。\n【2021-02-01】\n同一食管病灶活检鳞状细胞癌。'
FINAL=dict(is_spc=False,SPC_type=0,Evidence_level='A',reason='同一食管病灶的诊断更新。')


def config(method):
    return app.validate_config(dict(method=method,model='synthetic:local',extract_model='synthetic:extract',
        options=dict(num_ctx=262144,num_predict=8192)))


def case(source=SOURCE):
    return dict(patient_id='SYNTHETIC',timeline_text=source,original_chars=len(source),source_sha256=engine.sha(source))


class API:
    def __init__(self,outputs): self.outputs=iter(outputs);self.calls=[]
    def request(self,path,payload=None,timeout=None):
        if path=='/api/show':
            return dict(template='<|im_start|>',capabilities=['completion'],model_info={'tokenizer.ggml.model':'gpt2'})
        self.calls.append(payload)
        value=next(self.outputs)
        if isinstance(value,Exception): raise value
        return dict(done=True,done_reason='stop',prompt_eval_count=100,eval_count=50,
                    response=value if isinstance(value,str) else json.dumps(value,ensure_ascii=False))


def client(method,outputs,directory=None):
    api=API(outputs)
    inference=engine.Inference(api,config(method),lambda _:None)
    if directory:
        inference.case_directory=Path(directory)
        inference.stage_checkpoint=Path(directory)/'stages.json'
    return inference,api


def timeline_outputs():
    records=p.chronology.records_from_source(SOURCE)
    outputs=[]
    for index,record in enumerate(records):
        catalog=p.chronology.evidence_catalog(p.chronology.empty_ledger(),record)
        ref=next(eid for eid,q in catalog.items() if '活检' in q['quote'])
        action=dict(tumor_id='Z1',action='create' if index==0 else 'update',merged_from=[],
            record_relation='diagnostic_update',site='食管',histology='高级别上皮内瘤变' if index==0 else '鳞状细胞癌',
            current_status='in_situ_or_hgin_only' if index==0 else 'confirmed_malignancy',tumor_type='primary',
            type_basis='model_inference',diagnosis_date_text='',diagnosis_date_basis='unknown',Evidence_level='A',
            change_summary='病理诊断更新。',evidence=[ref])
        outputs.append(dict(record_id=record['record_id'],assessment='记录审核。',actions=[action],relations=[]))
    outputs.append(dict(FINAL,index_tumor_id='Z1',second_primary_tumor_id='',review_required=False,uncertainty_summary=''))
    return outputs


def single_output():
    outputs=timeline_outputs()
    events=[]
    for value in outputs[:-1]:
        action=copy.deepcopy(value['actions'][0])
        action.pop('action');action.pop('merged_from')
        events.append(dict(action,record_id=value['record_id']))
    tumor=copy.deepcopy(events[-1]);tumor.pop('record_id');tumor.pop('record_relation');tumor.pop('change_summary')
    return dict(events=events,tumors=[dict(tumor,merged_into='')],relations=[],final=outputs[-1])


class VersionedTests(unittest.TestCase):
    def test_pipeline_module_can_load_without_engine_import_order(self):
        result=subprocess.run([sys.executable,'-c','import pipelines; print(pipelines.single.VERSION)'],
            cwd=engine.ROOT,capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(result.stdout.strip(),'4.2.6')

    def test_source_versions_and_hashes(self):
        expected={'RULE_BASED':'v5r','E0':'v5r','E1':'v5r','H0':'v5r','H1':'v5r','ITERATIVE':'v1.1.0','TIMELINE_V2':'v2.2.1','TIMELINE':'v4.2.6'}
        self.assertEqual({k:v['version'] for k,v in p.VERSIONS.items()},expected)
        for key in expected:
            p.verify_sources(key)
            self.assertEqual(engine.METHOD_MAP[key]['version'],p.source_version(key)['version'])
        self.assertEqual(p.verify_sources('TIMELINE_V2')['version'], 'v2.2.0')
        self.assertEqual(p.verify_sources('TIMELINE_V2', True)['version'], 'v2.2.1')

    def test_extracted_clinical_functions_match_original_ast(self):
        for method,module,names in [
            ('E0',engine.MODULES['E0'],['build_prompt']),('E1',engine.MODULES['E1'],['build_prompt']),
            ('H0',engine.MODULES['H0'],['extract_prompt','reasoning_prompt']),
            ('H1',engine.MODULES['H1'],['extract_prompt','reasoning_prompt']),
            ('ITERATIVE',iterative,['extract_prompt','reasoning_prompt','process_reasoning','priority_review_checks','reflection_prompt'])]:
            original=ast.parse((p.SOURCES/p.VERSIONS[method]['source']).read_text())
            generated=ast.parse(Path(module.__file__).read_text())
            for name in names:
                a=next(n for n in original.body if isinstance(n,ast.FunctionDef) and n.name==name)
                b=next(n for n in generated.body if isinstance(n,ast.FunctionDef) and n.name==name)
                self.assertEqual(ast.dump(a),ast.dump(b),(method,name))

    def test_all_four_baselines_use_latest_prompts_and_correct_models(self):
        extracted={'tumors':[dict(site='食管',histology='鳞状细胞癌',date='',evidence='同一食管病灶活检鳞状细胞癌。')]}
        for method in ['E0','E1','H0','H1']:
            with self.subTest(method=method):
                inference,api=client(method,[FINAL] if method.startswith('E') else [extracted,FINAL])
                result=engine.process_case(case(),config(method),inference)
                self.assertEqual(result['final'],FINAL)
                self.assertEqual(len(api.calls),1 if method.startswith('E') else 2)
                if method.startswith('H'):
                    self.assertEqual(api.calls[0]['model'],'synthetic:extract')
                    self.assertNotIn('高级别上皮内瘤变',api.calls[1]['prompt'])

    def test_request_duration_is_kept_for_success_and_failed_model_calls(self):
        for output in [FINAL, engine.RunError('synthetic timeout')]:
            with self.subTest(failure=isinstance(output, Exception)):
                inference, api = client('E1', [output])
                with patch.object(engine.time, 'perf_counter', side_effect=[10.0, 12.75]):
                    if isinstance(output, Exception):
                        with self.assertRaisesRegex(engine.RunError, 'synthetic timeout'):
                            engine.process_case(case(), config('E1'), inference)
                    else:
                        engine.process_case(case(), config('E1'), inference)
                self.assertEqual(len(api.calls), 1)
                audit = inference.stages[0]
                self.assertEqual(audit['request_elapsed_seconds'], 2.75)
                self.assertGreaterEqual(audit['finished_at'], audit['started_at'])

    def test_iterative_priority_review_retains_negative_without_override(self):
        source='既往慢性淋巴细胞白血病CLL/SLL，治疗后未见复发。食管胃结合部癌全胃切除术后，胃癌与吻合口病灶待核查。'
        checks=iterative.priority_review_checks(source)
        self.assertEqual({c['rule_id'] for c in checks},{'SC_PRIORITY_HISTORY','SC_PRIORITY_JUNCTION','SC_PRIORITY_HEMATOLOGIC'})
        reason='\n'.join(c['rule_id']+' AGREE: 已核查，保持原判断。' for c in checks)
        final=dict(FINAL,reason=reason)
        inference,api=client('ITERATIVE',[{'tumors':[]},FINAL,final])
        with patch.object(iterative,'study_program_check',return_value=[]):
            result=engine.process_case(case(source),config('ITERATIVE'),inference)
        self.assertEqual(len(api.calls),3)
        self.assertFalse(result['final']['is_spc'])
        self.assertEqual(result['iterative_trace']['program_corrections'],0)
        self.assertEqual(result['iterative_trace']['revision_rounds'],1)
        self.assertNotIn('CLL/SLL',api.calls[1]['prompt'])
        self.assertIn('CLL/SLL',api.calls[2]['prompt'])

    def test_iterative_unaddressed_priority_exhausts_three_round_budget(self):
        source='既往慢性淋巴细胞白血病。食管癌。'
        inference,api=client('ITERATIVE',[{'tumors':[]},FINAL,FINAL,FINAL])
        with patch.object(iterative,'study_program_check',return_value=[]):
            result=engine.process_case(case(source),config('ITERATIVE'),inference)
        self.assertEqual(len(api.calls),4)
        self.assertEqual(result['iterative_trace']['stop_reason'],'advisory_prediction_budget_exhausted')
        self.assertTrue(result['review_required'])

    def test_chronological_calls_schema_progress_and_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            inference,api=client('TIMELINE_V2',timeline_outputs(),directory)
            result=engine.process_case(case(),config('TIMELINE_V2'),inference)
            self.assertEqual(len(api.calls),3)
            self.assertEqual(len(result['events']),2)
            self.assertEqual(result['events'][0]['current_status'],'in_situ_or_hgin_only')
            self.assertEqual(result['tumors'][0]['current_status'],'confirmed_malignancy')
            self.assertIn('PREVIOUS MEMORY',api.calls[1]['prompt'])
            self.assertNotIn('同一食管病灶',api.calls[0]['prompt'])
            self.assertIn('format',api.calls[0])
            self.assertEqual(p.records_covered(inference.stages,len(SOURCE)),len(SOURCE))
            self.assertLess(p.submitted_coverage(inference.stages,len(SOURCE)),len(SOURCE))
            self.assertTrue(Path(directory,'stages.json').exists())
            resumed,new_api=client('TIMELINE_V2',[],directory)
            resumed.stages=json.loads(Path(directory,'stages.json').read_text())
            same=engine.process_case(case(),config('TIMELINE_V2'),resumed)
            self.assertEqual(same['final'],result['final']);self.assertEqual(new_api.calls,[])

    def test_chronological_format_repair_uses_current_record_schema_and_scope(self):
        outputs=timeline_outputs()
        inference,api=client('TIMELINE_V2',['invalid json',*outputs])
        result=engine.process_case(case(),config('TIMELINE_V2'),inference)
        self.assertEqual(len(api.calls),4)
        self.assertEqual(inference.stages[1]['record_scope_span'],inference.stages[0]['record_scope_span'])
        self.assertEqual(api.calls[1]['format'],api.calls[0]['format'])
        self.assertFalse(result['final']['is_spc'])

    def test_evidence_loop_is_scoped_to_each_array_and_survives_chunk_boundaries(self):
        from vendor.extraction_normalization import RepetitionDetected
        from vendor.timeline_output import EvidenceLoopGuard
        a, b = 'E000000000001', 'E000000000002'
        guard = EvidenceLoopGuard()
        repeated = json.dumps(dict(evidence=[a, a]))
        for character in repeated + repeated:
            guard.feed(character)
        alternating = json.dumps(dict(evidence=[a, b, a, b, a]))
        with self.assertRaises(RepetitionDetected):
            for character in alternating:
                guard.feed(character)
        self.assertEqual(guard.audit()['repeated_id'], a)

    def test_chronological_evidence_loop_retries_only_current_record_once(self):
        from vendor.timeline_output import REPETITION_MESSAGE
        first, second, final = timeline_outputs()
        for recovered in (True, False):
            with self.subTest(recovered=recovered):
                error = engine.RunError(REPETITION_MESSAGE)
                tail = [second, final] if recovered else [engine.RunError(REPETITION_MESSAGE)]
                inference, api = client('TIMELINE_V2', [first, error, *tail])
                if recovered:
                    result = engine.process_case(case(), config('TIMELINE_V2'), inference)
                    self.assertFalse(result['final']['is_spc'])
                else:
                    with self.assertRaisesRegex(engine.RunError, REPETITION_MESSAGE):
                        engine.process_case(case(), config('TIMELINE_V2'), inference)
                self.assertEqual([s['stage'] for s in inference.stages[:3]], [
                    'chronological_R0001', 'chronological_R0002', 'chronological_R0002_output_retry_1'])
                self.assertEqual(api.calls[1]['format'], api.calls[2]['format'])
                self.assertEqual(len(api.calls), 4 if recovered else 3)

    def test_repeated_retry_recovers_action_and_continues(self):
        from vendor.timeline_output import REPETITION_MESSAGE
        first, second, final = timeline_outputs()
        ref = first['actions'][0]['evidence'][0]
        prefix = json.dumps(first).split('"evidence": [')[0] + '"evidence": [' + ','.join([json.dumps(ref)] * 3)
        error = engine.RunError(REPETITION_MESSAGE)
        error.partial_response = dict(response=prefix)
        error.repetition_audit = {}
        with tempfile.TemporaryDirectory() as directory:
            inference, api = client('TIMELINE_V2', [error, error, second, final], directory)
            result = engine.process_case(case(), config('TIMELINE_V2'), inference)
            self.assertEqual(len(api.calls), 4)
            self.assertEqual(len(result['events']), 2)
            self.assertTrue(result['extraction_incomplete'])
            self.assertTrue(result['review_required'])
            self.assertEqual(result['timeline_loop_recoveries'][0]['record_id'], 'R0001')
            self.assertFalse(result['final']['is_spc'])
            self.assertEqual(len(result['events'][0]['evidence']), 1)

    def test_single_call_exact_canonical_prompt_normalization_and_alias_display(self):
        value=single_output()
        for item in value['events']+value['tumors']:item['tumor_id']='Z001'
        value['final']['index_tumor_id']='Z001';value['tumors'][0]['merged_into']='Z001'
        inference,api=client('TIMELINE',[value])
        result=engine.process_case(case(),config('TIMELINE'),inference)
        self.assertEqual(len(api.calls),1)
        self.assertIn(p.single.patient_prompt(SOURCE),api.calls[0]['prompt'])
        self.assertEqual(result['tumors'][0]['tumor_display_id'],'Z1')
        self.assertEqual(result['final']['index_tumor_id'],'Z1')
        self.assertTrue(result['review_required'])
        self.assertIn('identifier_metadata_normalized_raw_preserved',result['program_flags'])

    def test_same_quote_only_highlights_referenced_record(self):
        source='【2021-01-01】\n食管癌。\n【2021-02-01】\n食管癌。'
        records,catalog=p.single.whole_catalog(source)
        ref=next(k for k,v in catalog.items() if v['record_id']=='R0002' and v['quote']=='食管癌。')
        value=single_output();value['events']=[];value['tumors'][0]['evidence']=[ref]
        inference,_=client('TIMELINE',[value])
        result=engine.process_case(case(source),config('TIMELINE'),inference)
        self.assertEqual(len(result['evidence']),1)
        self.assertGreaterEqual(result['evidence'][0]['start'],records[1]['start'])

    def test_partial_timeline_transport_failure_is_not_a_negative(self):
        with tempfile.TemporaryDirectory() as directory:
            work=app.Workbench(directory)
            run=dict(id='synthetic',status='running',config=config('TIMELINE_V2'),method=engine.METHOD_MAP['TIMELINE_V2'],
                cases=[case()],total=1,pause_requested=False)
            work.runs[run['id']]=run
            api=API([timeline_outputs()[0],engine.RunError('模拟网络失败')])
            with patch.object(app,'Ollama',return_value=api):work.worker(run['id'])
            result=json.loads(work.case_path(run['id'],0).read_text())
            self.assertEqual(result['status'],'failure');self.assertNotIn('final',result)
            self.assertEqual(result['truncation'],'catalog_representation')
            # Both original records were submitted, even though the second
            # transport response failed. Only one record entered memory.
            checkpoint=Path(directory)/'runs/synthetic/pipeline/000000/canonical_checkpoint.json'
            self.assertEqual(len(json.loads(checkpoint.read_text())['steps']),1)
            self.assertEqual(len(result['stages']),2)

    def test_coverage_union_deduplicates_repair_calls_and_flags_missing_records(self):
        stages=[dict(input_submitted=True,source_spans=[[0,4]],record_scope_span=[0,7]),
                dict(input_submitted=True,source_spans=[[0,4]],record_scope_span=[0,7])]
        self.assertEqual(p.submitted_coverage(stages,20),4)
        self.assertEqual(p.records_covered(stages,20),7)

    def test_capacity_block_on_later_date_records_partial_coverage(self):
        source=SOURCE+'\n【2022-01-01】\n'+('新增临床检查记录。'*12000)
        with tempfile.TemporaryDirectory() as directory:
            work=app.Workbench(directory)
            run=dict(id='partial',status='running',config=config('TIMELINE_V2'),method=engine.METHOD_MAP['TIMELINE_V2'],
                cases=[case(source)],total=1,pause_requested=False)
            # Distinct lines ensure this exceeds the context after catalog
            # deduplication. No third record request may reach the API.
            source=SOURCE+'\n【2022-01-01】\n'+''.join(f'第{i}次新增检查。' for i in range(14000))
            run['cases']=[case(source)];work.runs['partial']=run
            api=API(timeline_outputs()[:-1])
            with patch.object(app,'Ollama',return_value=api):work.worker('partial')
            result=json.loads(work.case_path('partial',0).read_text())
            self.assertEqual(result['status'],'failure');self.assertNotIn('final',result)
            self.assertEqual(result['truncation'],'partial_coverage')
            self.assertEqual(len(api.calls),2)
            self.assertEqual(len(result['events']),2)

    def test_timeline_clinical_inconsistency_stays_a_review_flag(self):
        outputs=timeline_outputs()
        outputs[-1].update(is_spc=True,SPC_type=0,index_tumor_id='Z0')
        outputs.append(dict(outputs[-1]))  # review can retain inconsistency, which stays flagged
        inference,_=client('TIMELINE_V2',outputs)
        result=engine.process_case(case(),config('TIMELINE_V2'),inference)
        self.assertTrue(result['final']['is_spc'])
        self.assertEqual(result['final']['SPC_type'],0)
        self.assertTrue(result['review_required']);self.assertTrue(result['program_flags'])

    def test_source_snapshot_and_export_pin_original_script_versions(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest=p.snapshot_sources(Path(directory)/'snapshot','ITERATIVE')
            self.assertEqual(manifest['version'],'v1.1.0')
            self.assertEqual(manifest['implementation_sha256'],p.implementation_fingerprint())
            work=app.Workbench(Path(directory)/'data')
            run=dict(id='test',config=config('ITERATIVE'),method=engine.METHOD_MAP['ITERATIVE'],cases=[case()],source_manifest=manifest)
            csv=app.export_csv(work,run).decode('utf-8-sig')
            self.assertIn('source_script',csv);self.assertIn('v1.1.0',csv);self.assertIn(manifest['sha256'],csv)

    def test_resume_refuses_old_script_without_contacting_model(self):
        with tempfile.TemporaryDirectory() as directory:
            work=app.Workbench(directory)
            work.runs['old']=dict(id='old',status='paused',config=config('E0'),cases=[],source_manifest={'implementation_sha256':'old'})
            with patch.object(app,'external_job',return_value=''),patch.object(app,'Ollama') as api:
                with self.assertRaisesRegex(engine.RunError,'脚本版本已更新'):work.control('old','resume')
                api.assert_not_called()


if __name__=='__main__':unittest.main()
