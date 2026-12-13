"""Synthetic H0 and H1 output protocol tests, without clinical labels or live models."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import app
import engine
from vendor import h0_runtime as runtime
from test_versioned_pipelines import client, case, config
from recover_h0_outputs import recover_run

EXTRACTED={'tumors':[dict(site='食管',histology='鳞状细胞癌',date='',evidence='同一食管病灶活检鳞状细胞癌。')]}
FINAL=dict(is_spc=False,SPC_type=0,Evidence_level='A',reason='Synthetic output.')
EMPTY=dict(is_spc=False,SPC_type=0,Evidence_level='',reason='No tumor events extracted.')


class HybridRuntimeTests(unittest.TestCase):
    def test_empty_extraction_keeps_negative_and_does_not_impute_grade(self):
        for method in ('H0', 'H1'):
            with self.subTest(method=method):
                inference,api=client(method,[{'tumors':[]},EMPTY])
                value=engine.process_case(case(),config(method),inference)
                self.assertEqual(value['final'],EMPTY)
                self.assertEqual(value['grade_status'],'unavailable')
                self.assertTrue(value['review_required'])
                self.assertEqual(len(api.calls),2)
                self.assertTrue(all('format' not in call for call in api.calls))
                self.assertEqual('STUDY CRITERIA' in api.calls[1]['prompt'], method == 'H1')

    def test_positive_decision_is_retained_with_missing_auxiliary_fields(self):
        for method in ('H0', 'H1'):
            with self.subTest(method=method):
                inference,api=client(method,[EXTRACTED,dict(is_spc=True,SPC_type=2)])
                result=engine.process_case(case(),config(method),inference)
                self.assertEqual(result['final'],dict(is_spc=True,SPC_type=2,Evidence_level='',reason=''))
                self.assertEqual(result['grade_status'],'unavailable')
                self.assertIn('未返回判断理由',result['uncertainty_summary'])
                self.assertEqual(len(api.calls),2)

    def test_malformed_quotes_get_one_unconstrained_retry(self):
        for method in ('H0', 'H1'):
            with self.subTest(method=method):
                inference,api=client(method,['{"tumors":[{"evidence":""bad"}]}',EXTRACTED,FINAL])
                result=engine.process_case(case(),config(method),inference)
                self.assertEqual(result['final'],FINAL)
                self.assertEqual(len(api.calls),3)
                self.assertIn('OUTPUT PROTOCOL RETRY',api.calls[1]['prompt'])
                self.assertEqual(result['technical_recovery']['extraction']['attempts'][1]['accepted'],True)
                self.assertTrue(all('format' not in call for call in api.calls))

    def test_second_duplicate_abort_deduplicates_and_marks_incomplete(self):
        for method in ('H0', 'H1'):
            with self.subTest(method=method):
                first=EXTRACTED['tumors'][0]
                other=dict(first,date='2000-01-01')

                class DuplicateResponses:
                    stages=[]
                    def __init__(self):
                        self.prompts=[]
                    def generate(self,model,prompt,stage,source_chars):
                        self.prompts.append(prompt)
                        if stage.startswith('肿瘤事件提取'):
                            error=engine.RunError('提取结果出现完全重复的事件；本次生成已停止。')
                            error.duplicate_extraction_prefix=[first,other,dict(first,index=3)]
                            raise error
                        return FINAL

                inference=DuplicateResponses()
                result=engine.process_case(case(),config(method),inference)
                self.assertEqual(result['tumors'],[first,other])
                self.assertEqual(result['extraction_deduplication']['duplicates_removed'],1)
                self.assertEqual(result['final'],FINAL)
                self.assertTrue(result['extraction_incomplete'])
                self.assertTrue(result['review_required'])
                self.assertTrue(result['technical_recovery']['extraction']['attempts'][1]['partial_extraction_used'])
                self.assertIn('OUTPUT PROTOCOL RETRY',inference.prompts[1])
                self.assertEqual(len(inference.prompts),3)

    def test_truncated_extraction_is_not_salvaged_and_has_one_retry_limit(self):
        class Broken:
            def __init__(self):self.calls=0
            def generate(self,*args):
                self.calls+=1
                raise engine.RunError('模型输出达到长度上限；本例按失败保存，不生成SPC结论。')
        broken=Broken()
        with self.assertRaises(engine.RunError) as caught:
            runtime.generate_step(broken,'synthetic','prompt','肿瘤事件提取',100,runtime.validate_extraction,recover_duplicate_prefix=True)
        self.assertEqual(broken.calls,2)
        self.assertEqual(len(caught.exception.partial_result['technical_recovery']['attempts']),2)

    def test_input_integrity_failure_never_retries(self):
        class Broken:
            def generate(self,*args):raise engine.RunError('服务端输入token数与本地精确计数不一致，无法确认完整读取。')
        with self.assertRaises(engine.RunError) as caught:
            runtime.generate_step(Broken(),'synthetic','prompt','肿瘤事件提取',100,runtime.validate_extraction)
        self.assertEqual(len(caught.exception.partial_result['technical_recovery']['attempts']),1)

    def test_worker_separates_missing_grade_from_inference_failure(self):
        for method in ('H0', 'H1'):
            with self.subTest(method=method):
                with tempfile.TemporaryDirectory() as directory:
                    work=app.Workbench(directory);cfg=config(method)
                    work.runs['synthetic']=dict(id='synthetic',config=cfg,cases=[case()],status='running')
                    with patch.object(app,'process_case',return_value=dict(final=EMPTY,grade_status='unavailable',review_required=True)),patch.object(app,'Ollama'):
                        work.worker('synthetic')
                    saved=json.loads(work.case_path('synthetic',0).read_text())
                    self.assertEqual(saved['status'],'grade_unavailable')
                    self.assertEqual(saved['final']['Evidence_level'],'')

    def test_archived_grade_recovery_preserves_original_and_other_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)/'runs/original';source='Synthetic source.'
            cases=[dict(patient_id='SYNTHETIC_'+str(i),timeline_text=source,source_sha256=engine.sha(source)) for i in range(3)]
            app.atomic(folder/'run.json',dict(id='original',status='completed',config=dict(method='H0'),cases=cases,total=3,file_name='synthetic.csv'))
            app.atomic(folder/'cases/000000.json',dict(status='success',final=FINAL))
            stages=[dict(stage=name,input_verified=True,output_truncated=False,prompt_sha256=engine.sha(name),rendered_prompt_sha256=name,capacity_tokens=100) for name in ['extract','reason']]
            app.atomic(folder/'cases/000001.json',dict(status='failure',error='证据等级或判断理由缺失。',stages=stages))
            app.atomic(folder/'cases/000002.json',dict(status='failure',error='truncated'))
            entries=[]
            for stage,output in zip(stages,[{'tumors':[]},EMPTY]):
                entries.extend([dict(kind='request',prompt=stage['stage'],prompt_sha256=stage['prompt_sha256'],rendered_prompt_sha256=stage['rendered_prompt_sha256']),dict(kind='response',response=dict(done=True,done_reason='stop',prompt_eval_count=100,response=json.dumps(output)))])
            (folder/'raw').mkdir();(folder/'raw/000001.jsonl').write_text('\n'.join(json.dumps(x) for x in entries))
            before={str(p.relative_to(folder)):p.read_bytes() for p in folder.rglob('*') if p.is_file()}
            result=recover_run(directory,'original');target=Path(directory)/'runs'/result['run_id']
            self.assertEqual(result['changed_cases'],1)
            self.assertEqual(result['inference_calls'],0)
            self.assertEqual(json.loads((target/'cases/000001.json').read_text())['status'],'grade_unavailable')
            self.assertEqual((target/'cases/000002.json').read_bytes(),before['cases/000002.json'])
            self.assertEqual(before,{str(p.relative_to(folder)):p.read_bytes() for p in folder.rglob('*') if p.is_file()})


if __name__=='__main__':unittest.main()
