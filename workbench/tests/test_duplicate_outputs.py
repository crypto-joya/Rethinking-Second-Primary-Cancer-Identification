"""Only fully identical objects may be merged; never choose a clinical result."""
import copy,json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import app,engine
from recover_duplicate_outputs import recover_run

FINAL=dict(is_spc=True,SPC_type=2,Evidence_level='A',reason='虚构软件测试：两个独立原发。')
RAW=json.dumps(FINAL,ensure_ascii=False)+'\n\n```json\n'+json.dumps(FINAL,ensure_ascii=False,indent=2)+'\n```'
MIXED=json.dumps(FINAL,ensure_ascii=False)+'\n\nAdditional narrative explanation.\n\n```json\n'+json.dumps(FINAL,ensure_ascii=False)+'\n```'


class DuplicateOutputTests(unittest.TestCase):
    def test_identical_fenced_output_is_losslessly_merged(self):
        value,meta=engine.parse_json_details(RAW)
        self.assertEqual(value,FINAL)
        self.assertEqual(meta,dict(json_object_count=2,identical_duplicates_removed=1))

    def test_whitespace_and_key_order_are_presentation_only(self):
        different_order=dict(reversed(list(FINAL.items())))
        raw=json.dumps(FINAL)+'\n```json\n'+json.dumps(different_order,indent=4)+'\n```\n'+json.dumps(FINAL)
        value,meta=engine.parse_json_details(raw)
        self.assertEqual(value,FINAL);self.assertEqual(meta['identical_duplicates_removed'],2)

    def test_any_field_difference_or_type_difference_is_rejected(self):
        for other in [dict(FINAL,is_spc=False),dict(FINAL,SPC_type=1),dict(FINAL,Evidence_level='B'),
                      dict(FINAL,reason='另一段理由'),dict(FINAL,is_spc=1),dict(FINAL,extra=True)]:
            with self.subTest(other=other):
                with self.assertRaises(engine.RunError):engine.parse_json(json.dumps(FINAL)+'\n'+json.dumps(other))

    def test_trailing_prose_is_not_silently_discarded(self):
        with self.assertRaises(engine.RunError):engine.parse_json(RAW+'\nBut my final conclusion is different.')

    def test_identical_objects_with_interstitial_prose_are_preserved_and_flagged(self):
        value,meta=engine.parse_json_details(MIXED)
        self.assertEqual(value,FINAL)
        self.assertEqual(meta['identical_duplicates_removed'],1)
        self.assertTrue(meta['requires_output_review'])
        self.assertEqual(meta['presentation_text_sha256'],engine.sha('Additional narrative explanation.'))

    def test_conflicting_or_malformed_objects_in_prose_are_not_skipped(self):
        first=json.dumps(FINAL)
        for bad in ['{"is_spc": false,', '{"is_spc": true, "is_spc": false}',
                    json.dumps(dict(FINAL, reason='different')), '[{"unrelated": true}]',
                    '{"nested":'+json.dumps(FINAL)+'}']:
            with self.subTest(bad=bad),self.assertRaises(engine.RunError):
                engine.parse_json(first+'\nExplanation\n'+bad+'\n'+first)

    def test_braces_in_reason_and_windows_fences_remain_valid(self):
        value=dict(FINAL,reason='Synthetic quoted {braces} and [markers].')
        raw=json.dumps(value)+'\r\n```json\r\n'+json.dumps(value)+'\r\n```'
        actual,meta=engine.parse_json_details(raw)
        self.assertEqual(actual,value)
        self.assertNotIn('requires_output_review',meta)

    def test_presentation_text_does_not_change_structured_classification(self):
        raw=json.dumps(FINAL)+'\nThe narrative could contradict this result.\n'+json.dumps(FINAL)
        value,meta=engine.parse_json_details(raw)
        result=engine.with_output_format_review(dict(final=value,review_required=False),
            [dict(stage='synthetic',output_parsing=meta)])
        self.assertEqual(result['final'],FINAL)
        self.assertTrue(result['review_required'])
        self.assertTrue(result['output_format_review']['required'])

    def test_request_audit_preserves_raw_output_and_records_duplicate_count(self):
        logs=[]
        class API:
            def request(self,path,payload=None,timeout=None):
                if path=='/api/show':return dict(template='<|im_start|>',model_info={'tokenizer.ggml.model':'gpt2'})
                return dict(done=True,done_reason='stop',prompt_eval_count=100,eval_count=50,response=RAW)
        cfg=app.validate_config(dict(method='E0',model='test:local'))
        client=engine.Inference(API(),cfg,logs.append)
        self.assertEqual(client.generate('test:local','Synthetic software test. '*20,'test'),FINAL)
        self.assertEqual(client.stages[0]['output_parsing']['identical_duplicates_removed'],1)
        self.assertEqual(next(v for v in logs if v['kind']=='response')['response']['response'],RAW)
        self.assertEqual(next(v for v in logs if v['kind']=='output_normalization')['json_object_count'],2)

    def fixture(self,directory,raw=RAW):
        root=Path(directory);folder=root/'runs/original'
        cases=[dict(patient_id='SYNTHETIC_'+str(i),timeline_text='虚构病历。',original_chars=5,source_sha256=engine.sha('虚构病历。')) for i in range(2)]
        run=dict(id='original',status='completed',config=dict(method='E0'),file_name='synthetic.csv',total=2,cases=cases)
        app.atomic(folder/'run.json',run)
        app.atomic(folder/'cases/000000.json',dict(status='success',final=FINAL))
        prompt='Synthetic prompt'
        stage=dict(input_verified=True,output_truncated=False,prompt_sha256=engine.sha(prompt),rendered_prompt_sha256='a'*64,capacity_tokens=100)
        app.atomic(folder/'cases/000001.json',dict(status='failure',error='模型未返回有效JSON；本例没有SPC结论。',stages=[stage]))
        (folder/'raw').mkdir()
        request=dict(kind='request',prompt=prompt,prompt_sha256=stage['prompt_sha256'],rendered_prompt_sha256=stage['rendered_prompt_sha256'])
        response=dict(kind='response',response=dict(response=raw,done=True,done_reason='stop',prompt_eval_count=100))
        (folder/'raw/000001.jsonl').write_text(json.dumps(request)+'\n'+json.dumps(response)+'\n')
        return folder

    def test_recovery_clones_complete_batch_without_changing_original(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=self.fixture(directory)
            before={str(f.relative_to(folder)):f.read_bytes() for f in folder.rglob('*') if f.is_file()}
            summary=recover_run(directory,'original')
            self.assertEqual(summary['changed_cases'],1);self.assertEqual(summary['inference_calls'],0)
            target=Path(directory)/'runs'/summary['run_id']
            self.assertEqual((target/'cases/000000.json').read_bytes(),before['cases/000000.json'])
            value=json.loads((target/'cases/000001.json').read_text())
            self.assertEqual(value['final'],FINAL);self.assertEqual(value['status'],'success')
            self.assertEqual(value['recovery']['identical_duplicates_removed'],1)
            self.assertEqual(before,{str(f.relative_to(folder)):f.read_bytes() for f in folder.rglob('*') if f.is_file()})

    def test_conflicting_archived_output_does_not_create_recovery_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            self.fixture(directory,json.dumps(FINAL)+'\n'+json.dumps(dict(FINAL,reason='Conflicting explanation.')))
            with self.assertRaises(engine.RunError):recover_run(directory,'original')
            self.assertEqual([f.name for f in (Path(directory)/'runs').iterdir()],['original'])

    def test_mixed_response_recovery_retains_raw_log_and_review_requirement(self):
        with tempfile.TemporaryDirectory() as directory:
            original=self.fixture(directory,MIXED)
            raw_before=(original/'raw/000001.jsonl').read_bytes()
            summary=recover_run(directory,'original')
            target=Path(directory)/'runs'/summary['run_id']
            result=json.loads((target/'cases/000001.json').read_text())
            self.assertEqual(result['final'],FINAL)
            self.assertTrue(result['output_format_review']['required'])
            self.assertTrue(result['review_required'])
            self.assertEqual((target/'raw/000001.jsonl').read_bytes(),raw_before)
            self.assertEqual(json.loads((original/'cases/000001.json').read_text())['status'],'failure')


if __name__=='__main__':unittest.main()
