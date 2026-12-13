"""Raw DeepSeek request accounting includes the calibrated runtime BOS."""
import copy,json,sys,unittest,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import app,engine
from recover_token_counts import recover_run
from vendor.qwen_gguf_tokenizer import Tokenizer

FINAL=dict(is_spc=False,SPC_type=0,Evidence_level='B',reason='虚构分词测试。')
SOURCE='【2024-01-01】\n虚构示例：食管癌随访。'


class DeepSeekAPI:
    def __init__(self,delta=1,runtime='0.40.16',change=None):
        self.metadata=json.loads((engine.ROOT/'vendor/tokenizer_metadata.json').read_text())
        self.metadata['tokenizer.ggml.add_eos_token']=False
        if change:self.metadata.update(change)
        self.info=dict(template='<｜User｜>{{ .Prompt }}<｜Assistant｜>',model_info={k:v for k,v in self.metadata.items() if not isinstance(v,list)})
        self.encoder=Tokenizer(json.loads((engine.ROOT/'vendor/tokenizer_metadata.json').read_text()))
        self.delta,self.runtime,self.calls=delta,runtime,[]
    def request(self,path,payload=None,timeout=None):
        if path=='/api/version':return {'version':self.runtime}
        if path=='/api/show':
            return dict(self.info,model_info=self.metadata) if payload.get('verbose') else copy.deepcopy(self.info)
        self.calls.append(payload)
        return dict(done=True,done_reason='stop',prompt_eval_count=self.encoder.count(payload['prompt'])+self.delta,
                    eval_count=10,response=json.dumps(FINAL))


class DeepSeekRequestTests(unittest.TestCase):
    def client(self,api,num_ctx=131072):
        cfg=app.validate_config(dict(method='E1',model='deepseek-r1:32b',options=dict(num_ctx=num_ctx,num_predict=8192)))
        return engine.Inference(api,cfg,lambda _:None)

    def test_raw_bos_is_counted_before_strict_provider_verification(self):
        api=DeepSeekAPI();client=self.client(api)
        self.assertEqual(client.generate('deepseek-r1:32b',SOURCE,'完整病历判断',len(SOURCE)),FINAL)
        stage=client.stages[0]
        self.assertEqual(stage['capacity_tokens'],stage['rendered_text_tokens']+1)
        self.assertEqual(stage['automatic_bos_tokens'],1)
        self.assertEqual(stage['capacity_tokens'],stage['prompt_eval_count'])
        self.assertTrue(stage['input_verified']);self.assertFalse(stage['source_truncated'])
        self.assertTrue(api.calls[0]['raw']);self.assertEqual(api.calls[0]['prompt'].count('<｜begin▁of▁sentence｜>'),1)

    def test_remaining_one_token_mismatch_still_fails(self):
        for delta in [0,2,-1]:
            with self.subTest(delta=delta):
                client=self.client(DeepSeekAPI(delta=delta))
                with self.assertRaisesRegex(engine.RunError,'输入token数与本地精确计数不一致'):
                    client.generate('deepseek-r1:32b',SOURCE,'test',len(SOURCE))
                self.assertFalse(client.stages[0]['input_verified'])

    def test_bos_is_included_at_exact_context_boundary(self):
        api=DeepSeekAPI()
        rendered,_=engine.render_prompt(SOURCE,api.info)
        needed=api.encoder.count(rendered)+1+8192
        for context,allowed in [(needed,True),(needed-1,False)]:
            api=DeepSeekAPI();client=self.client(api,context)
            if allowed:client.generate('deepseek-r1:32b',SOURCE,'test')
            else:
                with self.assertRaisesRegex(engine.RunError,'容量不足'):client.generate('deepseek-r1:32b',SOURCE,'test')
            self.assertEqual(len(api.calls),int(allowed))

    def test_unknown_runtime_does_not_claim_calibrated_exact_count(self):
        client=self.client(DeepSeekAPI(runtime='different-runtime'))
        client.generate('deepseek-r1:32b',SOURCE,'test')
        self.assertEqual(client.stages[0]['token_measurement'],'conservative_utf8_upper_bound')
        self.assertFalse(client.stages[0]['input_verified'])

    def test_changed_bos_eos_metadata_is_not_accepted_as_exact(self):
        for change in [{'tokenizer.ggml.add_bos_token':False},{'tokenizer.ggml.bos_token_id':151643},{'tokenizer.ggml.add_eos_token':True}]:
            with self.subTest(change=change):
                client=self.client(DeepSeekAPI(change=change));client.generate('deepseek-r1:32b',SOURCE,'test')
                self.assertFalse(client.stages[0]['tokenizer_verified'])

    def test_saved_live_synthetic_probe_counts_match_metadata_policy(self):
        proof=json.loads((engine.ROOT/'vendor/deepseek_raw_request_calibration.json').read_text())
        encoder=Tokenizer(engine.ROOT/'vendor/tokenizer_metadata.json')
        for check in proof['checks']:
            self.assertEqual(encoder.count(check['prompt'])+proof['automatic_bos_tokens'],check['provider'])

    def recovery_fixture(self,directory,delta=1):
        api=DeepSeekAPI()
        api.inventory=lambda:dict(version=api.runtime,models=[dict(name='deepseek-r1:32b',digest='synthetic-digest')])
        cfg=app.validate_config(dict(method='E1',model='deepseek-r1:32b',options=dict(num_ctx=131072,num_predict=8192)))
        cfg.pop('experience_cards');cfg.pop('experience_sha256');cfg['use_builtin_experience']=True
        case=dict(patient_id='SYNTHETIC',timeline_text=SOURCE,original_chars=len(SOURCE),source_sha256=engine.sha(SOURCE))
        run=dict(id='original',status='paused',config=cfg,method=engine.METHOD_MAP['E1'],file_name='synthetic.csv',
            app_version='0.2.0',cases=[case],total=1,model_info=[dict(name=cfg['model'],digest='synthetic-digest',template_sha256=engine.sha(api.info['template']))])
        folder=Path(directory)/'runs/original';app.atomic(folder/'run.json',run)
        prompt=engine.e1_prompts.build_prompt(SOURCE);rendered,_=engine.render_prompt(prompt,api.info)
        count=api.encoder.count(rendered)
        result=dict(status='failure',error='服务端输入token数与本地精确计数不一致，无法确认完整读取。',
            patient_id='SYNTHETIC',stages=[dict(capacity_tokens=count,source_truncated=None,input_verified=False)],elapsed=2)
        app.atomic(folder/'cases/000000.json',result)
        request=dict(kind='request',prompt=prompt,prompt_sha256=engine.sha(prompt),rendered_prompt_sha256=engine.sha(rendered))
        response=dict(kind='response',response=dict(done=True,done_reason='stop',prompt_eval_count=count+delta,eval_count=10,response=json.dumps(FINAL)))
        (folder/'raw').mkdir();(folder/'raw/000000.jsonl').write_text(json.dumps(request)+'\n'+json.dumps(response)+'\n')
        return api,folder

    def test_archive_recovery_preserves_original_and_makes_no_inference_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            api,folder=self.recovery_fixture(directory)
            before={f.relative_to(folder):f.read_bytes() for f in folder.rglob('*') if f.is_file()}
            recovered=recover_run(directory,'original',api)
            self.assertEqual(api.calls,[]);self.assertEqual(recovered['inference_calls'],0)
            target=Path(directory)/'runs'/recovered['run_id']
            result=json.loads((target/'cases/000000.json').read_text());run=json.loads((target/'run.json').read_text())
            self.assertEqual(result['final'],FINAL);self.assertEqual(result['status'],'success')
            self.assertEqual(result['stages'][0]['automatic_bos_tokens'],1)
            self.assertFalse(run['config']['use_builtin_experience'])
            self.assertTrue(run['recovery']['requested_config']['use_builtin_experience'])
            self.assertEqual(before,{f.relative_to(folder):f.read_bytes() for f in folder.rglob('*') if f.is_file()})

    def test_recovery_rejects_unexplained_discrepancy_without_publishing_a_run(self):
        with tempfile.TemporaryDirectory() as directory:
            api,_=self.recovery_fixture(directory,delta=2)
            with self.assertRaises(engine.RunError):recover_run(directory,'original',api)
            self.assertEqual([p.name for p in (Path(directory)/'runs').iterdir()],['original'])

    def test_recovery_keeps_conflicting_json_output_as_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            api,folder=self.recovery_fixture(directory)
            file=folder/'raw/000000.jsonl'
            entries=[json.loads(line) for line in file.read_text().splitlines()]
            entries[1]['response']['response']=json.dumps(FINAL)+'\n'+json.dumps(dict(FINAL,reason='Different reason; must not be silently selected.'))
            file.write_text('\n'.join(json.dumps(entry) for entry in entries)+'\n')
            recovered=recover_run(directory,'original',api)
            self.assertEqual(recovered['recovered'],0);self.assertEqual(recovered['remaining_failures'],1)
            result=json.loads((Path(directory)/'runs'/recovered['run_id']/'cases/000000.json').read_text())
            self.assertEqual(result['status'],'failure');self.assertNotIn('final',result)
            self.assertTrue(result['stages'][0]['input_verified'])


if __name__=='__main__':unittest.main()
