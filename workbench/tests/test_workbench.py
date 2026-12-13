import copy
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app
import engine
import restart_workbench

SOURCE = '【2023-01-01】\n既往肺癌。\n【2024-01-01】\n🙂食管活检：鳞状细胞癌。'
FINAL = dict(is_spc=True, SPC_type=1, Evidence_level='A', reason='既往肺癌与食管癌为独立诊断。')
# Relevant fields from the locally saved gemma4:31b /api/show record.
GEMMA4 = dict(template='{{ .Prompt }}', renderer='gemma4-large', parser='gemma4',
    template_source='renderer_parser', details=dict(family='gemma4', format='safetensors', runner='mlx'),
    capabilities=['completion','thinking'], thinking=dict(values=[False,True],default=True),
    model_info={'general.architecture':'gemma4','gemma4.context_length':262144})


def config(method='E1_UI'):
    return app.validate_config(dict(method=method, model='test:local', options=dict(num_ctx=32768, num_predict=8192)))


class FakeInference:
    def __init__(self, values):
        self.values = iter(values)
        self.calls = []

    def generate(self, model, prompt, stage, source_chars=0, schema=None):
        self.calls.append((stage, prompt, source_chars))
        return next(self.values)


class Tests(unittest.TestCase):
    def test_auto_context_follows_each_stage_model_and_respects_manual_input(self):
        class Api:
            def __init__(self):
                self.payloads = []

            def request(self, path, payload=None, timeout=None):
                if path == '/api/show':
                    limit = 131072 if payload['model'] == 'deepseek-r1:32b' else 32768
                    return dict(template='{{ .Prompt }}', details=dict(family='qwen3_5'),
                                model_info={'qwen3_5.context_length': limit})
                if path == '/api/version':
                    return {'version': '0.40.16'}
                self.payloads.append(payload)
                return dict(done=True, done_reason='stop', prompt_eval_count=20, eval_count=5,
                            response=json.dumps(FINAL))

        cfg = app.validate_config(dict(method='H1', model='deepseek-r1:32b', extract_model='qwen2.5:14b'))
        api = Api()
        client = engine.Inference(api, cfg, lambda _: None)
        client.generate('qwen2.5:14b', SOURCE, '肿瘤事件提取')
        client.generate('deepseek-r1:32b', SOURCE, '基于提取结果判断')
        self.assertEqual([p['options']['num_ctx'] for p in api.payloads], [32768, 131072])
        self.assertTrue(all(not p['truncate'] and not p['shift'] for p in api.payloads))
        cfg = app.validate_config(dict(method='TIMELINE', model='deepseek-r1:32b', options={'num_ctx': 65536}))
        engine.Inference(api, cfg, lambda _: None).generate('deepseek-r1:32b', SOURCE, 'timeline_single_call')
        self.assertEqual(api.payloads[-1]['options']['num_ctx'], 65536)

    def test_case_library_retrieves_all_matching_entries_for_extraction_and_judgment(self):
        class Api:
            def __init__(self):
                self.prompts = []

            def request(self, path, payload=None, timeout=None):
                if path == '/api/show':
                    return copy.deepcopy(GEMMA4)
                if path == '/api/version':
                    return {'version': '0.40.16'}
                self.prompts.append(payload['prompt'])
                result = {'tumors': []} if len(self.prompts) in (1, 3) else FINAL
                return dict(done=True, done_reason='stop', prompt_eval_count=50, eval_count=5,
                            response=json.dumps(result))

        case = dict(id='LEUKEMIA-001', source_case='SYNTHETIC-REFERENCE', keywords=['白血病'],
                    lesson='核对病历中的血液肿瘤诊断。')
        existing = app.validate_config(dict(method='H1', model='gemma4:31b', experience_cards=[case]))
        supplemental = [dict(id=f'TEST-{i}', keywords=['白血病'], lesson='虚构处理方式。') for i in range(4)]
        cfg = app.validate_config(dict(method='H1', model='gemma4:31b', experience_cards=[case, *supplemental]))
        self.assertTrue(cfg['experience_sha256'])
        api = Api()
        for source, applied in [(SOURCE + ' 曾记录白血病。', True), (SOURCE, False)]:
            client = engine.Inference(api, cfg, lambda _: None)
            engine.process_case({'timeline_text': source}, cfg, client)
            for prompt, stage in zip(api.prompts[-2:], client.stages):
                self.assertEqual(case['lesson'] in prompt, applied)
                self.assertNotIn(case['source_case'], prompt)
                self.assertEqual(stage['experience_card_ids'],
                                 ['LEUKEMIA-001', *(card['id'] for card in supplemental)] if applied else [])
        client = engine.Inference(api, existing, lambda _: None)
        client.experience_source = SOURCE + ' 白血病。'
        client.experience_cards = [case]
        client.source_representation = {'record_scope_span': [0, len(SOURCE)]}
        client.generate('gemma4:31b', '阅读当前记录。', 'chronological_R00001')
        self.assertEqual(client.stages[-1]['experience_card_ids'], [])
        client.source_representation = {'record_scope_span': [len(SOURCE), len(client.experience_source)]}
        client.generate('gemma4:31b', '阅读当前记录。', 'chronological_R00002')
        self.assertEqual(client.stages[-1]['experience_card_ids'], ['LEUKEMIA-001'])
        client.generate('gemma4:31b', '仅修复格式。', 'chronological_R00002_format_repair')
        self.assertEqual(client.stages[-1]['experience_card_ids'], [])
        with self.assertRaises(engine.RunError):
            app.validate_config(dict(method='H1', model='gemma4:31b', experience_cards=[case, case]))

    def test_restart_refuses_an_active_batch_before_shutdown(self):
        calls=[]
        def request(path,body=None,headers=None):
            calls.append(path)
            if path=='/api/bootstrap':return dict(token='test',methods=[dict(id='E1_UI')])
            return [dict(status='running')]
        with self.assertRaises(engine.RunError):restart_workbench.shutdown_idle_workbench(request)
        self.assertNotIn('/api/shutdown',calls)

    def test_restart_only_shuts_down_a_recognized_idle_workbench(self):
        calls=[]
        def request(path,body=None,headers=None):
            calls.append((path,body,headers))
            if path=='/api/bootstrap':return dict(token='test',version='0.1.0',methods=[dict(id='E1_UI')])
            if path=='/api/runs':return [dict(status='completed')]
            return dict(status='closing')
        self.assertEqual(restart_workbench.shutdown_idle_workbench(request),'0.1.0')
        self.assertEqual(calls[-1],('/api/shutdown',{}, {'X-SPC-Token':'test'}))
        self.assertFalse(any('11434' in path for path,_,_ in calls))
        with self.assertRaises(engine.RunError):
            restart_workbench.shutdown_idle_workbench(lambda *args:dict(token='test',methods=[]))

    def test_native_architecture_is_recognized_when_show_omits_renderer(self):
        for architecture in ['gemma4','qwen3_5']:
            for include_architecture in [True,False]:
                with self.subTest(architecture=architecture,model_info=include_architecture):
                    info=dict(template='{{ .Prompt }}',details=dict(family=architecture),
                        capabilities=['completion'],model_info={'general.architecture':architecture} if include_architecture else {})
                    engine.check_model(info)
                    prompt,adapter=engine.render_prompt(SOURCE,info)
                    self.assertEqual(prompt,SOURCE)
                    self.assertEqual(adapter,'ollama-native:architecture:'+architecture)

    def test_qwen3_5_missing_renderer_completes_native_request(self):
        class Api:
            def __init__(self):self.calls=[]
            def request(self,path,payload=None,timeout=None):
                self.calls.append((path,payload))
                if path=='/api/show':return dict(template='{{ .Prompt }}',details=dict(family='qwen3_5'),capabilities=['completion'],model_info={})
                if path=='/api/version':return {'version':'0.40.16'}
                return dict(done=True,done_reason='stop',prompt_eval_count=60,eval_count=50,response=json.dumps(FINAL))
        api=Api();client=engine.Inference(api,config(),lambda _:None)
        self.assertEqual(client.generate('qwen3.8:27b',SOURCE,'native',len(SOURCE)),FINAL)
        payload=next(p for path,p in api.calls if path=='/api/generate')
        self.assertEqual(payload['prompt'],SOURCE);self.assertFalse(payload['raw'])
        self.assertEqual(client.stages[0]['native_route'],'architecture:qwen3_5')
        self.assertIsNone(client.stages[0]['renderer'])

    def test_launcher_does_not_silently_open_an_old_backend(self):
        import fcntl
        with tempfile.TemporaryDirectory() as directory:
            app.atomic(Path(directory)/'server.json',dict(version='0.1.0',port=8766))
            output=io.StringIO()
            with patch.object(sys,'argv',['app.py','--data-dir',directory]),patch.object(fcntl,'flock',side_effect=BlockingIOError),patch.object(app.webbrowser,'open') as opened,patch('sys.stdout',output):
                self.assertEqual(app.main(),1)
            opened.assert_not_called()
            self.assertIn('Control+C',output.getvalue())
            self.assertIn(engine.APP_VERSION,output.getvalue())

    def test_launcher_reuses_an_existing_instance_of_the_same_version(self):
        import fcntl
        with tempfile.TemporaryDirectory() as directory:
            app.atomic(Path(directory)/'server.json',dict(version=engine.APP_VERSION,port=8766))
            with patch.object(sys,'argv',['app.py','--data-dir',directory]),patch.object(fcntl,'flock',side_effect=BlockingIOError),patch.object(app.webbrowser,'open') as opened,patch('sys.stdout',io.StringIO()):
                self.assertEqual(app.main(),0)
            opened.assert_called_once_with('http://127.0.0.1:8766')

    def test_native_gemma4_without_gguf_tokenizer_uses_local_ollama_renderer(self):
        class Api:
            calls=[]
            def request(self,path,payload=None,timeout=None):
                self.calls.append((path,payload))
                if path=='/api/show':return copy.deepcopy(GEMMA4)
                if path=='/api/version':return {'version':'0.40.16'}
                return dict(done=True,done_reason='stop',prompt_eval_count=60,eval_count=50,response=json.dumps(FINAL))
        api=Api();client=engine.Inference(api,config(),lambda _:None)
        value=client.generate('gemma4:31b',SOURCE,'native',len(SOURCE))
        payload=next(payload for path,payload in api.calls if path=='/api/generate')
        self.assertEqual(value,FINAL)
        self.assertEqual(payload['prompt'],SOURCE)
        self.assertFalse(payload['raw']);self.assertFalse(payload['truncate']);self.assertFalse(payload['shift'])
        self.assertNotIn('think',payload) # Preserve, record model default; do not silently disable thinking.
        self.assertEqual(client.stages[0]['token_measurement'],'native_template_estimate')
        self.assertIsNone(client.stages[0]['source_truncated'])
        self.assertFalse(client.stages[0]['input_verified'])
        self.assertIsNone(client.stages[0]['rendered_prompt_sha256'])

    def test_native_oversize_blocks_before_sending_without_claiming_truncation(self):
        class Api:
            paths=[]
            def request(self,path,payload=None,timeout=None):
                self.paths.append(path)
                return copy.deepcopy(GEMMA4) if path=='/api/show' else {'version':'0.40.16'}
        api=Api();c=config();c['options'].update(num_ctx=2048,num_predict=1024)
        client=engine.Inference(api,c,lambda _:None)
        with self.assertRaises(engine.RunError):client.generate('gemma4:31b','食管癌。'*3000,'native',12000)
        self.assertNotIn('/api/generate',api.paths)
        self.assertFalse(client.stages[0]['input_submitted'])
        self.assertFalse(client.stages[0]['source_truncated'])

    def test_inventory_keeps_disabled_models_and_identifies_native_gemma4(self):
        class Api(engine.Ollama):
            def request(self,path,payload=None,timeout=None):
                if path=='/api/version':return {'version':'0.40.16'}
                if path=='/api/tags':return {'models':[dict(name=n) for n in ['gemma4:31b','custom:latest','gemma4:31b-cloud']]}
                return copy.deepcopy(GEMMA4) if payload['model']=='gemma4:31b' else dict(template='{{ .Prompt }}',renderer='unrecognized')
        inventory=Api().inventory(inspect_support=True)
        self.assertEqual(len(inventory['models']),3)
        self.assertTrue(inventory['models'][0]['supported'])
        self.assertFalse(inventory['models'][1]['supported']);self.assertFalse(inventory['models'][2]['supported'])
        self.assertIn('unrecognized',inventory['models'][1]['support_note'])
        self.assertIn('云端',inventory['models'][2]['support_note'])

    def test_native_model_on_old_ollama_is_not_offered_as_ready(self):
        class Api(engine.Ollama):
            def request(self,path,payload=None,timeout=None):
                if path=='/api/version':return {'version':'0.18.2'}
                if path=='/api/tags':return {'models':[dict(name='gemma4:31b')]}
                return copy.deepcopy(GEMMA4)
        item=Api().inventory(inspect_support=True)['models'][0]
        self.assertFalse(item['supported']);self.assertIn('0.40.16',item['support_note'])

    def test_native_renderer_does_not_allow_remote_or_embedding_models(self):
        for info in [dict(GEMMA4,remote_host='https://example.invalid'),dict(GEMMA4,capabilities=['embedding'])]:
            with self.assertRaises(engine.RunError):engine.check_model(info)

    def test_native_result_export_does_not_claim_verified_no_truncation(self):
        class Api:
            def __init__(self,*args):pass
            def request(self,path,payload=None,timeout=None):
                if path=='/api/show':return copy.deepcopy(GEMMA4)
                if path=='/api/version':return {'version':'0.40.16'}
                return dict(done=True,done_reason='stop',prompt_eval_count=300,eval_count=50,response=json.dumps(FINAL))
        with tempfile.TemporaryDirectory() as directory:
            work=app.Workbench(directory)
            run=dict(id='native',config=config('E1'),method=engine.METHOD_MAP['E1'],status='running',total=1,
                cases=[dict(patient_id='SYNTHETIC',timeline_text=SOURCE,original_chars=len(SOURCE),source_sha256=engine.sha(SOURCE))])
            work.runs['native']=run
            with patch.object(app,'Ollama',Api):work.worker('native')
            result=json.loads(work.case_path('native',0).read_text())
            self.assertEqual(result['status'],'success')
            self.assertEqual(result['truncation'],'unverified')
            self.assertEqual(result['submitted_chars'],len(SOURCE))
            exported=list(csv.DictReader(io.StringIO(app.export_csv(work,run).decode('utf-8-sig'))))[0]
            self.assertEqual(exported['input_truncated'],'')
            self.assertEqual(exported['input_integrity'],'unverified')

    def test_csv_multiline_chinese_and_leading_zero_id(self):
        out = io.StringIO(newline=''); writer = csv.writer(out)
        writer.writerow(['编号', '病历']); writer.writerow(['0012', SOURCE]); writer.writerow(['0013', '无明确恶性肿瘤。'])
        table = app.read_table('patients.csv', b'\xef\xbb\xbf' + out.getvalue().encode())
        cases, notes = app.make_cases(table, '编号', '病历')
        self.assertEqual(cases[0]['patient_id'], '0012')
        self.assertEqual(cases[0]['timeline_text'], SOURCE)
        self.assertEqual(cases[0]['original_chars'], len(SOURCE))
        self.assertEqual(cases[0]['source_sha256'], engine.sha(SOURCE))

    def test_invalid_import_is_not_silently_dropped(self):
        for rows in [[['a', SOURCE], ['a', SOURCE]], [['', SOURCE]], [['a', '']]]:
            table = dict(headers=['patient_id', 'timeline_text'], notes=[], rows=[dict(zip(['patient_id','timeline_text'],row)) for row in rows])
            with self.assertRaises(engine.RunError):
                app.make_cases(table, 'patient_id', 'timeline_text')

    def test_xlsx_text_and_formatted_id_preserved(self):
        import openpyxl
        book = openpyxl.Workbook(); sheet = book.active
        sheet.append(['patient_id','timeline_text']); sheet.append([12,SOURCE]); sheet['A2'].number_format='0000'
        out = io.BytesIO(); book.save(out)
        table = app.read_table('data.xlsx',out.getvalue())
        cases,_ = app.make_cases(table,'patient_id','timeline_text')
        self.assertEqual(cases[0]['patient_id'],'0012'); self.assertEqual(cases[0]['timeline_text'],SOURCE)

    def test_invalid_final_never_becomes_non_spc(self):
        for bad in [dict(FINAL,is_spc='false'),dict(FINAL,SPC_type=0),dict(FINAL,Evidence_level='D'),{}]:
            with self.assertRaises(engine.RunError):engine.validate_final(bad)

    def test_h1_remains_two_calls_without_full_source_in_reasoning(self):
        quote='🙂食管活检：鳞状细胞癌。'
        tumors=[dict(site='食管',histology='鳞状细胞癌',date='2024-01-01',evidence=quote)]
        fake=FakeInference([{'tumors':tumors},dict(FINAL)])
        result=engine.process_case({'timeline_text':SOURCE},config('H1'),fake)
        self.assertEqual(len(fake.calls),2)
        self.assertIn('既往肺癌',fake.calls[0][1]);self.assertNotIn('既往肺癌',fake.calls[1][1])
        self.assertEqual(result['evidence'][0]['start'],SOURCE.index(quote))
        self.assertEqual(result['final'],FINAL)

    def test_ui_refs_are_exact_and_distinguish_purpose(self):
        catalog=engine.source_catalog(SOURCE)
        ids=[c['source_id'] for c in catalog if '活检' in c['quote']]
        final=dict(FINAL,evidence=[dict(source_id=ids[0],purpose='diagnosis')],review_required=False,uncertainty_summary='')
        result=engine.process_case({'timeline_text':SOURCE},config(),FakeInference([final]))
        self.assertTrue(result['evidence'][0]['matched'])
        span=result['evidence'][0];self.assertEqual(SOURCE[span['start']:span['end']],span['quote'])
        final['evidence'][0]['source_id']='invented'
        invalid=engine.process_case({'timeline_text':SOURCE},config(),FakeInference([final]))
        self.assertEqual(invalid['evidence_status'],'invalid')
        self.assertEqual(invalid['final'],final)
        self.assertEqual(invalid['evidence'],[])
        self.assertTrue(invalid['review_required'])

    def test_exact_quotes_not_fuzzy_fabricated(self):
        span=engine.locate_quote(SOURCE,'食管腺癌。')[0]
        self.assertFalse(span['matched']);self.assertIsNone(span['start'])

    def test_context_block_makes_zero_generation_requests(self):
        class Api:
            calls=[]
            def request(self,path,payload=None,timeout=None):
                self.calls.append(path)
                return dict(template='<|im_start|>',details={'family':'qwen2'},model_info={'tokenizer.ggml.model':'gpt2'})
        api=Api(); c=config();c['options']['num_ctx']=2048;c['options']['num_predict']=1024
        client=engine.Inference(api,c,lambda _:None)
        with self.assertRaises(engine.RunError):client.generate('test','食管癌'*3000,'test',9000)
        self.assertNotIn('/api/generate',api.calls);self.assertFalse(client.stages[0]['input_submitted'])

    def test_output_cutoff_rejected_and_audited(self):
        class Api:
            def request(self,path,payload=None,timeout=None):
                if path=='/api/show':return dict(template='<|im_start|>',model_info={'tokenizer.ggml.model':'gpt2'})
                return dict(done=True,done_reason='length',prompt_eval_count=20,eval_count=8192,response=json.dumps(FINAL))
        client=engine.Inference(Api(),config(),lambda _:None)
        with self.assertRaises(engine.RunError):client.generate('test','test','test',4)
        self.assertTrue(client.stages[0]['output_truncated'])

    def test_worker_persistence_resume_skip_and_failure_export(self):
        with tempfile.TemporaryDirectory() as directory:
            work=app.Workbench(directory)
            cases=[dict(patient_id='=1+1',timeline_text=SOURCE,original_chars=len(SOURCE),source_sha256=engine.sha(SOURCE)),dict(patient_id='b',timeline_text=SOURCE,original_chars=len(SOURCE),source_sha256=engine.sha(SOURCE))]
            run=dict(id='test',cases=cases,config=config('E1'),method=engine.METHOD_MAP['E1'],status='running',pause_requested=False,total=2)
            work.runs['test']=run;work.save(run)
            calls=[]
            def process(case,config,inference):
                calls.append(case['patient_id'])
                if case['patient_id']=='b':raise engine.RunError('模拟技术失败')
                return dict(final=FINAL,evidence=[],review_required=False)
            with patch.object(app,'process_case',process):
                work.worker('test');work.worker('test')
            self.assertEqual(calls,['=1+1','b'])
            self.assertEqual(work.state(run)['success'],1);self.assertEqual(work.state(run)['failed'],1)
            exported=list(csv.DictReader(io.StringIO(app.export_csv(work,run).decode('utf-8-sig'))))
            self.assertEqual(exported[1]['is_spc'],'');self.assertEqual(exported[1]['status'],'failure')
            self.assertEqual(exported[0]['patient_id'],"'=1+1")
            restored=app.Workbench(directory);self.assertIn('test',restored.runs)

    def test_template_roundtrip(self):
        table=app.read_table('template.csv',app.template_csv());cases,_=app.make_cases(table,'patient_id','timeline_text')
        self.assertEqual(len(cases),1);self.assertIn('虚构',cases[0]['timeline_text'])

    def test_timeline_catalog_covers_repeats_and_blank_lines(self):
        source='【2024-01-01】\n\n食管癌。食管癌。\n\n'
        records,catalog=engine.timeline.whole_catalog(source)
        self.assertEqual(''.join(record['text'] for record in records),source)
        self.assertEqual([item['quote'] for item in catalog.values()].count('食管癌。'),1)
        self.assertTrue(all(item['quote'] in source for item in catalog.values()))

    def test_http_inference_queue_persists_real_transport_response(self):
        captured=[]
        class FakeOllama(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def reply(self,value):
                body=json.dumps(value).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
            def do_GET(self):
                self.reply({'version':'test'} if self.path=='/api/version' else {'models':[dict(name='test:local',digest='test-digest')]})
            def do_POST(self):
                payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if self.path=='/api/show':
                    self.reply(dict(template='<|im_start|>',capabilities=['completion'],model_info={'tokenizer.ggml.model':'gpt2'}));return
                captured.append(payload)
                value=dict(FINAL,review_required=False,uncertainty_summary='',evidence=[dict(source_id='E00003',purpose='diagnosis')])
                self.reply(dict(done=True,done_reason='stop',prompt_eval_count=100,eval_count=200,response=json.dumps(value)))
        server=ThreadingHTTPServer(('127.0.0.1',0),FakeOllama)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            with tempfile.TemporaryDirectory() as directory, patch.object(app,'external_job',return_value=''):
                work=app.Workbench(directory)
                work.datasets['data']={'filename':'synthetic.csv','cases':[dict(patient_id='SYNTHETIC',timeline_text=SOURCE,original_chars=len(SOURCE),source_sha256=engine.sha(SOURCE))]}
                c=config();c['ollama_url']=f'http://127.0.0.1:{server.server_port}'
                state=work.start('data',c);work.threads[state['id']].join(timeout=3)
                state=work.state(work.runs[state['id']]);self.assertEqual(state['success'],1,state)
                detail=json.loads(work.case_path(state['id'],0).read_text())
                self.assertEqual(detail['submitted_chars'],len(SOURCE));self.assertEqual(detail['truncation'],'bounded_complete')
                self.assertEqual(len(captured),1);self.assertTrue(captured[0]['raw']);self.assertIn(SOURCE,captured[0]['prompt'])
                self.assertEqual(detail['final']['is_spc'],True)
        finally:
            server.shutdown();server.server_close()


if __name__=='__main__':unittest.main()
