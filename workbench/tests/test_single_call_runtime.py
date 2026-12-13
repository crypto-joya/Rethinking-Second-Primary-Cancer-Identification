"""Stream cancellation, genuine updates and bounded recovery, without inference."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from test_versioned_pipelines import single_output, client, case, config, engine
from vendor.single_call_runtime import SingleCallLoopGuard, REPETITION_MESSAGE
from vendor.extraction_normalization import RepetitionDetected


def event(tid='Z1', **changes):
    row=copy.deepcopy(single_output()['events'][0])
    row.update(tumor_id=tid, **changes)
    return row


class SingleRuntimeTests(unittest.TestCase):
    def test_second_identical_event_stops_even_with_new_id_and_prose(self):
        rows=[event(),event('Z99',change_summary='Another explanation')]
        guard=SingleCallLoopGuard()
        with self.assertRaises(RepetitionDetected):
            for char in json.dumps({'events':rows},ensure_ascii=False):guard.feed(char)
        self.assertEqual(guard.audit()['complete_rows'],2)
        self.assertEqual(guard.audit()['block_size'],1)

    def test_alternating_sequence_stops_on_second_complete_round(self):
        a=event();b=event('Z2',site='胃')
        guard=SingleCallLoopGuard();guard.feed('{"events":['+json.dumps(a)+','+json.dumps(b)+',')
        guard.feed(json.dumps(dict(a,tumor_id='Z3'))+',')
        with self.assertRaises(RepetitionDetected):guard.feed(json.dumps(dict(b,tumor_id='Z4')))
        self.assertEqual(guard.audit()['block_size'],2)
        self.assertEqual(guard.audit()['complete_rows'],4)

    def test_real_updates_and_other_table_are_not_repetition(self):
        first=event();rows=[first,event(record_id='R0002'),event(current_status='confirmed_malignancy'),
                           event(evidence=['different-source']),event(diagnosis_date_text='2024-01-01')]
        guard=SingleCallLoopGuard()
        guard.feed(json.dumps({'events':rows,'tumors':[first],'relations':[],'final':{}},ensure_ascii=False))
        self.assertIsNone(guard.audit())

    def test_tumor_table_also_detects_renumbered_duplicate(self):
        guard=SingleCallLoopGuard()
        with self.assertRaises(RepetitionDetected):guard.feed(json.dumps({'events':[], 'tumors':[event(),event('Z2')]}))
        self.assertEqual(guard.audit()['table'],'tumors')

    def test_stream_is_closed_and_unread_tail_is_not_consumed(self):
        api=engine.Ollama('http://127.0.0.1:11434');consumed=[];closed=[]
        parts=['{"events":[',json.dumps(event()),',',json.dumps(event('Z2')),',tail-never-read']
        class Response:
            def __enter__(self):return self
            def __exit__(self,*args):closed.append(True)
            def __iter__(self):
                for chunk in parts:
                    consumed.append(chunk);yield json.dumps(dict(response=chunk)).encode()+b'\n'
        api.opener=SimpleNamespace(open=lambda *a,**k:Response())
        with self.assertRaises(engine.RunError) as caught:api.request_guarded_extraction({},60,single_loop=True)
        self.assertEqual(len(closed),1);self.assertEqual(len(consumed),4)
        self.assertEqual(caught.exception.repetition_audit['threshold'],2)
        self.assertIn('Z2',caught.exception.partial_response['response'])
        self.assertFalse(caught.exception.partial_response['done'])

    def test_actual_inference_routes_single_call_to_stream_guard(self):
        api=engine.Ollama('http://127.0.0.1:11434')
        _,fake=client('TIMELINE',[])
        api.request=fake.request  # Metadata only; class transport remains Ollama.
        seen=[];chunks=[dict(response='{"events":[]}'),dict(done=True,response='',prompt_eval_count=1,eval_count=8)]
        class Response:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def __iter__(self):return iter(json.dumps(x).encode()+b'\n' for x in chunks)
        def opened(req,**kw):seen.append(json.loads(req.data));return Response()
        api.opener=SimpleNamespace(open=opened)
        inf=engine.Inference(api,config('TIMELINE'),lambda _:None)
        raw=inf.generate_raw('synthetic:local','synthetic prompt','timeline_single_call',0)
        self.assertEqual(raw,'{"events":[]}');self.assertTrue(seen[0]['stream'])
        self.assertEqual(inf.stages[-1]['transport'],'streamed_single_call_loop_guard')

    def test_single_retry_keeps_original_model_verdict_and_both_attempts(self):
        value=single_output();err=engine.RunError(REPETITION_MESSAGE)
        err.repetition_audit=dict(threshold=2,block_size=1)
        with tempfile.TemporaryDirectory() as directory:
            inf,api=client('TIMELINE',[err,value],directory)
            out=engine.process_case(case(),config('TIMELINE'),inf)
            self.assertEqual(out['final'],value['final']);self.assertEqual(len(api.calls),2)
            recovery=out['technical_recovery']['single_call']
            self.assertFalse(recovery['attempts'][0]['accepted']);self.assertTrue(recovery['attempts'][1]['accepted'])
            self.assertTrue((Path(directory)/'single_call_technical_recovery.json').exists())
            self.assertEqual(api.calls[0]['options'],api.calls[1]['options'])

    def test_second_loop_stops_without_third_request_or_fabricated_final(self):
        inf,api=client('TIMELINE',[engine.RunError(REPETITION_MESSAGE),engine.RunError(REPETITION_MESSAGE)])
        with self.assertRaises(engine.RunError) as caught:engine.process_case(case(),config('TIMELINE'),inf)
        self.assertEqual(len(api.calls),2)
        self.assertNotIn('final',caught.exception.partial_result)
        self.assertEqual(len(caught.exception.partial_result['technical_recovery']['single_call']['attempts']),2)

    def test_non_loop_transport_failure_is_not_retried(self):
        inf,api=client('TIMELINE',[engine.RunError('Ollama连接失败：unavailable')])
        with self.assertRaises(engine.RunError):engine.process_case(case(),config('TIMELINE'),inf)
        self.assertEqual(len(api.calls),1)

    def test_output_limit_gets_only_one_complete_retry(self):
        value=single_output()
        error=engine.RunError('模型输出达到长度上限；本例按失败保存，不生成SPC结论。')
        inf,api=client('TIMELINE',[error,value])
        out=engine.process_case(case(),config('TIMELINE'),inf)
        self.assertEqual(len(api.calls),2)
        self.assertEqual(out['final'],value['final'])
        self.assertTrue(out['technical_recovery']['single_call']['attempts'][1]['accepted'])
