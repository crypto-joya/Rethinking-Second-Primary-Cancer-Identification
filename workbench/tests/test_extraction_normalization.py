"""Deduplication, punctuation offsets, quote repair and streamed loop guards."""
import copy
import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import engine
import pipelines
from vendor.extraction_normalization import deduplicate_events, ExtractionLoopGuard, RepetitionDetected, extraction_preview
from test_versioned_pipelines import client, case, config

EVENT=dict(site='食管',histology='鳞状细胞癌',date='2021-02-01',evidence='同一食管病灶活检鳞状细胞癌。')
FINAL=dict(is_spc=False,SPC_type=0,Evidence_level='A',reason='Synthetic unchanged result.')


class NormalizationTests(unittest.TestCase):
    def test_191_identical_entries_collapse_but_distinct_dates_and_ids_do_not(self):
        items=[EVENT]*191+[dict(EVENT,date='2022-02-01'),dict(EVENT,tumor_id='Z2')]
        before=copy.deepcopy(items);unique,audit=deduplicate_events(items)
        self.assertEqual(len(unique),3)
        self.assertEqual(audit['duplicates_removed'],190)
        self.assertEqual(audit['groups'][0]['count'],191)
        self.assertEqual(items,before)

    def test_quote_normalization_maps_all_original_dates_without_rewriting(self):
        text='【2021-01-01】\n“左肺占位”非小细胞癌。\n【2021-02-01】\n"左肺占位"非小细胞癌。'
        spans=engine.locate_quote(text,'"左肺占位“非小细胞癌。”',purpose='extraction')
        self.assertEqual(len(spans),2)
        self.assertEqual([s['record_id'] for s in spans],['R0001','R0002'])
        for span in spans:
            self.assertEqual(span['quote'],text[span['start']:span['end']])
            self.assertEqual(span['match_method'],'quote_whitespace_normalized')
            self.assertEqual(span['model_quote'],'"左肺占位“非小细胞癌。”')

    def test_normalization_never_ignores_negation_date_or_diagnosis(self):
        text='病理提示未见肺癌。2021-04-07考虑腺癌。'
        for quote in ['病理提示见肺癌。','2021-04-08考虑腺癌。','2021-04-07确诊腺癌。']:
            self.assertFalse(engine.locate_quote(text,quote)[0]['matched'])
        self.assertFalse(engine.locate_quote('病灶1 2cm。','病灶12cm。')[0]['matched'])
        self.assertFalse(engine.locate_quote('no cancer','nocancer')[0]['matched'])

    def test_literal_and_normalized_occurrences_are_both_preserved_once(self):
        text='"肺占位"待明确。\n“肺占位”待明确。'
        spans=engine.locate_quote(text,'"肺占位"待明确。')
        self.assertEqual(len(spans),2)
        self.assertEqual([s['match_method'] for s in spans],['exact','quote_whitespace_normalized'])

    def test_source_verified_evidence_quote_escaping_can_be_repaired(self):
        source='“左肺占位”非小细胞癌，待明确。'
        raw='{"tumors": [{\n"site":"肺","histology":"","date":"",\n"evidence": ""左肺占位“非小细胞癌，待明确。”\n}]} '
        value,meta=engine.parse_extraction_details(raw,source)
        self.assertEqual(value['tumors'][0]['evidence'],'"左肺占位“非小细胞癌，待明确。”')
        self.assertEqual(meta['evidence_json_repair']['repaired_fields'],1)
        with self.assertRaises(engine.RunError):engine.parse_extraction_details(raw,source.replace('非小细胞癌','未见癌'))

    def test_h0_and_h1_reasoning_receive_only_fully_distinct_events(self):
        for method in ['H0','H1']:
            inference,api=client(method,[{'tumors':[EVENT,EVENT,EVENT]},FINAL])
            result=engine.process_case(case(),config(method),inference)
            self.assertEqual(result['final'],FINAL)
            self.assertEqual(len(result['tumors']),1)
            self.assertEqual(result['extraction_deduplication']['duplicates_removed'],2)
            self.assertEqual(api.calls[1]['prompt'].count(EVENT['evidence']),1)

    def test_iterative_receives_deduplicated_events(self):
        inference,_=client('ITERATIVE',[{'tumors':[EVENT,EVENT]}])
        with patch('vendor.iterative_mechanism.process_reasoning',return_value=(FINAL,'',{})) as reason:
            result=engine.process_case(case(),config('ITERATIVE'),inference)
        self.assertEqual(len(reason.call_args.args[0]),1)
        self.assertEqual(result['extraction_deduplication']['duplicates_removed'],1)

    def test_stream_guard_detects_loop_before_consuming_remaining_response(self):
        api=engine.Ollama('http://127.0.0.1:11434');consumed=[]
        lines=[dict(response='{"tumors":[')] + [dict(response=json.dumps(EVENT)+',') for _ in range(191)]
        class Response:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def __iter__(self):
                for item in lines:
                    consumed.append(item)
                    yield json.dumps(item).encode()+b'\n'
        api.opener=SimpleNamespace(open=lambda *a,**k:Response())
        with self.assertRaises(engine.RunError) as caught:api.request_guarded_extraction(dict(model='synthetic'),60)
        self.assertLess(len(consumed),len(lines))
        self.assertEqual(caught.exception.repetition_audit['consecutive_identical'],6)
        self.assertFalse(caught.exception.partial_response['done'])

    def test_h0_detects_second_occurrence_in_adjacent_and_alternating_patterns(self):
        other=dict(EVENT,date='2022-02-01')
        for prefix in ([EVENT,EVENT],[EVENT,other,dict(EVENT,extra='ignored')]):
            guard=ExtractionLoopGuard(threshold=2,any_duplicate=True)
            output=json.dumps({'tumors':prefix+[other]})
            with self.assertRaises(RepetitionDetected):
                guard.feed(output)
            self.assertEqual(guard.items,prefix)
            self.assertEqual(guard.audit()['complete_objects'],len(prefix))

    def test_complete_json_stream_preserves_counts_and_content(self):
        api=engine.Ollama('http://127.0.0.1:11434');raw=json.dumps({'tumors':[EVENT]})
        chunks=[dict(response=raw[:12]),dict(response=raw[12:]),dict(response='',done=True,prompt_eval_count=100,eval_count=50)]
        class Response:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def __iter__(self):return iter(json.dumps(x).encode()+b'\n' for x in chunks)
        api.opener=SimpleNamespace(open=lambda *a,**k:Response())
        result=api.request_guarded_extraction(dict(model='synthetic'),60)
        self.assertEqual(result['response'],raw)
        self.assertEqual(result['prompt_eval_count'],100)

    def test_partial_preview_deduplicates_but_never_marks_extraction_complete(self):
        raw='{"tumors":['+','.join(json.dumps(EVENT) for _ in range(191))+',{"site":"unfinished'
        preview=extraction_preview(raw,EVENT['evidence'],truncated=True)
        self.assertEqual(len(preview['tumors']),1)
        self.assertEqual(preview['deduplication']['duplicates_removed'],190)
        self.assertFalse(preview['extraction_complete'])
        self.assertFalse(preview['reasoning_executed'])
        self.assertNotIn('final',preview)


if __name__=='__main__':unittest.main()
