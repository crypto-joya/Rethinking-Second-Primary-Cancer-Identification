"""Experience retrieval must isolate source cases from the generated prompt."""
import json
from pathlib import Path
from test_workbench import app, engine, unittest

class MemoryRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.cards=engine.normalize_experience_cards(json.loads((engine.ROOT/'examples/spc_memory_v1.json').read_text()))

    def test_local_and_longitudinal_matching(self):
        cards={c['id']:c for c in self.cards}
        card=cards['MEM1_site']
        self.assertFalse(engine.find_experience_cards('【2020-01-01】吻合口通畅。【2021-01-01】其他部位活检。',[card]))
        text='【2020-01-01】吻合口发现新生物。'
        result=engine.find_experience_cards(text,[card])
        for q in result[0]['trigger_spans']:
            self.assertEqual(text[q['start']:q['end']],q['quote'])
        self.assertTrue(engine.find_experience_cards('【2020-01-01】前列腺癌病史【2024-03-12】肺结节性质待定。',[cards['MEM1_other_pair']]))

    def test_same_inventory_and_clinician_only_metadata(self):
        from test_workbench import FINAL,GEMMA4
        prompts=[]
        class Api:
            def request(self,path,payload=None,timeout=None):
                if path=='/api/show':return GEMMA4
                if path=='/api/version':return {'version':'0.40.16'}
                prompts.append(payload['prompt'])
                return dict(done=True,done_reason='stop',prompt_eval_count=50,eval_count=5,response=json.dumps(dict(pairs=[],SPC_type=0,Evidence_level="A") if cards else FINAL))
        card=dict(self.cards[2],source_case='PRIVATE_SOURCE_ID',case_summary='PRIVATE_REVIEW_LABEL')
        source='【2020-01-01】吻合口附近有新生物。'
        for cards in ([],[card]):
            cfg=app.validate_config(dict(method='E1',model='gemma4:31b',patient_inventory=True,experience_cards=cards))
            client=engine.Inference(Api(),cfg,lambda _:None)
            engine.process_case(dict(timeline_text=source),cfg,client)
        self.assertEqual(prompts[1].split('==== OUTPUT')[0],prompts[0].split('==== OUTPUT')[0])
        self.assertIn('The platform computes is_spc',prompts[1])
        self.assertNotIn('The platform computes is_spc',prompts[0])
        self.assertIn('一对病灶来源未定',prompts[0])
        self.assertIn(card['lesson'],prompts[1])
        self.assertIn('按其“参考处理方式”回查完整病历',prompts[1])
        self.assertEqual(len(prompts),2)
        self.assertNotIn('PRIVATE_',prompts[1])
