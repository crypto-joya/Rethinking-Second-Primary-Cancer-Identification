import json
from test_workbench import app, engine, GEMMA4, unittest


class StagedCardsTests(unittest.TestCase):
    def execute(self, initial, review, source='食管癌。病理见胃间质瘤。', enabled=True):
        calls = []
        responses = [dict(is_spc=initial, SPC_type=1 if initial else 0,
                          Evidence_level='A', reason='initial-only-text'), review]

        if not enabled:
            responses[0]=dict(pairs=[],SPC_type=0,Evidence_level='A')

        class Api:
            def request(self, path, payload=None, timeout=None):
                if path == '/api/show':
                    return GEMMA4
                if path == '/api/version':
                    return {'version':'0.40.16'}
                calls.append(payload)
                return dict(done=True, done_reason='stop', prompt_eval_count=50, eval_count=5,
                            response=json.dumps(responses[len(calls)-1]))

        self.calls = calls
        cfg = app.validate_config(dict(method='E1',model='gemma4:31b',patient_inventory=True,
            staged_card_review=enabled,experience_cards=[dict(id='test', keywords=['间质瘤'],
            lesson='测试专卡内容',title='测试')]))
        client = engine.Inference(Api(),cfg,lambda _:None)
        return engine.process_case(dict(timeline_text=source),cfg,client)

    pair = dict(tumor_a='食管癌',tumor_b='胃间质瘤',quote_a='食管癌',quote_b='病理见胃间质瘤',
                card_id='test',boundary_reason='按卡片边界，两处诊断支持独立原发。')

    def test_negative_review_is_independent(self):
        for decision in ['SPC','non-SPC','not_applicable']:
            with self.subTest(decision=decision):
                response = dict(decision=decision)
                if decision=='SPC':response['pair']=self.pair
                result = self.execute(False,response)
                a,b = [p['prompt'] for p in self.calls]
                self.assertNotIn('测试专卡内容',a)
                self.assertIn('STUDY CRITERIA',a)
                self.assertIn('测试专卡内容',b)
                self.assertIn('食管癌。病理见胃间质瘤。',b)
                for text in ['STUDY CRITERIA','按当前流程标准','initial-only-text']:
                    self.assertNotIn(text,b)
                self.assertEqual(result['final']['is_spc'],decision=='SPC')
                self.assertEqual(result['case_card_review']['outcome'],decision)
                if decision=='SPC':
                    self.assertEqual(result['case_card_review']['pair'],self.pair)
                    self.assertIn('病理见胃间质瘤',result['final']['reason'])
                else:
                    self.assertEqual(result['final'],result['case_card_review']['initial'])

    def test_no_match_and_legacy(self):
        result = self.execute(False,None,source='食管癌')
        self.assertEqual(len(self.calls),1)
        self.assertEqual(result['case_card_review']['outcome'],'no_match')
        self.execute(False,None,enabled=False)
        self.assertEqual(len(self.calls),1)
        self.assertIn('测试专卡内容',self.calls[0]['prompt'])

    def test_positive_uses_legacy_prompt(self):
        self.execute(False,None,enabled=False)
        legacy = self.calls[0]['prompt']
        result = self.execute(True,dict(is_spc=False,SPC_type=0,Evidence_level='B',reason='review'))
        self.assertEqual(self.calls[1]['prompt'].split('==== OUTPUT')[0],legacy.split('==== OUTPUT')[0])
        self.assertIn('参考相关案例',self.calls[1]['prompt'])
        self.assertFalse(result['final']['is_spc'])

    def test_invalid_negative_branch_review_keeps_initial(self):
        for review in [None,{},dict(decision='SPC'),dict(decision='SPC',pair=dict(self.pair,quote_a='伪造')),
                       dict(decision='SPC',pair=dict(self.pair,card_id='unmatched')),
                       dict(decision='non-SPC',SPC_type=1)]:
            with self.subTest(review=review):
                result = self.execute(False,review)
                self.assertEqual(result['case_card_review']['outcome'],'review_incomplete')
                self.assertEqual(result['case_card_review']['initial'],result['final'])
                self.assertTrue(result['review_required'])

    def test_failed_positive_branch_retains_previous_behavior(self):
        with self.assertRaises(engine.RunError) as error:
            self.execute(True,{})
        self.assertEqual(error.exception.partial_result['case_card_review']['outcome'],'review_failed')

    def test_single_pass_pair_aggregation(self):
        rejected=dict(tumor_a='食管病变',tumor_b='ESD标本',basis='同一病灶，仅有HGIN。因此，这对不成立。',status='excluded')
        accepted=dict(tumor_a='食管癌',tumor_b='既往前列腺癌',basis='病史明确为另一原发。',status='established')
        for pairs,expected in [([],False),([rejected],False),([rejected,accepted],True)]:
            review=dict(pairs=pairs,SPC_type=3 if expected else 0,Evidence_level='B')
            final,audit=engine.summarize_card_pairs(review)
            self.assertEqual(final['is_spc'],expected)
            self.assertEqual(audit['pair_assessment'],review)
        disputed=dict(rejected,status='established')
        for pairs,expected in [([disputed],False),([disputed,accepted],True),
                               ([dict(accepted,status='excluded',basis='该配对成立。')],True)]:
            final,audit=engine.summarize_card_pairs(dict(pairs=pairs,SPC_type=3,Evidence_level='B'))
            self.assertEqual(final['is_spc'],expected)
            self.assertTrue(audit['review_required'])
            self.assertEqual(audit['pair_assessment']['disputed_pairs'][0]['pair_index'],1)
            self.assertEqual(app.review_ui_result(dict(final=final,**audit))['final'],final)
        for response in [None, [], {}]:
            with self.assertRaises(engine.RunError):
                engine.summarize_card_pairs(response)

    def test_pair_loop_retry_uses_same_input_and_is_bounded(self):
        from unittest.mock import Mock
        prompt = '完整原文与判定要求'
        loop = engine.RunError('重复')
        loop.repetition_audit = dict(block_size=2)
        limit = engine.RunError('输出上限')
        limit.output_limit = True
        for first in (loop,limit):
            inference = Mock()
            inference.generate_raw.side_effect = [first,'{"pairs":[]}']
            raw,audit = engine.generate_card_pairs(inference,'model',prompt,12)
            self.assertEqual(raw,'{"pairs":[]}')
            self.assertEqual(len(audit['card_pairs']['attempts']),2)
            for call in inference.generate_raw.call_args_list:
                self.assertTrue(call.args[1].startswith(prompt))
                self.assertIs(call.args[-1],engine.PAIR_SCHEMA)
        inference = Mock()
        inference.generate_raw.side_effect = [loop,loop]
        with self.assertRaises(engine.RunError) as caught:
            engine.generate_card_pairs(inference,'model',prompt,12)
        self.assertEqual(inference.generate_raw.call_count,2)
        self.assertNotIn('final',caught.exception.partial_result)

    def test_pair_guard_waits_for_second_complete_block(self):
        from vendor.extraction_normalization import RepetitionDetected
        guard=engine.PairLoopGuard()
        guard.feed('{"pairs":[')
        for idx,name in enumerate(['甲','乙','甲','乙']):
            row=json.dumps(dict(tumor_a='食管',tumor_b=name,status='excluded',basis=str(idx)))
            guard.feed((',' if idx else '')+row[:-1])
            if idx==3:
                with self.assertRaises(RepetitionDetected):guard.feed('}')
            else:guard.feed('}')
        self.assertEqual(guard.audit()['block_size'],2)
