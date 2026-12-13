"""Qwen token budgets: full requests, vocabulary checks and source preservation."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import app
import engine
from vendor.qwen_gguf_tokenizer import Tokenizer

SOURCE = ('【2024-01-01】\n来源：clinical\n内容：'+'食管癌治疗后复查，未见新病灶；'*300)[:3671]
SYSTEM = 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'
FINAL = dict(is_spc=False,SPC_type=0,Evidence_level='B',reason='虚构测试结果。')


# Frozen ui-3 synthetic request fixture; mocked provider counts track the new unified output schema.
class QwenApi:
    def __init__(self,metadata,actual=7496):
        self.metadata,self.actual,self.calls=metadata,actual,[]
    def request(self,path,payload=None,timeout=None):
        self.calls.append((path,payload))
        if path=='/api/show':
            if payload.get('verbose'):return {'model_info':self.metadata}
            return dict(template='<|im_start|>',system=SYSTEM,
                model_info={'tokenizer.ggml.pre':'qwen2','tokenizer.ggml.model':'gpt2','qwen2.context_length':32768})
        return dict(done=True,done_reason='stop',prompt_eval_count=self.actual,eval_count=30,response=json.dumps(FINAL))


class QwenTokenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metadata=json.loads((engine.ROOT/'vendor/qwen2_tokenizer_metadata.json').read_text())
        cls.encoder=Tokenizer(cls.metadata)
        cls.prompt=engine.reference_prompt(engine.e1_prompts.build_prompt(SOURCE),engine.source_catalog(SOURCE))

    def client(self,api,context=32768):
        config=app.validate_config(dict(method='E1_UI',model='qwen2.5:14b',options=dict(num_ctx=context,num_predict=8192)))
        return engine.Inference(api,config,lambda _:None)

    def test_long_chinese_input_is_sent_with_exact_budget_and_unchanged_source(self):
        api=QwenApi(self.metadata);client=self.client(api)
        self.assertEqual(client.generate('qwen2.5:14b',self.prompt,'test',len(SOURCE)),FINAL)
        payloads=[payload for path,payload in api.calls if path=='/api/generate']
        self.assertEqual(len(payloads),1)
        payload=payloads[0]
        self.assertIn(SOURCE,payload['prompt']);self.assertIn(SYSTEM,payload['prompt'])
        self.assertGreater(len(payload['prompt'].encode())+8+8192,32768)
        self.assertEqual(client.stages[0]['capacity_tokens'],7496)
        self.assertTrue(client.stages[0]['input_verified'])
        self.assertEqual(client.stages[0]['token_measurement'],'exact_calibrated_bpe')
        self.assertEqual(client.stages[0]['source_chars'],3671)
        self.assertFalse(payload['truncate']);self.assertFalse(payload['shift'])

    def test_exact_budget_boundary_allows_equality_and_blocks_one_token_over(self):
        for context,allowed in [(7496+8192,True),(7496+8192-1,False)]:
            with self.subTest(context=context):
                api=QwenApi(self.metadata);client=self.client(api,context)
                if allowed:client.generate('qwen2.5:14b',self.prompt,'test',len(SOURCE))
                else:
                    with self.assertRaises(engine.RunError):client.generate('qwen2.5:14b',self.prompt,'test',len(SOURCE))
                self.assertEqual(any(path=='/api/generate' for path,_ in api.calls),allowed)

    def test_changed_tokenizer_metadata_never_uses_exact_label(self):
        for key,value in [('tokenizer.ggml.merges',['changed']),('tokenizer.ggml.token_type',[]),('tokenizer.ggml.add_bos_token',True)]:
            with self.subTest(field=key):
                api=QwenApi({**self.metadata,key:value});client=self.client(api)
                with self.assertRaises(engine.RunError):client.generate('qwen2.5:14b',self.prompt,'test',len(SOURCE))
                self.assertEqual(client.stages[0]['token_measurement'],'conservative_utf8_upper_bound')
                self.assertFalse(client.stages[0]['tokenizer_verified'])
                self.assertFalse(any(path=='/api/generate' for path,_ in api.calls))

    def test_provider_count_disagreement_is_a_failure_with_unverified_input(self):
        api=QwenApi(self.metadata,actual=7497);client=self.client(api)
        with self.assertRaisesRegex(engine.RunError,'输入token数与本地精确计数不一致'):
            client.generate('qwen2.5:14b',self.prompt,'test',len(SOURCE))
        self.assertFalse(client.stages[0]['input_verified'])
        self.assertIsNone(client.stages[0]['source_truncated'])

    def test_model_metadata_is_checked_once_per_inference_client(self):
        api=QwenApi(self.metadata);client=self.client(api)
        for _ in range(2):client.generate('qwen2.5:14b',self.prompt,'test',len(SOURCE))
        self.assertEqual(sum(path=='/api/show' and bool(payload.get('verbose')) for path,payload in api.calls),1)
        self.assertEqual(sum(path=='/api/generate' for path,_ in api.calls),2)

    def test_special_tokens_digits_and_unused_padding_are_distinguished(self):
        self.assertEqual(self.encoder.count('<|im_start|>'),1)
        self.assertEqual(self.encoder.count('123456'),6)
        self.assertEqual(self.encoder.count('[PAD151665]'),9)


if __name__=='__main__':unittest.main()
