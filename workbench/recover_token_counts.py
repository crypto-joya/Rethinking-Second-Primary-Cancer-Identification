"""Recover archived E1 responses into a separate run, without any inference."""
from __future__ import annotations
import argparse,copy,json,secrets,shutil
from pathlib import Path
import app,engine


def recover_run(data_root, run_id, api):
    root=Path(data_root);folder=root/'runs'/run_id
    original=json.loads((folder/'run.json').read_text())
    if original['status'] in ('running','pausing'):
        raise engine.RunError('请先暂停原批次，待本例结束后恢复。')
    config=copy.deepcopy(original['config'])
    if config['method']!='E1' or config['model']!='deepseek-r1:32b':
        raise engine.RunError('此恢复器只处理已核验的DeepSeek E1原版计数故障。')
    inventory=api.inventory()
    pinned=next(m for m in original['model_info'] if m['name']==config['model'])
    live=next((m for m in inventory['models'] if m['name']==config['model']),{})
    if live.get('digest')!=pinned['digest']:raise engine.RunError('原模型摘要已变更，不能恢复核验。')
    info=api.request('/api/show',{'model':config['model'],'verbose':True})
    if engine.sha(info.get('template',''))!=pinned['template_sha256']:
        raise engine.RunError('原模型模板已变更，不能恢复核验。')
    if config.get('experience_cards'):
        raise engine.RunError('恢复器不重建已附加错例知识的请求。')
    # The old v0.2.0 backend accepted this flag but did not implement retrieval.
    # Keep requested settings in the audit and label recovered actual inputs.
    requested_config=copy.deepcopy(config)
    config.update(experience_cards=[],use_builtin_experience=False)
    recovered=[]
    for index,case in enumerate(original['cases']):
        file=folder/'cases'/f'{index:06d}.json'
        if not file.exists():continue
        old=json.loads(file.read_text())
        if old.get('status')!='failure' or old.get('error')!='服务端输入token数与本地精确计数不一致，无法确认完整读取。':continue
        raw_path=folder/'raw'/f'{index:06d}.jsonl'
        entries=[json.loads(line) for line in raw_path.read_text().splitlines()]
        requests=[v for v in entries if v['kind']=='request'];responses=[v for v in entries if v['kind']=='response']
        if len(requests)!=1 or len(responses)!=1:raise engine.RunError('请求记录数量不符，未恢复。')
        request=requests[0];response=responses[0]['response']
        prompt=engine.e1_prompts.build_prompt(case['timeline_text'])
        rendered,_=engine.render_prompt(prompt,info)
        if (case['source_sha256']!=engine.sha(case['timeline_text']) or request['prompt']!=prompt
                or request['prompt_sha256']!=engine.sha(prompt)
                or request['rendered_prompt_sha256']!=engine.sha(rendered)):
            raise engine.RunError('原始文本或完整请求校验不符，未恢复。')
        class Replay:
            def request(self,path,payload=None,timeout=None):
                if path=='/api/version':return {'version':inventory['version']}
                if path=='/api/show':return info
                if path=='/api/generate':
                    if payload['prompt']!=rendered:raise engine.RunError('重放请求与原请求不符。')
                    return response  # Archived bytes only. No network call.
                raise engine.RunError('恢复器禁止此调用。')
        client=engine.Inference(Replay(),config,lambda _:None)
        raw=client.generate_raw(config['model'],prompt,'完整病历判断',case['original_chars'])
        final=None;output_error=None
        try:
            final=engine.validate_final(engine.parse_json(raw))
        except engine.RunError as error:
            # Correct token verification does not make malformed output valid.
            output_error=str(error)
        corrected=client.stages[0];old_stage=old['stages'][0]
        if (corrected['automatic_bos_tokens']!=1 or old_stage['capacity_tokens']+1!=corrected['capacity_tokens']
                or corrected['capacity_tokens']!=response['prompt_eval_count']):
            raise engine.RunError('差异不属于已核验的单BOS遗漏，未恢复。')
        result=copy.deepcopy(old);result.pop('error',None)
        stage=dict(old_stage,**{k:corrected[k] for k in ['capacity_tokens','rendered_text_tokens','automatic_bos_tokens',
            'request_token_policy','token_policy_proof_sha256','input_verified','source_truncated']})
        stage['original_capacity_tokens']=old_stage['capacity_tokens']
        result.update(status='success' if final is not None else 'failure',stages=[stage],truncation='verified_complete',evidence=[],tumors=[],events=[],relations=[],
            review_required=None,uncertainty_summary='',unmatched_evidence=0,
            evidence_note='原版未返回证据引用。此结果由保存的模型响应恢复，未重新推理；原请求未加入错例知识库。',
            recovery=dict(original_run_id=run_id,original_index=index,original_error=old['error'],
                          recovered_at=app.now(),app_version=engine.APP_VERSION,raw_log_sha256=engine.sha(raw_path.read_text())))
        if final is not None:result['final']=final
        else:result['error']=output_error
        recovered.append((case,result,raw_path))
    if not recovered:raise engine.RunError('没有可恢复的单BOS计数故障记录。')
    rid='RECOVERED_'+run_id+'_'+secrets.token_hex(2)
    target=root/'runs'/rid
    # Construct all validated results before publishing the new run.json.
    run=copy.deepcopy(original)
    run.update(id=rid,status='completed',created_at=app.now(),completed_at=app.now(),config=config,
        file_name='计数恢复（未用错例库） · '+original['file_name'],cases=[c for c,_,_ in recovered],total=len(recovered),
        current_index=None,current_stage='已从原始响应恢复，未重新推理',pause_requested=False,
        recovery=dict(original_run_id=run_id,requested_config=requested_config,actual_experience_applied=False,
            app_version=engine.APP_VERSION,reason='raw请求自动BOS未计入本地预算；原始记录保留不变'))
    for index,(_,result,raw_path) in enumerate(recovered):
        app.atomic(target/'cases'/f'{index:06d}.json',result)
        (target/'raw').mkdir(exist_ok=True)
        shutil.copyfile(raw_path,target/'raw'/f'{index:06d}.jsonl')
    if (folder/'source_snapshot').exists():shutil.copytree(folder/'source_snapshot',target/'source_snapshot')
    app.atomic(target/'run.json',run)
    successful=sum(result['status']=='success' for _,result,_ in recovered)
    return dict(run_id=rid,rechecked=len(recovered),recovered=successful,remaining_failures=len(recovered)-successful,original_run_id=run_id,inference_calls=0,
                actual_experience_applied=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id');parser.add_argument('--data-dir',default=str(engine.ROOT/'LOCAL_DATA_PRIVATE/v0_1'))
    args=parser.parse_args()
    print(json.dumps(recover_run(args.data_dir,args.run_id,engine.Ollama()),ensure_ascii=False))
