"""Recover exact duplicate JSON outputs without new model calls or overwrites."""
from __future__ import annotations
import argparse,copy,json,secrets,shutil
from pathlib import Path
import app,engine


def recover_run(data_root,run_id):
    root=Path(data_root);source=root/'runs'/run_id
    run=json.loads((source/'run.json').read_text())
    if run['status'] in ('running','pausing') or run['config']['method'] not in ('E0','E1'):
        raise engine.RunError('请先结束原版E0/E1批次，再恢复重复JSON输出。')
    changes=[]
    for index,case in enumerate(run['cases']):
        file=source/'cases'/f'{index:06d}.json'
        if not file.exists():raise engine.RunError('原批次尚有未处理病例，未恢复。')
        old=json.loads(file.read_text())
        if old.get('status')!='failure' or old.get('error')!='模型未返回有效JSON；本例没有SPC结论。':continue
        stages=old.get('stages',[])
        if len(stages)!=1 or stages[0].get('input_verified') is not True or stages[0].get('output_truncated') is not False:
            raise engine.RunError('输入完整性或输出完成状态未核实，未恢复。')
        log=source/'raw'/f'{index:06d}.jsonl'
        entries=[json.loads(line) for line in log.read_text().splitlines()]
        requests=[v for v in entries if v['kind']=='request'];responses=[v for v in entries if v['kind']=='response']
        if len(requests)!=1 or len(responses)!=1:raise engine.RunError('请求响应记录数量不符。')
        request=requests[0];response=responses[0]['response'];stage=stages[0]
        if (engine.sha(case['timeline_text'])!=case['source_sha256']
                or engine.sha(request['prompt'])!=request['prompt_sha256']
                or request['prompt_sha256']!=stage['prompt_sha256']
                or request['rendered_prompt_sha256']!=stage['rendered_prompt_sha256']
                or stage['capacity_tokens']!=response.get('prompt_eval_count')
                or response.get('done') is not True or response.get('done_reason')!='stop'):
            raise engine.RunError('原文、请求或响应校验不符，未恢复。')
        try:
            final,parsing=engine.parse_json_details(response['response'])
            engine.validate_final(final)
        except engine.RunError:
            continue  # Conflicting or malformed outputs remain failures.
        if not parsing['identical_duplicates_removed']:continue
        result=copy.deepcopy(old);result.pop('error',None)
        result.update(status='success',final=final,evidence=[],tumors=[],events=[],relations=[],
            evidence_note='原版未返回证据引用。已读取内容完全一致的重复JSON；完整原始响应保留，未重新推理。',
            review_required=None,uncertainty_summary='',unmatched_evidence=0,
            recovery=dict(original_run_id=run_id,original_index=index,app_version=engine.APP_VERSION,
                recovered_at=app.now(),raw_log_sha256=engine.sha(log.read_text()),inference_calls=0,**parsing))
        result['stages'][0]['output_parsing']=parsing
        result=engine.with_output_format_review(result,result['stages'])
        changes.append((index,result))
    if not changes:raise engine.RunError('没有可无损合并的完全一致重复JSON结果。')
    rid='FORMAT_RECOVERED_'+run_id+'_'+secrets.token_hex(2)
    target=root/'runs'/rid
    shutil.copytree(source,target,ignore=shutil.ignore_patterns('run.json'))
    for index,result in changes:app.atomic(target/'cases'/f'{index:06d}.json',result)
    derived=copy.deepcopy(run)
    derived.update(id=rid,status='completed',created_at=app.now(),completed_at=app.now(),current_index=None,
        current_stage='一致JSON已格式恢复，原始响应保留，未重新推理',pause_requested=False,
        file_name='格式恢复 · '+run['file_name'],
        recovery=dict(original_run_id=run_id,app_version=engine.APP_VERSION,changed_cases=len(changes),
            inference_calls=0,policy='all_complete_objects_identical_in_every_field; interstitial_text_archived_and_flagged_for_review; trailing_prose_rejected'))
    app.atomic(target/'run.json',derived)
    return dict(run_id=rid,changed_cases=len(changes),total=derived['total'],inference_calls=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run_id')
    parser.add_argument('--data-dir',default=str(engine.ROOT/'LOCAL_DATA_PRIVATE/v0_1'))
    args=parser.parse_args();print(json.dumps(recover_run(args.data_dir,args.run_id),ensure_ascii=False))
