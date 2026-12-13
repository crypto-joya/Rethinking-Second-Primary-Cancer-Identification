"""Preserve archived E1-UI decisions while explicitly retaining citation failures."""
from __future__ import annotations
import argparse,copy,json,secrets,shutil
from pathlib import Path
import app,engine


def preserve_run(data_root,run_id):
    root=Path(data_root);source=root/'runs'/run_id
    run=json.loads((source/'run.json').read_text())
    if run['status']!='completed' or run['config']['method']!='E1_UI':
        raise engine.RunError('仅处理已结束的E1证据定位批次。')
    changes=[];counts=dict(verified=0,incomplete=0,failure=0)
    for index,case in enumerate(run['cases']):
        file=source/'cases'/f'{index:06d}.json'
        old=json.loads(file.read_text())
        if old['status'] not in ('success','failure'):
            raise engine.RunError('原记录状态不适用，未处理。')
        if old['status']=='failure' and old.get('error') not in [
            '证据定位版未返回证据引用；没有生成可复核结论。','模型返回无效证据引用；不能定位原文。',
            '证据定位版缺少诊断不确定性标记。']:
            counts['failure']+=1;continue
        stages=old.get('stages',[])
        if len(stages)!=1 or stages[0].get('input_verified') is not True or stages[0].get('output_truncated') is not False:
            raise engine.RunError('输入或输出完成状态未核实，未处理。')
        raw_file=source/'raw'/f'{index:06d}.jsonl'
        entries=[json.loads(line) for line in raw_file.read_text().splitlines()]
        requests=[v for v in entries if v['kind']=='request'];responses=[v for v in entries if v['kind']=='response']
        if len(requests)!=1 or len(responses)!=1:raise engine.RunError('请求响应记录数量不符。')
        request=requests[0];response=responses[0]['response'];stage=stages[0]
        if (engine.sha(case['timeline_text'])!=case['source_sha256'] or case['timeline_text'] not in request['prompt']
                or engine.sha(request['prompt'])!=request['prompt_sha256'] or request['prompt_sha256']!=stage['prompt_sha256']
                or request['rendered_prompt_sha256']!=stage['rendered_prompt_sha256']
                or stage['capacity_tokens']!=response.get('prompt_eval_count') or response.get('done') is not True
                or response.get('done_reason')!='stop'):
            raise engine.RunError('原始请求或响应校验不符，未处理。')
        try:final=engine.validate_final(engine.parse_json(response['response']))
        except engine.RunError:
            counts['failure']+=1;continue
        assessment=engine.assess_ui_evidence(final,engine.source_catalog(case['timeline_text']))
        result=copy.deepcopy(old);result.pop('error',None)
        incomplete=assessment['evidence_status']!='verified'
        result.update(assessment,final=final,status='evidence_incomplete' if incomplete else 'success',
            tumors=[],events=[],relations=[],unmatched_evidence=0,
            recovery=dict(original_run_id=run_id,original_index=index,app_version=engine.APP_VERSION,
                processed_at=app.now(),inference_calls=0,original_error=old.get('error'),raw_log_sha256=engine.sha(raw_file.read_text()),
                clinical_values_changed=False,citations_invented=False))
        if incomplete:result['evidence_note']='模型结论从原响应保留；原响应没有有效引用，定位仍未完成，不生成高亮。'
        counts['incomplete' if incomplete else 'verified']+=1
        changes.append((index,result))
    if not changes:raise engine.RunError('没有可保留的有效模型结论。')
    rid='CITATION_REVIEW_'+run_id+'_'+secrets.token_hex(2)
    target=root/'runs'/rid
    shutil.copytree(source,target,ignore=shutil.ignore_patterns('run.json'))
    for index,result in changes:app.atomic(target/'cases'/f'{index:06d}.json',result)
    derived=copy.deepcopy(run)
    derived.update(id=rid,status='completed',created_at=app.now(),completed_at=app.now(),current_index=None,
        current_stage='已保留模型结论；引用缺失仍单独标记',pause_requested=False,
        file_name='结论保留（引用状态分列） · '+run['file_name'],
        recovery=dict(original_run_id=run_id,app_version=engine.APP_VERSION,counts=counts,inference_calls=0,
            clinical_values_changed=False,citations_invented=False,original_prompt_version=run['method']['version']))
    app.atomic(target/'run.json',derived)
    return dict(run_id=rid,total=derived['total'],**counts,inference_calls=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run_id')
    parser.add_argument('--data-dir',default=str(engine.ROOT/'LOCAL_DATA_PRIVATE/v0_1'))
    args=parser.parse_args();print(json.dumps(preserve_run(args.data_dir,args.run_id),ensure_ascii=False))
