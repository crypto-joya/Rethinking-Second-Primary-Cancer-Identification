"""Restore archived H0 binary outputs with empty extraction and missing grades.

No inference or clinical reassessment. Original cases/logs are never changed.
Damaged or truncated extraction remains a technical failure for a new run.
"""
import argparse
import copy
import json
from pathlib import Path
import secrets
import shutil

import app
import engine
from vendor.h0_runtime import grade_metadata


def recover_run(data_root, run_id):
    root=Path(data_root); source=root/'runs'/run_id
    run=json.loads((source/'run.json').read_text())
    if run['status'] in ('running','pausing') or run['config']['method']!='H0':
        raise engine.RunError('仅恢复已结束的H0批次。')
    changes=[]
    for index,case in enumerate(run['cases']):
        path=source/'cases'/f'{index:06d}.json'
        if not path.exists():raise engine.RunError('原批次未完成，未恢复。')
        old=json.loads(path.read_text())
        if old.get('status')!='failure' or old.get('error')!='证据等级或判断理由缺失。':continue
        stages=old.get('stages',[])
        if len(stages)!=2 or any(s.get('input_verified') is not True or s.get('output_truncated') is not False for s in stages):
            raise engine.RunError('H0阶段完整性未核实，未恢复。')
        log=source/'raw'/f'{index:06d}.jsonl'
        items=[json.loads(line) for line in log.read_text().splitlines()]
        requests=[x for x in items if x.get('kind')=='request']
        responses=[x['response'] for x in items if x.get('kind')=='response']
        if len(requests)!=2 or len(responses)!=2:raise engine.RunError('H0请求响应数量不符。')
        if engine.sha(case['timeline_text'])!=case['source_sha256']:raise engine.RunError('原文哈希不符。')
        for req,res,stage in zip(requests,responses,stages):
            if (engine.sha(req['prompt'])!=req['prompt_sha256'] or req['prompt_sha256']!=stage['prompt_sha256']
                or req['rendered_prompt_sha256']!=stage['rendered_prompt_sha256']
                or stage['capacity_tokens']!=res.get('prompt_eval_count')
                or res.get('done') is not True or res.get('done_reason')!='stop'):
                raise engine.RunError('H0请求或响应校验不符。')
        try:
            extraction=engine.parse_json(responses[0]['response'])
            final=engine.parse_json(responses[1]['response'])
            if not isinstance(extraction,dict) or extraction.get('tumors')!=[] or not isinstance(final,dict) or final.get('Evidence_level') not in ('',None):continue
            engine.validate_final(final,allow_missing_grade=True)
        except engine.RunError:continue
        result=copy.deepcopy(old);result.pop('error',None)
        result.update(status='grade_unavailable',final=final,classification_status='valid',
            evidence=[],tumors=[],events=[],relations=[],unmatched_evidence=0,
            evidence_note='保留原H0模型结论；未提取到肿瘤事件，证据等级未评定，不由程序补判。',
            recovery=dict(original_run_id=run_id,original_index=index,recovered_at=app.now(),
                app_version=engine.APP_VERSION,raw_log_sha256=engine.sha(log.read_text()),inference_calls=0,
                helper_sha256=engine.sha(Path(__file__).read_text()),
                policy='offline_empty_extraction_missing_grade_validation_only; model_fields_unchanged'),
            **grade_metadata(final,[]))
        changes.append((index,result))
    if not changes:raise engine.RunError('没有符合条件的H0空提取等级恢复记录。')
    rid='H0_RECOVERED_'+run_id+'_'+secrets.token_hex(2);target=root/'runs'/rid
    shutil.copytree(source,target,ignore=shutil.ignore_patterns('run.json'))
    for index,result in changes:app.atomic(target/'cases'/f'{index:06d}.json',result)
    derived=copy.deepcopy(run)
    derived.update(id=rid,status='completed',created_at=app.now(),completed_at=app.now(),current_index=None,
        pause_requested=False,current_stage='H0空提取结论已恢复，等级未评定；其他技术失败保留',
        file_name='H0 技术恢复 · '+run['file_name'],
        recovery=dict(original_run_id=run_id,app_version=engine.APP_VERSION,changed_cases=len(changes),
            inference_calls=0,policy='binary_result_preserved; missing_grade_not_imputed; damaged_extraction_not_recovered'))
    app.atomic(target/'run.json',derived)
    return dict(run_id=rid,changed_cases=len(changes),total=run['total'],inference_calls=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run_id')
    parser.add_argument('--data-dir',default=str(engine.ROOT/'LOCAL_DATA_PRIVATE/v0_1'))
    args=parser.parse_args();print(json.dumps(recover_run(args.data_dir,args.run_id),ensure_ascii=False))
