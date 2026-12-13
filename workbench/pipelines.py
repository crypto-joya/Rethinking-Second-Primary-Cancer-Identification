"""Versioned upstream mechanisms with the workbench's local transport."""
from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import shutil

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor'))
SOURCES = ROOT / 'vendor/latest_sources'
VERSIONS = json.loads((ROOT/'vendor/pipeline_versions.json').read_text())
OVERRIDE_METHODS = frozenset({'E1', 'E1_UI', 'H0', 'H1', 'TIMELINE', 'TIMELINE_V2'})


def source_version(method, override=False):
    metadata = {key: value for key, value in VERSIONS[method].items() if key != 'without_override'}
    if method == 'TIMELINE_V2' and not override:
        metadata.update(VERSIONS[method]['without_override'])
    return metadata


def implementation_fingerprint():
    files = [ROOT/'app.py', ROOT/'engine.py', ROOT/'pipelines.py', ROOT/'case_library.py', *sorted((ROOT/'vendor').glob('*.py')),
             ROOT/'vendor/pipeline_versions.json', ROOT/'vendor/deepseek_raw_request_calibration.json', *sorted(SOURCES.glob('*.py'))]
    return hashlib.sha256(b''.join(p.relative_to(ROOT).as_posix().encode()+p.read_bytes() for p in files)).hexdigest()


def snapshot_sources(directory, method, override=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    key = method.split('_UI')[0] if method.endswith('_UI') else method
    metadata = verify_sources(key, override)
    for name in [metadata['source'], *metadata.get('companions',{})]:
        shutil.copyfile(SOURCES/name, directory/name)
    for file in [ROOT/'app.py', ROOT/'engine.py', ROOT/'pipelines.py', ROOT/'case_library.py', *sorted((ROOT/'vendor').glob('*.py')),
                 ROOT/'vendor/pipeline_versions.json', ROOT/'vendor/deepseek_raw_request_calibration.json']:
        target = directory/file.relative_to(ROOT)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(file,target)
    manifest = dict(method=method, **metadata, implementation_sha256=implementation_fingerprint())
    (directory/'source_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    return manifest


def load_source(name, filename):
    spec = importlib.util.spec_from_file_location(name, SOURCES/filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def verify_sources(method, override=False):
    metadata = source_version(method, override)
    files = {metadata['source']: metadata['sha256'], **metadata.get('companions', {})}
    for filename, expected in files.items():
        if hashlib.sha256((SOURCES/filename).read_bytes()).hexdigest() != expected:
            raise ValueError('脚本校验失败：' + filename)
    if metadata.get('normalization_sha256'):
        if hashlib.sha256((ROOT/'vendor/extraction_normalization.py').read_bytes()).hexdigest() != metadata['normalization_sha256']:
            raise ValueError('提取去重与定位机制校验失败。')
    if metadata.get('h0_runtime_sha256'):
        if hashlib.sha256((ROOT/'vendor/h0_runtime.py').read_bytes()).hexdigest() != metadata['h0_runtime_sha256']:
            raise ValueError(method + '技术恢复机制校验失败。')
    if metadata.get('timeline_output_sha256'):
        if hashlib.sha256((ROOT/'vendor/timeline_output.py').read_bytes()).hexdigest() != metadata['timeline_output_sha256']:
            raise ValueError('Timeline v2输出恢复机制校验失败。')
    if metadata.get('single_call_runtime_sha256'):
        if hashlib.sha256((ROOT/'vendor/single_call_runtime.py').read_bytes()).hexdigest() != metadata['single_call_runtime_sha256']:
            raise ValueError('Single call运行时重复检测机制校验失败。')
    if metadata.get('regex_mechanism_sha256'):
        if hashlib.sha256((ROOT/'vendor/regex_mechanism.py').read_bytes()).hexdigest() != metadata['regex_mechanism_sha256']:
            raise ValueError('Regex基线机制校验失败。')
    if metadata.get('mechanism_sha256'):
        if hashlib.sha256((ROOT/'vendor/iterative_mechanism.py').read_bytes()).hexdigest() != metadata['mechanism_sha256']:
            raise ValueError('Iterative机制校验失败。')
    return metadata


def regex_case(case, inference):
    import time
    from vendor import regex_mechanism as mechanism
    from engine import locate_quote
    verify_sources('RULE_BASED')
    source = case['timeline_text']
    started = time.perf_counter()
    tumors = mechanism.extract_tumors_from_text(source)
    final = mechanism.judge_spc(tumors)
    elapsed = time.perf_counter() - started
    evidence = []
    for tumor in tumors:
        for quote in [tumor['evidence'], *tumor.get('linked_followup_mentions', [])]:
            evidence.extend(locate_quote(source, quote, purpose='extraction'))
    if inference is not None:
        inference.stages.append(dict(stage='Regex提取与规则判定', execution_kind='regex',
            model='', source_chars=len(source), input_submitted=False, source_truncated=False,
            rule_elapsed_seconds=elapsed, source_processed=True))
    return dict(final=final, tumors=tumors, evidence=evidence, events=[], relations=[],
        processed_chars=len(source), conclusion_source='regex_rules', execution_kind='regex',
        rule_applied=final.get('rule_applied', ''), model_calls=0,
        review_required=False, uncertainty_summary='',
        evidence_note='纯Regex候选提取及固定规则判定；高亮为规则提取原句，不是模型引用或临床确诊。',
        unmatched_evidence=sum(not item['matched'] for item in evidence))


shared = load_source('timeline_shared', 'timeline_shared.py')
single = load_source('workbench_single_v4_2_0', VERSIONS['TIMELINE']['source'])
chronology = load_source('workbench_timeline_v2', source_version('TIMELINE_V2')['source'])
chronology_override = load_source('workbench_timeline_v2_override', source_version('TIMELINE_V2', True)['source'])
# The canonical module emits patient identifiers to stdout during CLI batches.
# The workbench instead reports stages through its private per-run callback.
chronology.print = lambda *args, **kwargs: None
chronology_override.print = chronology.print


def _timeline_result(state, source, records, is_single):
    from engine import RunError
    if is_single:
        tumors = state.get('tumors', [])
        events = state.get('events', [])
        relations = state.get('relations', [])
    else:
        ledger = state.get('ledger', {})
        tumors = list(ledger.get('tumors', {}).values())
        relations = list(ledger.get('relations', {}).values())
        ordered = sorted(records, key=lambda r:(r['document_date'] or '9999', r['start']))
        events = [dict(action, record_id=record['record_id'], document_date=record['document_date'])
                  for record, step in zip(ordered, state.get('steps', [])) for action in step['actions']]
    spans = []
    by_record = {r['record_id']:r for r in records}
    final = state.get('final', {})
    selected = {final.get('index_tumor_id'), final.get('second_primary_tumor_id')} - {'', None}
    def locate(ref, purpose, tumor_id=''):
        record = by_record.get(ref.get('record_id'))
        quote = ref.get('quote', '')
        start = record['text'].find(quote) if record and quote else -1
        spans.append(dict(quote=quote, record_id=ref.get('record_id'),
            start=record['start']+start if start>=0 else None,
            end=record['start']+start+len(quote) if start>=0 else None,
            matched=start>=0, purpose=purpose, tumor_id=tumor_id, selected=tumor_id in selected))
    for tumor in tumors:
        for ref in tumor.get('evidence', []): locate(ref, 'diagnosis', tumor.get('tumor_id',''))
    for relation in relations:
        for ref in relation.get('support', []) + relation.get('opposition', []): locate(ref, 'independence')
    result = dict(tumors=tumors, events=events, relations=relations, evidence=spans,
        step_validation_retries={key.removesuffix('_validation_retries'): value
            for key, value in state.items() if key.endswith('_validation_retries') and value},
        step_validation_outputs={key.removesuffix('_validation_retries'): {
            name: output for name, output in state.items()
            if name.startswith(key.removesuffix('_validation_retries') + '_')
            and (name.endswith('_raw_output') or name.endswith('_format_repair'))}
            for key, value in state.items() if key.endswith('_validation_retries') and value},
        final_field_reconciliation=state.get('final_field_reconciliation', {}),
        evidence_reviews=state.get('evidence_reviews', {}),
        final_consistency_review=state.get('final_consistency_review', {}),
        tumor_history=state.get('ledger', {}).get('tumor_history', []),
        reason_validation_status=state.get('reason_validation_status', ''),
        sentence_deduplication=state.get('sentence_deduplication', {}),
        binary_validation_status=state.get('binary_validation_status', ''),
        type_validation_status=state.get('type_validation_status', ''),
        reference_issues=state.get('reference_issues', []),
        id_recovery_audit=state.get('id_recovery_audit', []),
        unresolved_id_relations=state.get('unresolved_id_relations', []),
        pipeline_status=state['status'], program_flags=state.get('program_flags',[]),
        review_issues=state.get('review_issues',[]),
        review_required=bool(final.get('review_required') or state.get('program_flags') or state.get('review_issues')),
        uncertainty_summary=final.get('uncertainty_summary',''),
        unmatched_evidence=sum(not s['matched'] for s in spans), evidence_note='')
    if state['status'] not in ('classified','classified_flagged'):
        error = RunError('时间推理未完成：' + state.get('failure_code', state['status']))
        error.partial_result = result
        raise error
    # Clinical inconsistencies remain visible review flags under the upstream
    # v2.1.0/v4.2.0 protocol; do not replace that policy with baseline validation.
    if is_single and state.get('binary_validation_status') == 'needs_review':
        return dict(result, final=final, model_final=final, classification_status='conflict',
                    error='结论冲突：先展示模型原始结构化判断；缺少第二原发编号，且需核对理由，待人工复核。')
    return dict(result, final=final)


def timeline_case(case, config, inference):
    from engine import RunError
    from vendor.timeline_output import REPETITION_MESSAGE, recover_step

    method = config['method']
    override = config.get('python_override') is True
    verify_sources(method, override)
    module = single if method == 'TIMELINE' else chronology
    if method == 'TIMELINE_V2' and override:
        module = chronology_override
    source = case['timeline_text']
    records = module.s.records_from_source(source) if method == 'TIMELINE' else module.records_from_source(source)
    by_record = {r['record_id']:r for r in records}
    single_audit = {}
    def representation(catalog, record=None):
        intervals = []
        for ref in catalog.values():
            if record and ref['record_id'] != record['record_id']: continue
            item = by_record[ref['record_id']]
            at = item['text'].find(ref['quote'])
            if at >= 0: intervals.append([item['start']+at,item['start']+at+len(ref['quote'])])
        inference.source_representation = dict(source_view='canonical_evidence_catalog', source_spans=intervals,
            record_scope_span=[record['start'],record['end']] if record else [0,len(source)],
            input_representation_note='按原脚本转换为证据目录；同记录重复引用合并，纯空白不进入目录。原文另行完整保存。')
        return sum(end-start for start,end in intervals)
    class Client:
        def generate_patient(self, case_id, prompt, schema):
            _, catalog = module.whole_catalog(source)
            count = representation(catalog)
            from vendor.single_call_runtime import generate_step
            return generate_step(inference, config['model'], prompt, count, schema, single_audit)
        def generate(self, case_id, stage, prompt):
            record_id = stage.removeprefix('chronological_').split('_')[0]
            record = by_record.get(record_id)
            schema = module.final_wire_schema() if stage.startswith('classification') else module.wire_schema(module.prompt_catalog(prompt))
            if method == 'TIMELINE_V2' and record:
                schema['properties']['record_id'] = module.enum([record_id])
            count = representation(module.prompt_catalog(prompt),record) if record else 0
            if not record: inference.source_representation = dict(source_view='accumulated_memory')
            try:
                return inference.generate_raw(config['model'], prompt, stage, count, schema)
            except RunError as error:
                if method != 'TIMELINE_V2' or not record or str(error) != REPETITION_MESSAGE:
                    raise
                feedback = ('\n\nTECHNICAL RETRY: The previous JSON output looped on an evidence identifier. '
                            'Regenerate the complete JSON for this same record. '
                            'List each evidence identifier at most once per action. Preserve the supplied clinical criteria.')
                try:
                    return inference.generate_raw(config['model'], prompt + feedback,
                        stage + '_output_retry_1', count, schema)
                except RunError as retry_error:
                    if str(retry_error) != REPETITION_MESSAGE:
                        raise
                    for attempt, aborted in [('retry', retry_error), ('initial', error)]:
                        raw = getattr(aborted, 'partial_response', {}).get('response', '')
                        step = recover_step(raw, schema)
                        if step is None:
                            continue
                        try:
                            module.validate_schema(step, schema)
                        except module.TechnicalFailure:
                            continue
                        output = json.dumps(step, ensure_ascii=False)
                        module.atomic(checkpoint.parent / (stage + '_loop_recovery.json'),
                            dict(stage=stage, record_id=record_id, attempt=attempt,
                                 actions=len(step['actions']), digest=module.digest(output)))
                        return output
                    raise
    temporary = None
    directory = getattr(inference, 'case_directory', None)
    if directory is None:
        temporary = tempfile.TemporaryDirectory(prefix='spc_pipeline_')
        directory = temporary.name
    checkpoint = Path(directory)/'canonical_checkpoint.json'
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    try:
        try:
            state = module.process_case(case['patient_id'], source, Client(), checkpoint)
        except Exception as error:
            if checkpoint.exists():
                state = json.loads(checkpoint.read_text())
                state.update(status='technical_failure',failure_code=str(error))
                try:
                    _timeline_result(state,source,records,method=='TIMELINE')
                except Exception as partial:
                    error.partial_result = dict(getattr(partial,'partial_result',{}),
                                                **getattr(error,'partial_result',{}))
                    if single_audit:
                        error.partial_result['technical_recovery'] = {'single_call': single_audit}
            raise
        result = _timeline_result(state, source, records, method == 'TIMELINE')
        if single_audit:
            result['technical_recovery'] = {'single_call': single_audit}
            module.s.atomic(checkpoint.parent/'single_call_technical_recovery.json', single_audit)
            if len(single_audit['attempts']) > 1:
                result['review_required'] = True
        recoveries = []
        for marker in sorted(checkpoint.parent.glob('chronological_*_loop_recovery.json')):
            recovery = json.loads(marker.read_text())
            raw = state.get(recovery['stage'] + '_raw_output', '')
            if recovery['stage'].endswith('_format_repair'):
                raw = state.get(recovery['stage'], {}).get('raw_output', '')
            if raw and module.digest(raw) == recovery['digest']:
                recoveries.append(recovery)
        if recoveries:
            result.update(extraction_incomplete=True, review_required=True,
                          timeline_loop_recoveries=recoveries)
        return result
    finally:
        if temporary: temporary.cleanup()


def iterative_case(case, config, inference):
    from engine import RunError, locate_quote, parse_json
    from vendor import iterative_mechanism as mechanism
    verify_sources('ITERATIVE')
    source = case['timeline_text']
    inference.extraction_source = source
    raw = inference.generate_raw(config.get('extract_model') or config['model'], mechanism.extract_prompt(source),
                                 '肿瘤事件提取', len(source), source_span=(0,len(source)))
    from engine import parse_extraction_details
    extracted, parsing = parse_extraction_details(raw, source)
    if parsing.get('evidence_json_repair') and getattr(inference,'stages',None):
        inference.stages[-1]['output_parsing']=parsing
    if not isinstance(extracted, dict) or not isinstance(extracted.get('tumors'), list):
        raise RunError('提取阶段未返回肿瘤事件列表。')
    tumors = extracted['tumors']
    spans = []
    for tumor in tumors:
        if not isinstance(tumor,dict) or not all(isinstance(tumor.get(k),str) for k in ['site','histology','date','evidence']):
            raise RunError('提取事件缺少部位、病理、日期或证据原句。')
    from vendor.extraction_normalization import deduplicate_events
    tumors,deduplication=deduplicate_events(tumors)
    for tumor in tumors:
        spans += locate_quote(source,tumor['evidence'],purpose='extraction')
    rounds = 0
    def call(prompt, stage):
        nonlocal rounds
        rounds += 1
        return inference.generate_raw(config['model'], prompt, f'{stage}_{rounds}', 0)
    final, last_raw, trace = mechanism.process_reasoning(tumors, source, call)
    return dict(final=final, tumors=tumors, events=[], relations=[], evidence=spans,
        extraction_deduplication=deduplication,
        iterative_trace=trace, program_flags=[c['rule_id'] for c in trace.get('open_checks',[])],
        review_required=bool(trace.get('program_unresolved')), uncertainty_summary='',
        evidence_note='原版Iterative提取证据；规则仅反馈给模型复核，不自动改判。',
        unmatched_evidence=sum(not s['matched'] for s in spans))


def submitted_coverage(stages, total):
    intervals = sorted(span for s in stages if s.get('input_submitted')
                       for span in s.get('source_spans', [s['source_span']] if s.get('source_span') else []))
    if not intervals:
        return max((s.get('source_chars',0) for s in stages if s.get('input_submitted')),default=0)
    end = 0; count = 0
    for start, stop in intervals:
        count += max(0,min(total,stop)-max(end,start))
        end = max(end,stop)
    return count


def records_covered(stages,total):
    return submitted_coverage([dict(input_submitted=s.get('input_submitted'),
        source_span=s.get('record_scope_span')) for s in stages],total)
