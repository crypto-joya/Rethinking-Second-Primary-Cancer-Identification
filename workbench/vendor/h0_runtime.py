"""H0 technical recovery around the original unconstrained v5r generation."""

from vendor.extraction_normalization import H0_EVENT_FIELDS


def validate_extraction(value):
    from engine import RunError
    if not isinstance(value, dict) or not isinstance(value.get('tumors'), list):
        raise RunError('提取阶段未返回肿瘤事件列表。')
    for tumor in value['tumors']:
        if not isinstance(tumor, dict) or not all(isinstance(tumor.get(k), str) for k in H0_EVENT_FIELDS):
            raise RunError('提取事件缺少部位、病理、日期或证据原句。')
    return value


def validate_decision(value):
    from engine import validate_final
    if not isinstance(value, dict):
        return validate_final(value)
    candidate = dict(value)
    for key in ('Evidence_level', 'reason'):
        field = candidate.get(key)
        if field is None or isinstance(field, str) and not field.strip():
            candidate[key] = ''
    return validate_final(candidate, allow_missing_grade=True, allow_missing_reason=True)


def generate_step(inference, model, prompt, stage, source_chars, validator, *, recover_duplicate_prefix=False):
    from engine import RunError
    retryable = {
        '提取结果连续重复；本次生成已停止。',
        '提取结果出现完全重复的事件；本次生成已停止。',
        '模型未返回有效JSON；本例没有SPC结论。',
        '模型输出达到长度上限；本例按失败保存，不生成SPC结论。',
        '提取阶段未返回肿瘤事件列表。',
        '提取事件缺少部位、病理、日期或证据原句。',
        '证据等级或判断理由缺失。',
        '结论缺少有效的is_spc布尔值。',
        'SPC_type必须为0、1、2或3。',
        'SPC结论与SPC_type矛盾；需要复核。',
    }
    audit = dict(stage=stage, maximum_retries=1, attempts=[])
    for attempt in range(2):
        name = stage if attempt == 0 else stage + '_技术重试_1'
        entry = dict(stage=name, accepted=False)
        audit['attempts'].append(entry)
        feedback = '' if attempt == 0 else (
            '\n\nOUTPUT PROTOCOL RETRY. The preceding attempt was rejected: ' + audit['attempts'][0]['error'] +
            '\nRe-read the allowed input above and return one complete JSON object using the format specified above. '
            'Do not repeat identical tumor entries or loop over the same event. Escape quotation marks correctly. '
            'Do not fabricate diagnoses, evidence, dates, or evidence grades. '
            'This feedback supplies no clinical answer. Preserve uncertainty. No text outside JSON.'
        )
        try:
            value = inference.generate(model, prompt + feedback, name, source_chars)
            value = validator(value)
        except RunError as error:
            entry['error'] = str(error)
            prefix = getattr(error, 'duplicate_extraction_prefix', None)
            if attempt == 1 and recover_duplicate_prefix and prefix:
                try:
                    value = validator({'tumors': prefix})
                except RunError:
                    pass
                else:
                    entry['partial_extraction_used'] = True
                    audit['extraction_incomplete'] = True
                    return value, audit
            if str(error) not in retryable or attempt == 1:
                partial = dict(getattr(error, 'partial_result', {}))
                partial['technical_recovery'] = audit
                error.partial_result = partial
                raise
        else:
            entry['accepted'] = True
            return value, audit


def grade_metadata(final, tumors):
    metadata = {}
    notes = []
    if not tumors:
        metadata['empty_extraction'] = True
        notes.append('提取结果为空，请核查原文是否含有遗漏的肿瘤事件。')
    if final.get('Evidence_level') in ('', None):
        metadata.update(grade_status='unavailable', grade_note='模型未报告证据等级。')
        notes.append(metadata['grade_note'])
    elif not tumors:
        metadata.update(grade_status='reported_without_extracted_events',
            grade_note='事件列表为空，请核对模型报告的证据等级。')
    if not final.get('reason'):
        notes.append('模型未返回判断理由。')
    if notes:
        metadata.update(review_required=True, uncertainty_summary=' '.join(notes))
    return metadata
