"""Conservative, source-verifiable post-processing for optional SPC runs."""
import datetime
import re


_ESOPHAGUS = r'食[管道](?:[上下中]段|胸段)?'
_OTHER_SITE = r'胃(?:窦|体|底|角)|直肠|结肠|肺(?:[上下中]叶)?'
_SQUAMOUS = r'(?:鳞状细胞癌|鳞癌)'
_ADENO = '腺癌'


def _specimen(site, histology):
    return rf'[（(][ \t]*(?:{site})[ \t]*[）)][ \t]*[：:]?[ \t]*(?:(?:高|中|低)分化)?{histology}'


def _pair(first, second):
    return rf'(?:{first}[ \t]*[，,、；;][ \t]*{second}|{second}[ \t]*[，,、；;][ \t]*{first})'


_PAIR = re.compile(
    r'(?:(?P<date>\d{4}[.\-/]\d{1,2}[.\-/]\d{1,2})[ \t]*)?'
    r'病理(?:报告|诊断)?[ \t]*[：:][ \t]*(?:'
    + _pair(_specimen(_ESOPHAGUS, _SQUAMOUS), _specimen(_OTHER_SITE, _ADENO))
    + '|'
    + _pair(_specimen(_ESOPHAGUS, _ADENO), _specimen(_OTHER_SITE, _SQUAMOUS))
    + r')(?=[ \t]*[。；;\n]|[ \t]*$)'
)
_CONFLICT = re.compile(
    rf'(?:{_ESOPHAGUS}[^。；;\n]{{0,40}}(?:转移至|侵犯|累及)[^。；;\n]{{0,8}}(?:{_OTHER_SITE})'
    rf'|(?:{_OTHER_SITE})[^。；;\n]{{0,40}}(?:来源于|源于)[^。；;\n]{{0,8}}{_ESOPHAGUS})'
)
_RULE = 'paired_specimen_pathology_override'


def apply_override(source, result):
    final = result.get('final', {})
    if final.get('is_spc') is not False or _CONFLICT.search(source):
        return result
    matches = list(_PAIR.finditer(source))
    if len({match.group(0) for match in matches}) != 1:
        return result
    match = matches[0]
    date = match.group('date')
    try:
        report_date = datetime.date(*(int(part) for part in re.split(r'[.\-/]', date))) if date else None
    except ValueError:
        report_date = None
    span = dict(quote=match.group(0), start=match.start(), end=match.end(),
                matched=True, purpose='independence', selected=True)
    corrected = dict(final, is_spc=True, SPC_type=3, Evidence_level='A',
        reason='同一病理报告分别记录食管及另一器官标本，且明确为不同的侵袭性组织学类型。已按可核验的病理规则校正阴性结论。',
        review_required=True, uncertainty_summary='Python 规则已改判，需核对两处病理及其独立性。')
    return dict(result, final=corrected, model_final=final, conclusion_source='python_override',
        review_required=True, uncertainty_summary=corrected['uncertainty_summary'],
        evidence=[*result.get('evidence', []), span],
        program_flags=[*result.get('program_flags', []), _RULE],
        final_field_reconciliation=dict(code=_RULE, original=final, corrected=corrected,
            pathology_proofs=[span], report_date=report_date.isoformat() if report_date else None))
