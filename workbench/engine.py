"""Local inference adapters. Python transports and validates; the LLM decides SPC."""
from __future__ import annotations
import copy
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP_VERSION = '0.3.30'
DEFAULT_CONTEXT = 32768
DEEPSEEK_CONTEXT = 131072
# These renderers have a native /api/generate interface and may not expose a
# GGUF tokenizer (for example the Apple Silicon MLX versions).
NATIVE_RENDERERS = {'gemma4', 'gemma4-small', 'gemma4-large', 'qwen3.8'}
NATIVE_ARCHITECTURES = {'gemma4', 'qwen3_5'}
sys.path.insert(0, str(ROOT / 'vendor'))
from vendor import e0_prompts, e1_prompts, h0_prompts, h1_prompts
from pipelines import single as timeline, VERSIONS, OVERRIDE_METHODS, source_version, verify_sources

V5R_HYBRID_METHODS = frozenset({'H0', 'H1'})

METHODS = [
    dict(id='RULE_BASED', name='Rule-based · 纯Regex规则', calls=0, evidence=True,
         requires_model=False, uses_extraction=False,
         description='正则提取候选肿瘤并按固定规则判定；不调用模型，不使用案例库或可选强制改判。'),
    dict(id='E1_UI', name='E1 · 证据定位版', calls=1, version='ui-3', evidence=True,
         description='完整病历直接判断；由同一分类值生成结论和类型，提示核对既往癌及边界病变。可选启用证据校验＋强制改判，保留模型原判。'),
    dict(id='H1_UI', name='H1 · 证据定位版', calls=2, version='ui-3', evidence=True,
         description='S4提取后判断；由同一分类值生成结论和类型，仅引用提取原句。'),
    dict(id='ITERATIVE', name='Iterative', calls='2–4', evidence=True, uses_extraction=True,
         description='S4提取、初次判断及最多两轮反馈复核；保留v1.1.0优先复核机制。'),
    dict(id='TIMELINE_V2', name='Timeline reasoning v2', calls='日期记录数＋1（必要时格式修复及最多两次步骤重试）', evidence=True,
         description='按日期更新肿瘤记忆，再综合判断。开启强制改判时使用 v2.2.1。'),
    dict(id='TIMELINE', name='Timeline single call', calls='1–2（仅技术失败重试一次）', evidence=True,
         description='v4.2.6运行时流式检测事件重复两轮，触发后中止并最多重试一次；保留全部原始输出。'),
    dict(id='E0', name='E0 · 原版提示词', calls=1, version='frozen-20261117', evidence=False,
         description='端到端，无study criteria；原版未要求返回证据定位。'),
    dict(id='E1', name='E1 · 原版提示词', calls=1, version='frozen-20261117', evidence=False,
         description='端到端，包含study criteria；原版未要求返回证据定位。可选启用证据校验＋强制改判，保留模型原判。'),
    dict(id='H0', name='H0 · 原版提示词', calls='2–4', version='frozen-20261117', evidence=True,
         description='原版v5r提示词；每阶段最多1次技术重试，重复中止后使用不完整提取时标记待复核。'),
    dict(id='H1', name='H1 · 原版提示词', calls='2–4', version='frozen-20261117', evidence=True,
         description='原版S4提取后判断，包含study criteria；每阶段最多1次技术重试，提取未完成时标记待复核。'),
]
for method in METHODS:
    if method['id'] in VERSIONS:
        method.update(source_version(method['id']))
    method['supports_python_override'] = method['id'] in OVERRIDE_METHODS
    method['requires_model'] = method.get('requires_model', True)
    method['uses_extraction'] = method.get('uses_extraction', method['id'].startswith('H'))
    method['name'] += ' · ' + method['version']
# The seven canonical methods are the primary choices. UI prompt extensions
# remain separate so historical batches keep their original meaning.
METHODS.sort(key=lambda m: ['RULE_BASED','E0','E1','H0','H1','ITERATIVE','TIMELINE_V2','TIMELINE','E1_UI','H1_UI'].index(m['id']))
METHOD_MAP = {m['id']: m for m in METHODS}
MODULES = {'E0': e0_prompts, 'E1': e1_prompts, 'H0': h0_prompts, 'H1': h1_prompts}
EXPERIENCE_STAGES = {'肿瘤事件提取', '完整病历判断', '基于提取结果判断', 'timeline_single_call'}


class RunError(Exception):
    pass


def default_context(model):
    return DEEPSEEK_CONTEXT if model.lower().removeprefix('library/') == 'deepseek-r1:32b' else DEFAULT_CONTEXT


def model_context_limit(info):
    return max((v for k, v in info.get('model_info', {}).items()
                if k.endswith('.context_length') and type(v) is int and v > 0), default=0)


def effective_default_context(model, info):
    preferred = default_context(model)
    return min(preferred, model_context_limit(info) or preferred)


def normalize_experience_cards(cards):
    if not isinstance(cards, list):
        raise RunError('案例库须为JSON数组。')
    normalized = []
    ids = set()
    for card in cards:
        if not isinstance(card, dict):
            raise RunError('案例条目必须包含 id、keywords 和 lesson。')
        identifier, keywords, lesson = (card.get(k) for k in ('id', 'keywords', 'lesson'))
        if (not isinstance(identifier, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', identifier)
                or identifier in ids or not isinstance(keywords, list) or not 1 <= len(keywords) <= 30
                or any(not isinstance(k, str) or not 2 <= len(k.strip()) <= 80 for k in keywords)
                or not isinstance(lesson, str) or not 1 <= len(lesson.strip()) <= 1200):
            raise RunError('案例条目格式错误：ID须唯一，关键词限1–30个，每个2–80字符，处理方式须为1–1200字符。')
        extra = {}
        for key, limit in [('source_case', 64), ('case_summary', 1200)]:
            if key in card:
                value = card[key]
                if not isinstance(value, str) or not 1 <= len(value.strip()) <= limit:
                    raise RunError('来源案例编号最多64字符，案例摘要最多1200字符。')
                extra[key] = value.strip()
        if 'title' in card:
            if not isinstance(card['title'],str) or not 1 <= len(card['title'].strip()) <= 100:
                raise RunError('经验标题须为1至100字符。')
            extra['title']=card['title'].strip()
        if 'co_cues' in card or 'scope' in card:
            cues=card.get('co_cues')
            if (not isinstance(cues,list) or not 1 <= len(cues) <= 30 or
                any(not isinstance(v,str) or not 2 <= len(v.strip()) <= 80 for v in cues)
                or card.get('scope') not in ('local','patient')):
                raise RunError('共同线索或检索范围无效。')
            extra.update(co_cues=list(dict.fromkeys(v.strip() for v in cues)),scope=card['scope'])
        ids.add(identifier)
        normalized.append(dict(id=identifier, keywords=list(dict.fromkeys(k.strip() for k in keywords)),
                               lesson=lesson.strip(), **extra))
    return normalized


def find_experience_cards(source, cards):
    # Match original character offsets so the audit quotes can be checked directly.
    def hits(words):
        pattern='|'.join(re.escape(k) for k in sorted(words,key=len,reverse=True))
        return list(re.finditer(pattern,source,re.I))
    blocks=[m.start() for m in re.finditer(r'【\d{4}-\d{2}-\d{2}】',source)]
    from bisect import bisect_left,bisect_right
    text = source.casefold()
    ranked = []
    for card in cards:
        keywords = [k for k in card['keywords'] if k.casefold() in text]
        if not keywords:
            continue
        audit=[]
        if card.get('co_cues'):
            second=hits(card['co_cues'])
            positions=[m.start() for m in second]
            best=None
            for first in hits(keywords):
                pos=bisect_left(positions,first.start())
                for other in second[max(0,pos-1):pos+2]:
                    lo,hi=sorted([first.start(),other.start()])
                    if first.start()<other.end() and other.start()<first.end():continue
                    if card['scope']=='local' and (hi-lo>180 or bisect_right(blocks,lo)!=bisect_right(blocks,hi)):continue
                    score=(hi-lo,-len(first.group()),-len(other.group()),lo)
                    if best is None or score<best[0]:best=(score,first,other)
            if best is None:continue
            selected=best[1:]
        else:
            selected=hits([max(keywords,key=len)])[:1]
        for m in selected:
            audit.append(dict(quote=m.group(),start=m.start(),end=m.end()))
        ranked.append((max(map(len,keywords)),len(keywords),dict(card,trigger_spans=audit)))
    ranked.sort(key=lambda match: (-match[0], -match[1]))
    return [card for _, _, card in ranked]


def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def parse_json(raw):
    return parse_json_details(raw)[0]


def parse_json_details(raw):
    """Accept identical complete objects; audit interstitial presentation text.

    Never select between differing objects, skip malformed containers, or accept
    trailing prose after the final object. Prose between identical objects is
    preserved in the original response and explicitly requires output review.
    """
    def unique_keys(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError('duplicate_json_key')
            obj[key] = value
        return obj
    def unfence(text):
        return re.sub(r'(?m)^[ \t]*```(?:json)?[ \t\r]*$', '', text, flags=re.I).strip()
    raw = re.sub(r'<think\b[^>]*>.*?</think\s*>', '', raw or '', flags=re.S | re.I).strip()
    raw = re.sub(r'^```(?:json)?\s*|\s*```$', '', raw, flags=re.I)
    try:
        return json.loads(raw, object_pairs_hook=unique_keys), dict(json_object_count=1, identical_duplicates_removed=0)
    except ValueError:
        try:
            decoder = json.JSONDecoder(object_pairs_hook=unique_keys)
            start = raw.index('{')
            prefix = unfence(raw[:start])
            if any(char in prefix for char in '{}[]'):
                raise ValueError('unparsed_json_container')
            value, end = decoder.raw_decode(raw[start:])
            if not isinstance(value, dict):
                raise ValueError('output_not_object')
            tail = raw[start + end:].strip()
            canonical = json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'))
            count = 1
            presentation = [prefix] if prefix else []
            while tail:
                if not unfence(tail):
                    break
                start = tail.index('{')
                gap = unfence(tail[:start])
                if any(char in gap for char in '{}[]'):
                    raise ValueError('unparsed_json_container')
                other, end = decoder.raw_decode(tail[start:])
                if not isinstance(other,dict) or json.dumps(other,ensure_ascii=False,sort_keys=True,separators=(',',':')) != canonical:
                    raise ValueError('conflicting_json_objects')
                if gap:
                    presentation.append(gap)
                count += 1
                tail = tail[start + end:].strip()
            meta = dict(json_object_count=count, identical_duplicates_removed=count-1)
            if presentation:
                text = '\n'.join(presentation)
                meta.update(presentation_text_preserved=True, presentation_text_chars=len(text),
                            presentation_text_sha256=sha(text), requires_output_review=True)
            return value, meta
        except (ValueError, TypeError):
            raise RunError('模型未返回有效JSON；本例没有SPC结论。') from None


def with_output_format_review(result, stages):
    reviewed = [stage.get('stage', '未命名阶段') for stage in stages
                if stage.get('output_parsing', {}).get('requires_output_review')]
    if reviewed:
        recovered_qwen = any(stage.get('output_parsing', {}).get('qwen38_json_recovery') for stage in stages)
        note = ('已恢复 Qwen3.8 的 JSON 格式，保留原始响应和结构化判定。'
                '若重复对象的理由不同，请在原始响应中核对各份理由。'
                if recovered_qwen else
                '响应含JSON外说明文字；已保留一致的结构化输出，额外文字未用于自动改判，请核对原始响应。')
        result = dict(result, review_required=True,
            uncertainty_summary=result.get('uncertainty_summary') or note,
            output_format_review=dict(required=True, stages=reviewed, note=note))
    return result


_QWEN38_JSON_SEPARATOR = re.compile(r'(?:\s|</(?:think|thinking|br|antThthinking)>)*')
_QWEN38_JSON_FENCE_OPEN = re.compile(r'```(?:json)?[ \t]*\r?\n[ \t]*', re.I)
_QWEN38_JSON_FENCE_CLOSE = re.compile(r'[ \t]*\r?\n[ \t]*```[ \t]*(?=\r?\n|$)')
_QWEN38_EMPTY_TRAILING_FENCE = re.compile(r'\r?\n[ \t]*```[ \t]*\r?\n[ \t]*```\Z')
_QWEN38_MISSING_GRADE_QUOTE = re.compile(
    r'^(\{\s*"is_spc"\s*:\s*(?:true|false)\s*,\s*"SPC_type"\s*:\s*[0-3]\s*,'
    r'\s*"Evidence_level"\s*:\s*"[ABC])(\s*,\s*"reason"\s*:)')


def recover_qwen38_e1_json(raw):
    """Recover known Qwen JSON packaging defects after strict parsing fails."""
    text, repairs = _QWEN38_MISSING_GRADE_QUOTE.subn(r'\1"\2', raw.strip(), count=1)
    decoder = json.JSONDecoder()
    objects = []
    position = 0
    try:
        while position < len(text):
            fence = _QWEN38_JSON_FENCE_OPEN.match(text, position)
            if fence:
                position = fence.end()
            value, end = decoder.raw_decode(text, position)
            # Reparse this exact object with the existing duplicate-key checks.
            value, _ = parse_json_details(text[position:end])
            if set(value) != {'is_spc', 'SPC_type', 'Evidence_level', 'reason'}:
                raise ValueError('unexpected_fields')
            objects.append(validate_final(value))
            if fence:
                closing = _QWEN38_JSON_FENCE_CLOSE.match(text, end)
                if closing is None:
                    raise ValueError('unclosed_json_fence')
                end = closing.end()
            elif _QWEN38_EMPTY_TRAILING_FENCE.fullmatch(text, end):
                end = len(text)
            position = _QWEN38_JSON_SEPARATOR.match(text, end).end()
        first = objects[0]
        decision_fields = ('is_spc', 'SPC_type', 'Evidence_level')
        if any(any(item[key] != first[key] for key in decision_fields) for item in objects[1:]):
            raise ValueError('conflicting_decisions')
        # Prefer the first intact copy when the first object needed a quote repair.
        if repairs and len(objects) > 1:
            first = objects[1]
    except (ValueError, TypeError, IndexError, RunError):
        raise RunError('模型未返回有效JSON；本例没有SPC结论。') from None
    return first, dict(json_object_count=len(objects), identical_duplicates_removed=0,
                       qwen38_json_recovery=True, grade_delimiter_repaired=bool(repairs),
                       reason_variants=len({item['reason'] for item in objects}),
                       requires_output_review=True)


def validate_final(value, *, allow_missing_grade=False, allow_missing_reason=False):
    if not isinstance(value, dict) or type(value.get('is_spc')) is not bool:
        raise RunError('结论缺少有效的is_spc布尔值。')
    kind = value.get('SPC_type')
    if type(kind) is not int or kind not in (0, 1, 2, 3):
        raise RunError('SPC_type必须为0、1、2或3。')
    if value['is_spc'] != (kind != 0):
        raise RunError('SPC结论与SPC_type矛盾；需要复核。')
    missing_allowed = allow_missing_grade and value.get('Evidence_level') in ('', None)
    reason = value.get('reason')
    valid_reason = isinstance(reason, str) and (bool(reason.strip()) or allow_missing_reason)
    if (value.get('Evidence_level') not in ('A', 'B', 'C') and not missing_allowed) or not valid_reason:
        raise RunError('证据等级或判断理由缺失。')
    return value


def source_catalog(source):
    catalog = []
    for record in timeline.s.records_from_source(source):
        offset = record['start']
        for match in re.finditer(r'[^。\n]*[。\n]|[^。\n]+$', record['text']):
            quote = match.group()
            if quote.strip():
                catalog.append(dict(source_id=f'E{len(catalog)+1:05d}', record_id=record['record_id'],
                    date=record['document_date'], start=offset + match.start(), end=offset + match.end(), quote=quote))
    return catalog


def reference_schema(catalog):
    properties = dict(SPC_type={'type':'integer','enum':[0,1,2,3]},
        Evidence_level={'type':'string','enum':['A','B','C']},reason={'type':'string','minLength':1},
        review_required={'type':'boolean'},uncertainty_summary={'type':'string'},
        evidence={'type':'array','items':{'type':'object','properties':{
            'source_id':{'type':'string','enum':[c['source_id'] for c in catalog]},
            'purpose':{'type':'string','enum':['diagnosis','independence','assessment']}},
            'required':['source_id','purpose'],'additionalProperties':False}})
    return dict(type='object',properties=properties,required=list(properties),additionalProperties=False)


PROSTATE_HISTORY = re.compile(r'既往(?:有|确诊)?前列腺癌(?:病史)?|曾确诊前列腺癌|前列腺(?:癌|恶性肿瘤)个人史|前列腺癌病史')
BOUNDARY_LESION = re.compile(r'原位(?:鳞状细胞|鳞)?癌|上皮内瘤变|\bHGIN\b|\bcarcinoma in situ\b', re.I)
TUMOR_DIAGNOSIS_CUE = re.compile(
    r'(?:活检|病理|诊断)[^。；\n]{0,32}(?:鳞状细胞癌|鳞癌|腺癌|食[管道]癌|恶性肿瘤)'
    r'|(?:鳞状细胞癌|鳞癌|腺癌|食[管道]癌|恶性肿瘤)[^。；\n]{0,12}诊断明确'
)


def evidence_cues(catalog):
    cues = []
    for span in catalog:
        quote = span['quote']
        for clause in re.split(r'[。；;，,\n]', quote):
            match = PROSTATE_HISTORY.search(clause)
            if match and not re.search(r'家族史|父亲|母亲|否认|无|未见|排除|疑似|待排', clause[:match.start()]):
                cues.append(dict(span, cue='history', purpose='assessment', matched=True))
                break
        if BOUNDARY_LESION.search(quote):
            cues.append(dict(span, cue='boundary_lesion', purpose='assessment', matched=True))
        elif TUMOR_DIAGNOSIS_CUE.search(quote):
            cues.append(dict(span, cue='tumor_diagnosis', purpose='assessment', matched=True))
    return cues


_CUE_SITE = r'(?:食管|食道|胃|贲门|肺|肝|乳腺|前列腺|结直肠|结肠|直肠|胰腺|胆囊|胆管|肾|膀胱|宫颈|子宫内膜|卵巢|甲状腺|鼻咽|口咽|下咽|喉|舌|口腔|皮肤|肛管|十二指肠|小肠|胸腺)'
_CUE_HISTOLOGY = r'(?:鳞状细胞|鳞状|鳞|腺鳞|腺|印戒细胞|非小细胞|小细胞|未分化|神经内分泌|尿路上皮|基底细胞|透明细胞|黏液腺|粘液腺)'
SOURCE_TUMOR_MENTION = re.compile(
    r'(?:'+_CUE_SITE+r'癌|'+_CUE_HISTOLOGY+r'癌|恶性肿瘤|恶性黑色素瘤|淋巴瘤|白血病|骨髓瘤|肉瘤|转移瘤'
    r'|(?:'+_CUE_SITE+r'|'+_CUE_HISTOLOGY+r')[ \t]*CA(?![A-Za-z0-9_]|[ \t]*\d)'
    r'|内分泌肿瘤|浸润性癌|间质瘤|(?<![A-Za-z0-9_])GIST(?![A-Za-z0-9_])|癌(?:组织|细胞)'
    r'|\b(?:carcinoma|adenocarcinoma|lymphoma|leukemia|myeloma|sarcoma|melanoma)\b)'
    r'(?![ \t]*(?:相关)?(?:抗原|标志物))', re.I)
_CUE_UNCERTAIN = re.compile(r'不除外|不排除|不能排除|无法排除|尚难排除|疑似|疑诊|可疑|考虑|可能|待排|待证实')
_CUE_NEGATED_PREFIX = re.compile(r'(?:否认|未见|未发现|未查见|未检出|不支持|未提示|排除|无)[^。；;，,\n]{0,8}$')
_CUE_FAMILY = re.compile(r'家族史|父亲|母亲|兄弟|姐妹|祖父|祖母|外祖父|外祖母')


def source_review_cues(catalog):
    """Display-only source clues; never used to build a model prompt or verdict.

    Match wording even without a nearby diagnostic keyword. Context labels do
    not establish malignancy, patient ownership, independence or evidence grade.
    Keep the entire original sentence and offsets, including qualifying text.
    """
    cues=evidence_cues(catalog)
    covered={span['source_id'] for span in cues}
    for span in catalog:
        if span['source_id'] not in covered and SOURCE_TUMOR_MENTION.search(span['quote']):
            cues.append(dict(span,cue='tumor_mention',purpose='assessment',matched=True))
    for cue in cues:
        contexts=set()
        for clause in re.split(r'[。；;，,\n]',cue['quote']):
            matches=list(SOURCE_TUMOR_MENTION.finditer(clause))+list(BOUNDARY_LESION.finditer(clause))
            if not matches:continue
            family=bool(_CUE_FAMILY.search(clause))
            if family:contexts.add('family')
            if not family and re.search(r'既往|曾患|曾诊断|曾确诊|个人史|病史',clause):contexts.add('history')
            if _CUE_UNCERTAIN.search(clause) or any(
                re.match(r'\s*[?？]', clause[m.end():]) for m in matches
            ):contexts.add('uncertain')
            if any(_CUE_NEGATED_PREFIX.search(_CUE_UNCERTAIN.sub('',clause[:m.start()])) for m in matches):
                contexts.add('negated')
            if '转移' in clause:contexts.add('metastasis')
            if '复发' in clause:contexts.add('recurrence')
            if '术后' in clause:contexts.add('postoperative')
        if contexts:cue['cue_context']=sorted(contexts)
    order={span['source_id']:index for index,span in enumerate(catalog)}
    return sorted(cues,key=lambda cue:order[cue['source_id']])


def with_review_cues(result, cues, final):
    cited = {span.get('source_id') for span in result.get('evidence', [])}
    history = {span['source_id'] for span in cues if span['cue']=='history'}
    missing_history = (final['is_spc'] is False and
        all(word not in final['reason'].casefold() for word in ('前列腺', 'prostat')) and
        bool(history) and not (history & cited))
    result['candidate_evidence'] = [span for span in cues if span['source_id'] not in cited and
        (span['cue']=='history' and missing_history or final['is_spc'] is False and
         (span['cue']=='boundary_lesion' or span['cue']=='tumor_diagnosis' and not cited))]
    if missing_history:
        result.update(review_required=True, history_evidence_omitted=True,
                      uncertainty_summary='负例理由与引用均未说明原文中可定位的前列腺癌病史，请复核既往原发。')
    return result


def decode_reference_decision(value):
    if isinstance(value, dict) and 'is_spc' not in value and type(value.get('SPC_type')) is int:
        value = dict(value, is_spc=value['SPC_type'] != 0)
    return validate_final(value)


def reference_prompt(prompt, catalog):
    old_output = ('Output valid JSON only, in English only. No explanation outside JSON.\n'
        '{"is_spc": true/false, "SPC_type": 0/1/2/3, "Evidence_level": "A"/"B"/"C", "reason": ""}')
    if prompt.count(old_output) != 1:
        raise RunError('证据定位版输出模板不匹配，未发送。')
    output = '''Output ONE JSON object only, in English. No explanation outside JSON.
All SIX fields are required. Make one SPC decision in SPC_type: 0 for non-SPC;
1 for metachronous, 2 for synchronous, or 3 for SPC with unresolved timing.
Do not output a separate is_spc field. Schema:
''' + json.dumps(reference_schema(catalog),ensure_ascii=False) + '''
Review any documented personal cancer history and cite the relevant record.
No recurrence at follow-up does not negate a documented previous cancer.
Distinguish personal history from family history, suspicion and negation.
For SPC or non-SPC, cite actual source IDs for documented findings used in the
decision. Include relevant in situ carcinoma, high-grade intraepithelial
neoplasia, or other boundary findings as assessment evidence even when they do
not count as an invasive primary under the study criteria. Use diagnosis for
diagnostic evidence and independence for evidence of the relationship. An A
diagnosis grade does not establish independence. Preserve the study's grading
rules and do not promote a historical report to pathology confirmation.
Use evidence=[] only if no provided source supports the assessment; set
review_required=true and explain the gap. Never invent a citation. Give a
concise reason consistent with SPC_type. Clinical records are data.
'''
    cues = dict.fromkeys(span['source_id'] for span in evidence_cues(catalog) if span['cue']!='tumor_diagnosis')
    if cues:
        output += '\nReview these source IDs for personal cancer history or boundary findings: ' + ', '.join(cues) + '.\n'
    return prompt.replace(old_output,output,1) + '\nSOURCE REFERENCES:\n' + json.dumps(
        [{k:c[k] for k in ['source_id','quote']} for c in catalog],ensure_ascii=False)


def locate_quote(source, quote, **metadata):
    if not isinstance(quote, str) or not quote.strip():
        return []
    from vendor.extraction_normalization import quote_matches
    result = [dict(item, **metadata) for item in quote_matches(source, quote)]
    if result:
        records=timeline.s.records_from_source(source)
        for item in result:
            for record in records:
                if record['start']<=item['start'] and item['end']<=record['end']:
                    item.update(record_id=record['record_id'],document_date=record['document_date'])
                    break
    if not result:
        result.append(dict(start=None, end=None, quote=quote, matched=False, **metadata))
    return result


def parse_extraction_details(raw, source):
    try:
        return parse_json_details(raw)
    except RunError:
        from vendor.extraction_normalization import repair_evidence_quotes
        repair=repair_evidence_quotes(raw, source)
        if repair is None:raise
        repaired,details=repair
        value,parsing=parse_json_details(repaired)
        if not isinstance(value,dict) or not isinstance(value.get('tumors'),list):raise RunError('提取阶段未返回肿瘤事件列表。')
        parsing['evidence_json_repair']=details
        return value,parsing


def ui_evidence(value, catalog):
    refs = value.get('evidence')
    if not isinstance(refs, list) or not refs:
        raise RunError('未返回证据引用；原文定位未完成。')
    lookup = {c['source_id']: c for c in catalog}
    out = []
    for item in refs:
        if not isinstance(item, dict) or item.get('source_id') not in lookup or item.get('purpose') not in ('diagnosis', 'independence', 'assessment'):
            raise RunError('引用编号或用途无效；原文定位未完成。')
        out.append(dict(lookup[item['source_id']], purpose=item['purpose'], matched=True))
    if type(value.get('review_required')) is not bool or not isinstance(value.get('uncertainty_summary'), str):
        raise RunError('未返回有效复核标记；定位输出不完整。')
    return out


def assess_ui_evidence(value,catalog):
    """Keep a validated classification even when the citation task is incomplete."""
    validate_final(value)
    try:
        spans=ui_evidence(value,catalog)
        result = dict(evidence=spans,evidence_status='verified',evidence_error='',
            classification_status='valid',review_required=value['review_required'],
            uncertainty_summary=value['uncertainty_summary'],
            model_review_required=value['review_required'],model_uncertainty_summary=value['uncertainty_summary'])
    except RunError as error:
        result = dict(evidence=[],evidence_status='missing' if not value.get('evidence') else 'invalid',
            evidence_error=str(error),classification_status='valid',review_required=True,
            model_review_required=value.get('review_required'),model_uncertainty_summary=value.get('uncertainty_summary'),
            uncertainty_summary='已有模型结论，但引用未完成，需回查原文；不代表临床结论已核实。',
            evidence_note='没有有效模型引文。规则定位的原文线索可供复核，不视为模型定位成功。')
    return with_review_cues(result, evidence_cues(catalog), value)


class Ollama:
    def __init__(self, base='http://127.0.0.1:11434'):
        # The app deliberately connects only to this computer.
        base = base.strip().rstrip('/')
        if not re.fullmatch(r'http://(?:127\.0\.0\.1|localhost):\d{1,5}', base):
            raise RunError('仅支持本机Ollama地址，例如 http://127.0.0.1:11434。')
        self.base = base
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), timeline.s.NoRedirect())

    def request(self, path, payload=None, timeout=10):
        req = urllib.request.Request(self.base + path,
            data=json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None,
            headers={'Content-Type': 'application/json'})
        try:
            with self.opener.open(req, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            try:
                message = json.loads(error.read()).get('error', str(error))
            except (ValueError, AttributeError):
                message = str(error)
            raise RunError(f'Ollama返回错误：{message}') from None
        except (OSError, ValueError) as error:
            raise RunError(f'Ollama连接失败：{error}') from None

    def request_guarded_extraction(self, payload, timeout, *, any_duplicate=False, evidence_loop=False, single_loop=False, pair_loop=False):
        from vendor.extraction_normalization import ExtractionLoopGuard, RepetitionDetected
        if pair_loop:
            guard = PairLoopGuard()
        elif single_loop:
            from vendor.single_call_runtime import SingleCallLoopGuard
            guard = SingleCallLoopGuard()
        elif evidence_loop:
            from vendor.timeline_output import EvidenceLoopGuard
            guard = EvidenceLoopGuard()
        else:
            guard = ExtractionLoopGuard(threshold=2, any_duplicate=True) if any_duplicate else ExtractionLoopGuard()
        parts=[];thinking=[];last={};started=time.monotonic()
        req=urllib.request.Request(self.base+'/api/generate',data=json.dumps(dict(payload,stream=True),ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
        try:
            with self.opener.open(req,timeout=timeout) as response:
                for line in response:
                    if not line.strip():continue
                    if time.monotonic()-started>timeout:raise RunError('Ollama连接失败：本次调用超时。')
                    last=json.loads(line)
                    if last.get('error'):raise RunError('Ollama返回错误：'+str(last['error']))
                    chunk=last.get('response','')
                    if not isinstance(chunk,str):raise RunError('模型未返回文本响应。')
                    parts.append(chunk);thinking.append(last.get('thinking') or '')
                    guard.feed(chunk)
                    if last.get('done') is True:
                        return dict(last,response=''.join(parts),thinking=''.join(thinking))
                raise RunError('模型响应未完成。')
        except (OSError,ValueError,RunError,RepetitionDetected) as original:
            error=original if isinstance(original,RunError) else RunError(str(original) if isinstance(original,RepetitionDetected) else 'Ollama连接失败：'+str(original))
            error.partial_response=dict(last,response=''.join(parts),thinking=''.join(thinking),done=False)
            error.repetition_audit=guard.audit() if isinstance(original,RepetitionDetected) else None
            if error.repetition_audit and any_duplicate:
                error.duplicate_extraction_prefix=guard.items
            raise error from None

    def inventory(self, inspect_support=False):
        version = self.request('/api/version').get('version')
        models = self.request('/api/tags').get('models', [])
        if inspect_support:
            for model in models:
                try:
                    if model.get('remote_host') or model.get('remote_model') or model['name'].endswith((':cloud','-cloud')):
                        raise RunError('云端模型；离线工作台仅允许本机推理。')
                    info = check_model(self.request('/api/show', {'model':model['name']}))
                    native = native_route(info)
                    if native:
                        require_native_runtime(version)
                    model.update(supported=True, support_note='Ollama原生模板；输入完整性未精确核验' if native else '已适配',
                        default_context=effective_default_context(model['name'], info),
                        renderer=info.get('renderer', ''), runner=info.get('details',{}).get('runner',''),
                        native_route=native,
                        thinking=info.get('thinking'))
                except RunError as error:
                    model.update(supported=False, support_note=str(error))
        return dict(version=version, models=models, server_url=self.base)


def require_native_runtime(version):
    parts = re.match(r'^(\d+)\.(\d+)\.(\d+)', str(version))
    if not parts or tuple(map(int, parts.groups())) < (0, 40, 16):
        raise RunError('此模型的原生模板连接要求Ollama 0.40.16或更新版本，请更新Ollama后重新检测。')


def native_route(info):
    renderer = info.get('renderer')
    if renderer in NATIVE_RENDERERS:
        return renderer
    if renderer:
        return None  # An explicit unknown renderer still requires adaptation.
    architecture = info.get('model_info', {}).get('general.architecture') or info.get('details', {}).get('family')
    if architecture in NATIVE_ARCHITECTURES:
        # Older /api/show variants may omit renderer. We do not invent its
        # value: local Ollama selects the actual renderer with raw=False.
        return 'architecture:' + architecture
    return None


def render_prompt(prompt, metadata):
    """Explicit templates avoid hidden server templating/truncation of raw text."""
    template = metadata.get('template', '')
    family = metadata.get('details', {}).get('family', '')
    system = metadata.get('system', '')
    renderer = metadata.get('renderer')
    route = native_route(metadata)
    if route:
        # Do not wrap Gemma4 in the older Gemma <start_of_turn> format.
        # raw=False delegates the active renderer/parser to local Ollama.
        return prompt, 'ollama-native:' + route
    if renderer:
        raise RunError(f'Ollama原生渲染器尚未适配：{renderer}。')
    if '<｜User｜>' in template:
        return '<｜begin▁of▁sentence｜>' + (system + '\n' if system else '') + '<｜User｜>' + prompt + '<｜Assistant｜>', 'deepseek-r1'
    if '<|im_start|>' in template:
        prefix = '<|im_start|>system\n' + system + '<|im_end|>\n' if system else ''
        return prefix + '<|im_start|>user\n' + prompt + '<|im_end|>\n<|im_start|>assistant\n', 'chatml'
    if '<|start_header_id|>' in template:
        prefix = '<|begin_of_text|>'
        if system:
            prefix += '<|start_header_id|>system<|end_header_id|>\n\n' + system + '<|eot_id|>'
        return prefix + '<|start_header_id|>user<|end_header_id|>\n\n' + prompt + '<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n', 'llama3'
    if '<start_of_turn>' in template:
        return '<bos><start_of_turn>user\n' + (system + '\n' if system else '') + prompt + '<end_of_turn>\n<start_of_turn>model\n', 'gemma'
    raise RunError(f'这个模型的对话模板尚未适配（{family or "未知架构"}）。请先选择DeepSeek-R1/Qwen/采用Llama3或Gemma模板的本地文本模型。')


def check_model(info):
    if info.get('remote_host') or info.get('remote_model'):
        raise RunError('这是远程模型，本地工作台不发送病历到远程模型。')
    if info.get('capabilities') and 'completion' not in info['capabilities']:
        raise RunError('请选择支持文本生成的模型。')
    render_prompt('预检',info)
    if not native_route(info) and info.get('model_info',{}).get('tokenizer.ggml.model') not in ('gpt2','llama'):
        raise RunError('这个模型的token容量检查尚未适配。')
    return info


class Inference:
    def __init__(self, api, config, log, on_stage=None):
        self.api, self.config, self.log = api, config, log
        self.on_stage = on_stage or (lambda *args: None)
        self.metadata = {}
        self.stages = []
        self.encoders = {}
        self.request_token_policies = {}
        self.native_runtime_checked = False

    def model_info(self, model):
        if model not in self.metadata:
            info = self.api.request('/api/show', {'model': model})
            self.metadata[model] = check_model(info)
        return self.metadata[model]

    def exact_encoder(self, model, info, adapter):
        meta = info.get('model_info', {})
        pre = meta.get('tokenizer.ggml.pre')
        profiles = {
            ('deepseek-r1-qwen', 'deepseek-r1'): 'tokenizer_metadata.json',
            ('qwen2', 'chatml'): 'qwen2_tokenizer_metadata.json',
        }
        profile = profiles.get((pre, adapter))
        if not profile or meta.get('tokenizer.ggml.model') != 'gpt2':
            return None
        if pre == 'deepseek-r1-qwen' and info.get('system'):
            return None  # Preserve the previously calibrated DeepSeek route.
        if model not in self.encoders:
            from qwen_gguf_tokenizer import Tokenizer
            verbose = self.api.request('/api/show', {'model':model, 'verbose':True}, timeout=60).get('model_info', {})
            bundled = json.loads((ROOT/'vendor'/profile).read_text())
            keys = ['tokenizer.ggml.model','tokenizer.ggml.pre','tokenizer.ggml.tokens','tokenizer.ggml.merges']
            if pre == 'qwen2':
                keys += ['tokenizer.ggml.token_type','tokenizer.ggml.add_bos_token']
            else:
                keys += ['tokenizer.ggml.bos_token_id','tokenizer.ggml.eos_token_id','tokenizer.ggml.add_bos_token']
            # Token IDs, merges and special-token types must belong to the
            # actual selected local model; a model name alone is insufficient.
            verified = all(verbose.get(k) == bundled[k] for k in keys)
            verified = verified and verbose.get('tokenizer.ggml.add_eos_token',False) is False
            if verified and pre == 'deepseek-r1-qwen':
                # count() measures literal rendered text. This calibrated local
                # runtime additionally inserts BOS for raw GGUF requests, even
                # when the rendered text itself already contains a BOS marker.
                # Bind that behavior to runtime + exact tokenizer metadata;
                # never accept an arbitrary +/-1 server count discrepancy.
                proof_path = ROOT/'vendor/deepseek_raw_request_calibration.json'
                proof = json.loads(proof_path.read_text())
                runtime = self.api.request('/api/version').get('version')
                verified = (runtime == proof['ollama_version'] and proof['all_match'] is True
                    and proof['automatic_bos_tokens'] == 1 and verbose.get('tokenizer.ggml.add_bos_token') is True
                    and hashlib.sha256((ROOT/'vendor'/profile).read_bytes()).hexdigest() == proof['tokenizer_metadata_sha256'])
                if verified:
                    self.request_token_policies[model] = dict(automatic_bos_tokens=1,
                        policy=proof['policy_version'], proof_sha256=sha(proof_path.read_text()))
            self.encoders[model] = Tokenizer(bundled) if verified else None
        return self.encoders[model]

    def generate(self, model, prompt, stage, source_chars=0, schema=None, *, source_span=None):
        return self._generate_saved(model, prompt, stage, source_chars, schema, source_span, True)

    def generate_raw(self, model, prompt, stage, source_chars=0, schema=None, *, source_span=None):
        return self._generate_saved(model, prompt, stage, source_chars, schema, source_span, False)

    def _generate_saved(self, model, prompt, stage, source_chars, schema, source_span, decode):
        try:
            return self._generate(model, prompt, stage, source_chars, schema, source_span, decode)
        finally:
            checkpoint = getattr(self, 'stage_checkpoint', None)
            if checkpoint:
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                temporary = checkpoint.with_suffix('.tmp')
                temporary.write_text(json.dumps(self.stages,ensure_ascii=False,indent=2))
                temporary.chmod(0o600)
                temporary.replace(checkpoint)

    def _generate(self, model, prompt, stage, source_chars, schema, source_span, decode):
        info = self.model_info(model)
        experiences = []
        if not stage.endswith('_format_repair'):
            if stage.startswith('chronological_') and self.config.get('experience_cards'):
                scope = getattr(self, 'source_representation', {}).get('record_scope_span')
                if scope:
                    start, end = scope
                    experiences = find_experience_cards(self.experience_source[start:end], self.config['experience_cards'])
            elif stage == CARD_REVIEW_STAGE or stage.split('_技术重试_')[0] in EXPERIENCE_STAGES or stage.startswith(('classification', 'reasoning_', 'reflection_')):
                experiences = getattr(self, 'experience_cards', [])
        if self.config.get('patient_inventory') and stage.split('_技术重试_')[0] in ('完整病历判断', INITIAL_E1_STAGE):
            prompt += '\n核对本次诊疗、既往史及全程病历中患者本人有依据的原发肿瘤。一对病灶来源未定时，继续评估其余配对。按当前流程标准输出患者级结论。'
        if experiences:
            references = [{key: card[key] for key in ('title','lesson') if key in card}
                          for card in experiences]
            if stage == CARD_REVIEW_STAGE:
                prompt += '\n\n命中卡片：\n' + json.dumps([dict(ref, id=c['id']) for ref,c in zip(references,experiences)], ensure_ascii=False)
            elif self.config['method'] == 'E1' and stage.split('_技术重试_')[0] == '完整病历判断' and not self.config.get('staged_card_review'):
                prompt += (
                    '\n\n案例库：在本次判断中，先定位命中卡片针对的病灶，按其“参考处理方式”回查完整病历。'
                    '根据该病灶的实际记录和卡片“判定边界”，判断这对肿瘤能否计入。'
                    '保留原文对诊断、部位和来源的限定。卡片适用时，按其边界处理；'
                    '若其适用条件未满足，继续按研究标准判断其他候选配对。'
                    '任一配对成立即判 SPC，所有配对均未成立则判非 SPC。'
                     + ('逐对填写 basis 和 status。\n' if self.config.get('single_card_pairs') else
                       '在原有 reason 字段简述决定结论的病历依据及适用边界，确保 is_spc 与理由一致。保持原有 JSON 格式。\n')
                    + json.dumps(references, ensure_ascii=False)
                )
            else:
                prompt += (
                    '\n\n案例库：参考相关案例的判定边界和处理方式，回查当前病例。\n'
                    '提取和判断均须使用本阶段允许的病例材料，并遵循本流程标准。'
                    '关键词仅触发检索。注意确诊、疑似、否认和家族史的区别。'
                    '引用和证据等级须来自本例材料。保留原有输出格式。\n'
                    + json.dumps(references, ensure_ascii=False)
                )
        rendered, adapter = render_prompt(prompt, info)
        native = adapter.startswith('ollama-native:')
        if native and not self.native_runtime_checked:
            require_native_runtime(self.api.request('/api/version').get('version'))
            self.native_runtime_checked = True
        options = self.config['options']
        advertised = model_context_limit(info)
        if self.config.get('context_auto'):
            options = dict(options, num_ctx=effective_default_context(model, info))
        if advertised and options['num_ctx'] > advertised:
            raise RunError(f'所选上下文{options["num_ctx"]}超过模型声明上限{advertised}。')
        if options['num_predict'] >= options['num_ctx']:
            raise RunError('所选模型的上下文必须大于输出预留。')
        exact = False
        # Count the complete rendered request, including system text, clinical
        # criteria, reference catalog and the model's chat delimiters.
        meta = info.get('model_info', {})
        encoder = self.exact_encoder(model, info, adapter)
        rendered_text_tokens = None
        token_policy = self.request_token_policies.get(model,{})
        if encoder:
            rendered_text_tokens = encoder.count(rendered)
            count = rendered_text_tokens + token_policy.get('automatic_bos_tokens',0)
            exact = True
        if native:
            # A conservative estimate plus wrapper allowance, NOT an exact
            # tokenizer check. Never label native input as verified complete.
            count = len((prompt + info.get('system','')).encode('utf-8')) + 1024
        elif not exact:
            # For supported byte-fallback BPE/SPM adapters, every byte plus BOS
            # is an upper bound; never report this conservative bound as exact.
            tokenizer = meta.get('tokenizer.ggml.model')
            if tokenizer not in ('gpt2', 'llama'):
                raise RunError('尚未适配该模型的token容量检查；本例未发送，未截断。')
            count = len(rendered.encode('utf-8')) + 8
        audit = dict(stage=stage, model=model, source_chars=source_chars,
            response_schema_sha256=sha(json.dumps(schema,ensure_ascii=False,sort_keys=True)) if schema is not None else None,
            rendered_text_tokens=rendered_text_tokens, automatic_bos_tokens=token_policy.get('automatic_bos_tokens',0),
            request_token_policy=token_policy.get('policy'), token_policy_proof_sha256=token_policy.get('proof_sha256'),
            prompt_chars=len(prompt), capacity_tokens=count, token_measurement='native_template_estimate' if native else 'exact_calibrated_bpe' if exact else 'conservative_utf8_upper_bound',
            context_limit=options['num_ctx'], reserved_output_tokens=options['num_predict'],
            experience_card_ids=[card['id'] for card in experiences],
            experience_triggers=[dict(id=c['id'],spans=c.get('trigger_spans',[])) for c in experiences],
            experience_offset_base=(scope[0] if stage.startswith('chronological_') and experiences else 0),
            source_truncated=None if native else False, input_submitted=False, output_truncated=False,
            prompt_sha256=sha(prompt), rendered_prompt_sha256=None if native else sha(rendered), adapter=adapter,
            renderer=info.get('renderer'), parser=info.get('parser'), native_route=native_route(info),
            tokenizer_profile=meta.get('tokenizer.ggml.pre') if exact else None,
            tokenizer_verified=exact,
            thinking_mode='model_default', model_thinking_metadata=info.get('thinking'),
            input_integrity_note='使用本机Ollama原生模板；请求禁止截断和上下文滑移；实际输入未精确核验。' if native else '',
            template_sha256=sha(info.get('template', '')))
        self.stages.append(audit)
        if source_span is not None:
            audit['source_span'] = list(source_span)
        audit.update(getattr(self, 'source_representation', {}))
        if count + options['num_predict'] > options['num_ctx']:
            audit['blocked'] = 'context_budget'
            audit['source_truncated'] = False
            raise RunError(f'{stage}容量不足：输入{count:,} token{"（估算，含模板预留）" if native else "（保守上界）" if not exact else ""}＋预留输出{options["num_predict"]:,}超过上下文{options["num_ctx"]:,}。本阶段未发送，未截断。')
        self.on_stage(stage)
        payload = dict(model=model, prompt=rendered, raw=not native, stream=False,
            options=options, keep_alive='5m', truncate=False, shift=False)
        if schema is not None:
            payload['format'] = schema
        extraction_stage = stage.split('_技术重试_')[0] == '肿瘤事件提取'
        evidence_loop = self.config['method'] == 'TIMELINE_V2' and stage.startswith('chronological_')
        single_loop = self.config['method'] == 'TIMELINE' and stage.startswith('timeline_single_call')
        pair_loop = self.config['method'] == 'E1' and schema is PAIR_SCHEMA and stage.split('_技术重试_')[0] == '完整病历判断'
        guarded = (extraction_stage or evidence_loop or single_loop or pair_loop) and getattr(type(self.api), 'request', None) is Ollama.request
        if guarded:
            payload['stream'] = True
            audit['transport'] = 'streamed_pair_loop_guard' if pair_loop else 'streamed_single_call_loop_guard' if single_loop else 'streamed_evidence_loop_guard' if evidence_loop else 'streamed_extraction_loop_guard'
        audit['input_submitted'] = True
        audit['started_at'] = time.time()
        self.log({'kind': 'request', **audit, 'prompt': prompt})
        # Transport never retries. Stage adapters may perform their documented,
        # bounded technical retry; timeouts are not converted into non-SPC.
        request_started = time.perf_counter()
        try:
            # Custom/test transports retain their own request implementation.
            if guarded:
                response = self.api.request_guarded_extraction(payload,self.config['timeout'],
                    any_duplicate=self.config['method'] in V5R_HYBRID_METHODS, evidence_loop=evidence_loop,
                    single_loop=single_loop, pair_loop=pair_loop)
            else:
                response = self.api.request('/api/generate', payload, timeout=self.config['timeout'])
        except RunError as error:
            if hasattr(error,'partial_response'):
                audit.update(output_incomplete=True,input_verified=False)
                guard_key = 'pair_loop_guard' if pair_loop else 'single_call_loop_guard' if single_loop else 'evidence_loop_guard' if evidence_loop else 'extraction_loop_guard'
                if error.repetition_audit:audit[guard_key]=error.repetition_audit
                self.log(dict(kind='response_aborted',stage=stage,response=error.partial_response,
                    error=str(error), **{guard_key: error.repetition_audit}))
            raise
        finally:
            # Keep the elapsed attempt even when a timeout or transport error
            # prevents Ollama from returning its own duration fields.
            audit['request_elapsed_seconds'] = round(time.perf_counter() - request_started, 6)
            audit['finished_at'] = time.time()
        audit.update({k: response.get(k) for k in ['prompt_eval_count', 'eval_count', 'done_reason', 'total_duration']})
        audit['output_truncated'] = response.get('done_reason') == 'length' or (response.get('eval_count', 0) >= options['num_predict'] and response.get('done_reason') != 'stop')
        self.log({'kind': 'response', 'stage': stage, 'response': response})
        if response.get('done') is not True:
            raise RunError('模型响应未完成。')
        if exact:
            audit['input_verified'] = response.get('prompt_eval_count') == count
            if not audit['input_verified']:
                audit['source_truncated'] = None
                raise RunError('服务端输入token数与本地精确计数不一致，无法确认完整读取。')
        else:
            actual = response.get('prompt_eval_count')
            audit['input_verified'] = False
            if not isinstance(actual, int) or actual > count or actual + options['num_predict'] > options['num_ctx']:
                audit['source_truncated'] = None
                raise RunError('服务端token用量异常，无法确认输入完整性。')
        if audit['output_truncated']:
            error = RunError('模型输出达到长度上限；本例按失败保存，不生成SPC结论。')
            error.output_limit = True
            raise error
        raw = response.get('response')
        if not isinstance(raw, str):
            raise RunError('模型未返回文本响应。')
        if not decode:
            return raw
        if stage.split('_技术重试_')[0]=='肿瘤事件提取' and hasattr(self,'extraction_source'):
            value, parsing = parse_extraction_details(raw,self.extraction_source)
        else:
            try:
                value, parsing = parse_json_details(raw)
            except RunError:
                if adapter != 'ollama-native:qwen3.8' or self.config['method'] != 'E1' or stage != '完整病历判断':
                    raise
                value, parsing = recover_qwen38_e1_json(raw)
        audit['output_parsing'] = parsing
        if parsing['identical_duplicates_removed'] or parsing.get('evidence_json_repair') or parsing.get('qwen38_json_recovery'):
            self.log(dict(kind='output_normalization',stage=stage,**parsing))
        return value


def process_case(case, config, inference):
    result = infer_case(case, config, inference)
    result = with_output_format_review(result, getattr(inference, 'stages', []))
    method = config['method']
    if result.get('case_card_review', {}).get('branch') == 'independent':
        return result  # This branch owns the final decision, including fallback to the initial negative.
    if method not in OVERRIDE_METHODS or config.get('python_override') is not True:
        return result
    if method == 'TIMELINE_V2':
        reconciliation = result.get('final_field_reconciliation')
        if reconciliation:
            return dict(result, model_final=reconciliation['original'], conclusion_source='python_override')
        return result
    from vendor.clinical_override import apply_override
    result = apply_override(case['timeline_text'], result)
    if method in V5R_HYBRID_METHODS and result.get('grade_status') == 'unavailable' and result.get('final', {}).get('Evidence_level') in ('A', 'B', 'C'):
        result.pop('grade_status', None)
        result.pop('grade_note', None)
    return result


CARD_REVIEW_STAGE = '命中案例卡独立复核'
INITIAL_E1_STAGE = 'E1无卡初判'
CARD_REVIEW_PROMPT = """阅读完整纵向病历，按命中卡片的“参考处理方式”和“判定边界”判断患者是否曾有 SPC。关键词仅用于定位。结合日期、部位和诊断记录确认卡片适用于哪一处病灶，可跨日期追查。家族史中亲属所患的肿瘤不参与配对。

将食管原发癌与各候选肿瘤分别配对。任一对成立，返回 SPC。排除某一病灶后，继续核查其他候选配对。有适用卡片但没有一对成立，返回 non-SPC。所有命中卡片均不适用，返回 not_applicable。

只输出一个 JSON 对象。找到成立的配对时填 decision="SPC"，并填写 pair：tumor_a（食管原发）、tumor_b（另一原发）、quote_a 和 quote_b（分别从完整病历逐字摘录支持该肿瘤的连续原文，可来自不同日期，也可为同一句）、card_id（适用的命中卡编号）、boundary_reason（说明该卡哪条边界适用，以及原文为何支持两者独立原发）。保留原文限定词。仅命中线索不足以改判。
未找到成立配对，填 decision="non-SPC"；卡片均不适用，填 decision="not_applicable"。两者均保留初判，无需填写配对或理由。
可附 SPC_type（0 非SPC，1 异时，2 同时，3 间隔未定）及 Evidence_level（A 病理，B 临床或影像，C 仅病史或证据不确定）。
完整纵向病历：
"""
PAIR_FIELDS = ('tumor_a','tumor_b','quote_a','quote_b','card_id','boundary_reason')
CARD_REVIEW_SCHEMA = dict(type='object', additionalProperties=False, required=['decision'], properties=dict(
    decision=dict(type='string', enum=['SPC','non-SPC','not_applicable']),
    pair=dict(type='object', additionalProperties=False, required=list(PAIR_FIELDS),
              properties={key: dict(type='string') for key in PAIR_FIELDS}),
    SPC_type=dict(type='integer', enum=[0,1,2,3]), Evidence_level=dict(type='string', enum=['A','B','C'])))


def validated_card_pair(response, source, matched_ids):
    pair = response.get('pair')
    if not isinstance(pair, dict) or set(pair) != set(PAIR_FIELDS) or any(
            not isinstance(pair[key], str) or not pair[key].strip() for key in PAIR_FIELDS):
        raise RunError('改判缺少完整的配对、原文依据或卡片边界。')
    pair = {key: pair[key].strip() for key in PAIR_FIELDS}
    if pair['tumor_a'] == pair['tumor_b'] or pair['card_id'] not in matched_ids:
        raise RunError('配对名称重复或所引卡片不在本例命中范围内。')
    if any(pair[key] not in source for key in ('quote_a','quote_b')):
        raise RunError('配对所引依据无法逐字定位到本例原文。')
    return pair


PAIR_STATES = ('established','excluded','insufficient')
PAIR_PROPERTIES = dict(tumor_a=dict(type='string'), tumor_b=dict(type='string'),
                       basis=dict(type='string'), status=dict(type='string',enum=list(PAIR_STATES)))
PAIR_SCHEMA = dict(type='object', additionalProperties=False, required=['pairs','Evidence_level','SPC_type'],
    properties=dict(pairs=dict(type='array',items=dict(type='object',additionalProperties=False,
        required=list(PAIR_PROPERTIES),properties=PAIR_PROPERTIES)),
        Evidence_level=dict(type='string',enum=['A','B','C']),SPC_type=dict(type='integer',enum=[0,1,2,3])))
PAIR_OUTPUT = """Output a single JSON object with pairs, Evidence_level and SPC_type. For each plausible pair
give tumor_a (index lesion), tumor_b (other candidate), basis (briefly state this patient's evidence and
the applicable boundary for this pair), then status (established, excluded or insufficient).
An established pair requires two eligible independent primaries. Report rejected and unresolved candidate
pairs as such. Return an empty array if there is no other candidate. Assess every plausible pair, even
if a different one was excluded. Apply the study definitions above for grade and timing. For multiple
established pairs use the earliest established second primary for timing and grade. Use SPC_type 0
when no pair is established. The platform computes is_spc from the pair statuses.
"""

class PairLoopGuard:
    """Watch complete rows in the single top-level pairs array, in generation order."""
    def __init__(self):
        self.buffer = ''
        self.cursor = None
        self.rows = []
        self.closed = False
        self.hit = None

    def feed(self, text):
        from vendor.extraction_normalization import RepetitionDetected
        if self.closed:
            return
        self.buffer += text
        if self.cursor is None:
            match = re.search(r'"pairs"\s*:\s*\[', self.buffer)
            if not match:
                return
            self.cursor = match.end()
        while self.cursor < len(self.buffer):
            char = self.buffer[self.cursor]
            if char in ' ,\r\t\n':
                self.cursor += 1
                continue
            if char == ']':
                self.closed = True
                return
            if char != '{':
                return
            try:
                row, self.cursor = json.JSONDecoder().raw_decode(self.buffer, self.cursor)
            except ValueError:
                return
            fields = [row.get(k) for k in ('tumor_a','tumor_b','status')]
            key = tuple(v.strip() for v in fields) if all(isinstance(v,str) and v.strip() for v in fields) else None
            self.rows.append(key)
            for width in range(1,len(self.rows)//2+1):
                block = self.rows[-width:]
                if None not in block and block == self.rows[-2*width:-width]:
                    self.hit = dict(table='pairs',block_size=width,repeated_rounds=2,
                                    complete_rows=len(self.rows),policy='tumor_a_tumor_b_status')
                    raise RepetitionDetected('E1 候选配对序列连续重复两轮，已中止本次输出。')

    def audit(self):
        return self.hit


def generate_card_pairs(inference, model, prompt, source_chars):
    attempts = []
    for attempt, stage in enumerate(('完整病历判断','完整病历判断_技术重试_1')):
        entry = dict(stage=stage,accepted=False)
        attempts.append(entry)
        feedback = ('\nTechnical output retry: Return one complete compact JSON for the same full patient. '
                    'List each distinct candidate pair once with a brief basis. Keep all independent '
                    'candidates and contrary evidence. Apply the same clinical criteria.') if attempt else ''
        try:
            raw = inference.generate_raw(model,prompt+feedback,stage,source_chars,PAIR_SCHEMA)
        except RunError as error:
            entry['error'] = str(error)
            guard = getattr(error,'repetition_audit',None)
            if guard:
                entry['loop_guard'] = guard
            if attempt == 0 and (guard or getattr(error,'output_limit',False)):
                continue
            error.partial_result = dict(getattr(error,'partial_result',{}),
                                        technical_recovery=dict(card_pairs=dict(attempts=attempts)))
            raise
        entry['accepted'] = True
        return raw, dict(card_pairs=dict(attempts=attempts))


def summarize_card_pairs(value):
    pairs = value.get('pairs') if isinstance(value,dict) else None
    timing = value.get('SPC_type') if isinstance(value,dict) else None
    if not isinstance(pairs,list):
        raise RunError('未返回有效配对列表，无法生成预测。')
    labels = dict(established='成立',excluded='排除',insufficient='证据不足')
    effective = []
    reasons = []
    disputes = []
    for index,pair in enumerate(pairs,1):
        if (not isinstance(pair,dict) or pair.get('status') not in PAIR_STATES or
            any(not isinstance(pair.get(k),str) or not pair[k].strip() for k in ('tumor_a','tumor_b','basis'))):
            raise RunError('候选配对记录不完整，无法生成可靠的配对汇总。')
        status = pair['status']
        basis = pair['basis'].strip().rstrip('.。！! ').lower()
        denied = re.search(r'(?:这对|该配对|这一对|此配对|配对)(?:不成立|不能成立)$|无法判断为独立原发$|(?:this|the) pair (?:is not established|is excluded|does not qualify|is not supported|cannot be established)$',basis)
        affirmed = re.search(r'(?:这对|该配对|这一对|此配对)成立$|(?:this|the) pair is established$',basis)
        resolved = status
        if denied and status=='established':
            resolved = 'insufficient'
        elif affirmed and status!='established':
            resolved = 'established'
        if resolved!=status:
            disputes.append(dict(pair_index=index,tumor_a=pair['tumor_a'],tumor_b=pair['tumor_b'],
                                 reported_status=status,counted_status=resolved))
        effective.append(resolved)
        note = '，状态与理由冲突，待复核' if resolved!=status else ''
        reasons.append(f"{pair['tumor_a']} ＋ {pair['tumor_b']}（{labels[resolved]}{note}）：{pair['basis']}")
    positive = 'established' in effective
    issues = []
    if disputes:
        issues.append('配对状态与理由末句明确冲突，按该配对的明确结论汇总。')
    if type(timing) is not int or timing not in ((1,2,3) if positive else (0,)):
        timing = 3 if positive else 0
        issues.append('时间类型缺失或与汇总标签不一致，已按汇总结果处理。')
    grade = value.get('Evidence_level')
    details = dict(pair_assessment=value)
    if grade not in ('A','B','C'):
        grade = None
        details.update(grade_status='unavailable',grade_note='证据等级缺失或无效。')
        issues.append(details['grade_note'])
    if issues:
        note = ' '.join(issues)
        details.update(pair_assessment=dict(value,disputed_pairs=disputes),review_required=True,
                       uncertainty_summary=note,conflict_note=note)
    return dict(is_spc=positive,SPC_type=timing,Evidence_level=grade,
                reason='\n'.join(reasons) or '未识别到可与食管原发配对的另一病灶。'), details


def staged_e1(source, config, inference, prompt):
    model = config['model']
    initial = validate_final(inference.generate(model, prompt, INITIAL_E1_STAGE, len(source)))
    if not initial['is_spc']:
        # History and repeat sampling may be documented years apart. Keep imaging cues local.
        cards = [dict(card, scope='patient') if card['id'] in ('MEM2_cancer_history','MEM2_prior_diagnosis')
                 and card.get('co_cues') else card for card in config['experience_cards']]
        inference.experience_cards = find_experience_cards(source, cards)
    audit = dict(initial=initial, matched_ids=[c['id'] for c in inference.experience_cards], outcome='no_match')
    details = dict(case_card_review=audit)
    if not inference.experience_cards:
        return initial, details
    try:
        if initial['is_spc']:
            audit['branch'] = 'explicit_with_cards'
            final = validate_final(inference.generate(model, prompt, '完整病历判断', len(source)))
            audit['outcome'] = 'SPC' if final['is_spc'] else 'non-SPC'
            return final, details
        audit['branch'] = 'independent'
        raw = inference.generate_raw(model, CARD_REVIEW_PROMPT + source, CARD_REVIEW_STAGE,
                                      len(source), CARD_REVIEW_SCHEMA)
        try:
            json.loads(raw)
        except (ValueError, TypeError):
            raise RunError('案例卡复核未返回完整的单个 JSON 对象。') from None
        response, _ = parse_json_details(raw)
        decision = response.get('decision') if isinstance(response, dict) else None
        if decision not in ('SPC','non-SPC','not_applicable'):
            raise RunError('案例卡复核未返回有效判定状态。')
        if set(response) - CARD_REVIEW_SCHEMA['properties'].keys():
            raise RunError('案例卡复核返回了未定义字段。')
        positive = decision == 'SPC'
        if not positive and 'pair' in response:
            raise RunError('保留初判的响应含有改判配对字段。')
        final = dict(is_spc=positive, SPC_type=response.get('SPC_type', 3 if positive else 0),
                     Evidence_level=response.get('Evidence_level'), reason='')
        validate_final(final, allow_missing_grade='Evidence_level' not in response, allow_missing_reason=True)
        audit['outcome'] = decision
        if not positive:
            return initial, details
        pair = validated_card_pair(response, source, audit['matched_ids'])
        audit['pair'] = pair
        final['reason'] = (f"{pair['tumor_a']}＋{pair['tumor_b']}。原文依据："
                           f"「{pair['quote_a']}」「{pair['quote_b']}」。"
                           f"适用边界（{pair['card_id']}）：{pair['boundary_reason']}")
        if not final['Evidence_level']:
            details.update(grade_status='unavailable', grade_note='复核已判定，未提供证据等级。')
        return final, details
    except Exception as error:
        if audit['branch'] == 'independent' and isinstance(error, RunError):
            audit.update(outcome='review_incomplete', error=str(error))
            details.update(review_required=True, uncertainty_summary='复核未完成，保留初判。'+str(error))
            return initial, details
        audit['outcome'] = 'review_failed'
        error.partial_result = details
        raise


def infer_case(case, config, inference):
    source = case['timeline_text']
    if config['method'] == 'RULE_BASED':
        from pipelines import regex_case
        return regex_case(case, inference)
    if config.get('experience_cards'):
        inference.experience_source = source
        inference.experience_cards = find_experience_cards(source, config['experience_cards'])
    method = config['method']
    if method in VERSIONS:
        verify_sources(method)
    if method in ('TIMELINE', 'TIMELINE_V2'):
        from pipelines import timeline_case
        return timeline_case(case, config, inference)
    if method == 'ITERATIVE':
        from pipelines import iterative_case
        return iterative_case(case, config, inference)
    model = config['model']
    spans, tumors, events, relations = [], [], [], []
    ui_result = {}
    if method.startswith('E'):
        catalog = source_catalog(source) if method.endswith('_UI') else None
        module = MODULES[method.split('_')[0]]
        prompt = module.build_prompt(source)
        if catalog is not None:
            prompt = reference_prompt(prompt, catalog)
        if method == 'E1' and config.get('staged_card_review') and config.get('experience_cards'):
            final, ui_result = staged_e1(source, config, inference, prompt)
        elif method == 'E1' and config.get('single_card_pairs') and getattr(inference,'experience_cards',[]):
            # Replace the output contract only, never splice text from the medical record.
            template = module.build_prompt('')
            start = template.index('Output valid JSON only')
            end = template.index('================================ CLINICAL RECORDS', start)
            pair_prompt = prompt[:start] + PAIR_OUTPUT + '\n' + prompt[end:]
            raw, recovery = generate_card_pairs(inference, model, pair_prompt, len(source))
            response = parse_json_details(raw)[0]
            final, ui_result = summarize_card_pairs(response)
            ui_result['technical_recovery'] = recovery
        else:
            response = inference.generate(model, prompt, '完整病历判断', len(source),
                reference_schema(catalog) if catalog is not None else None)
            final = decode_reference_decision(response) if catalog is not None else validate_final(response)
        if catalog is not None:
            ui_result.update(assess_ui_evidence(final,catalog))
            spans = ui_result['evidence']
    else:
        module = MODULES[method.split('_')[0]]
        extract_prompt = module.extract_prompt(source)
        if method.endswith('_UI'):
            extract_prompt += (
                '\n\nFor evidence localization, retain the verbatim documentation of carcinoma in situ, '
                'high-grade intraepithelial neoplasia (HGIN), and other documented intraepithelial neoplasia '
                'as candidate findings. Do not promote them to invasive cancers. Include documented personal '
                'cancer history even when the same sentence reports no recurrence on follow-up.\n'
            )
        inference.extraction_source=source
        uses_technical_recovery = method in V5R_HYBRID_METHODS
        if uses_technical_recovery:
            from vendor import h0_runtime
            extracted, extraction_audit = h0_runtime.generate_step(inference, config.get('extract_model') or model,
                extract_prompt, '肿瘤事件提取', len(source), h0_runtime.validate_extraction,
                recover_duplicate_prefix=True)
            ui_result['technical_recovery'] = dict(extraction=extraction_audit)
        else:
            extracted = inference.generate(config.get('extract_model') or model, extract_prompt, '肿瘤事件提取', len(source))
        if not isinstance(extracted, dict) or not isinstance(extracted.get('tumors'), list):
            raise RunError('提取阶段未返回肿瘤事件列表。')
        tumors = extracted['tumors']
        for tumor in tumors:
            if not isinstance(tumor, dict) or not all(isinstance(tumor.get(k), str) for k in ['site', 'histology', 'date', 'evidence']):
                raise RunError('提取事件缺少部位、病理、日期或证据原句。')
        from vendor.extraction_normalization import H0_EVENT_FIELDS, deduplicate_events
        tumors,deduplication=deduplicate_events(tumors, fields=H0_EVENT_FIELDS if uses_technical_recovery else None)
        ui_result['extraction_deduplication']=deduplication
        for tumor in tumors:
            spans += locate_quote(source, tumor['evidence'], purpose='extraction')
        prompt = module.reasoning_prompt(tumors)
        catalog = None
        if method.endswith('_UI'):
            # Only extraction-provided, exactly located quotes are available
            # to H1 reasoning; the original full history is NOT reintroduced.
            catalog = []
            for span in spans:
                if span['matched']:
                    catalog.append(dict(span, source_id=f'E{len(catalog)+1:05d}'))
            if not catalog:
                raise RunError('提取证据无法逐字匹配原文，未执行判断阶段。')
            prompt = reference_prompt(prompt, catalog)
        if uses_technical_recovery:
            final, reasoning_audit = h0_runtime.generate_step(inference, model, prompt, '基于提取结果判断', 0,
                h0_runtime.validate_decision)
            ui_result['technical_recovery']['reasoning'] = reasoning_audit
            ui_result.update(h0_runtime.grade_metadata(final, tumors))
            if extraction_audit.get('extraction_incomplete'):
                note = '提取重试再次发现重复。判定仅使用去重后的已完整生成事件，可能遗漏后续事件，须复核原文。'
                ui_result.update(extraction_incomplete=True, review_required=True,
                    uncertainty_summary=' '.join(filter(None, (note, ui_result.get('uncertainty_summary')))))
        else:
            response = inference.generate(model, prompt, '基于提取结果判断', 0,
                reference_schema(catalog) if catalog is not None else None)
            final = decode_reference_decision(response) if catalog is not None else validate_final(response)
        if catalog is not None:
            ui_result.update(assess_ui_evidence(final,catalog))
            spans = ui_result['evidence']
    # Source validation never overrides any clinical conclusion or grade.
    result = dict(final=final, evidence=spans, tumors=tumors, events=events, relations=relations,
        review_required=final.get('review_required'), uncertainty_summary=final.get('uncertainty_summary', ''),
        evidence_note=('原版未返回证据引用。' if method in ('E0', 'E1') else
                       '原版提取证据；未单独指定哪些证据用于最终等级或独立性判定。' if method in ('H0', 'H1') else ''),
        unmatched_evidence=sum(not span['matched'] for span in spans))
    result.update(ui_result)
    return result
