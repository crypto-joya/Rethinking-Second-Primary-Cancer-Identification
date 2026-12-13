from __future__ import annotations

import json, re, hashlib, datetime, calendar

import datetime as dt

from typing import *

PREDICTION_SCHEMA = {
    'type': 'object',
    'properties': {
        'is_spc': {'type': 'boolean'},
        'SPC_type': {'type': 'integer', 'enum': [0, 1, 2, 3]},
        'Evidence_level': {'type': 'string', 'enum': ['A', 'B', 'C']},
        'reason': {'type': 'string'},
    },
    'required': ['is_spc', 'SPC_type', 'Evidence_level', 'reason'],
    'additionalProperties': False,
}

class AuditFailure(RuntimeError):
    """Code-only error messages avoid copying clinical output into summaries."""

    def __init__(self, code, *, retryable=False, http_status=None):
        super().__init__(code)
        self.retryable = retryable
        self.http_status = http_status

def digest(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

def parse_output(raw: str) -> dict:
    cleaned = re.sub(r'<think[\s\S]*?</think\s*>', '', raw, flags=re.DOTALL).strip()
    if cleaned.startswith('```') and cleaned.endswith('```'):
        cleaned = re.sub(r'^```(?:json)?\s*', '', cleaned)[:-3].strip()
    try:
        value = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError) as error:
        raise AuditFailure('invalid_output_json') from error
    if not isinstance(value, dict):
        raise AuditFailure('invalid_output_object')
    return value

def validate_prediction(value: dict) -> None:
    if set(value) != set(PREDICTION_SCHEMA['required']):
        raise AuditFailure('invalid_prediction_fields')
    if type(value['is_spc']) is not bool:
        raise AuditFailure('invalid_is_spc')
    if type(value['SPC_type']) is not int or value['SPC_type'] not in (0, 1, 2, 3):
        raise AuditFailure('invalid_spc_type')
    if value['is_spc'] != (value['SPC_type'] != 0):
        raise AuditFailure('inconsistent_spc_flag_and_type')
    if value['Evidence_level'] not in ('A', 'B', 'C'):
        raise AuditFailure('invalid_evidence_grade')
    if not isinstance(value['reason'], str):
        raise AuditFailure('invalid_reason_type')

MODE = 'iterative'

MAX_ITERATIONS = 3

def extract_prompt(text: str) -> str:
    return f"""You are a clinical oncology information extraction assistant. Your task is to extract DISTINCT TUMOR EVENTS from longitudinal clinical records.

================================ CRITICAL GOAL ================================
Extract all DISTINCT DOCUMENTED CANDIDATE tumor lesions/events; do NOT decide independent primary status. Merge only proven repeats of the same lesion.

================================ OUTPUT FORMAT (JSON ONLY) ================================
{{
  "tumors": [
    {{
      "site": "",
      "histology": "",
      "date": "",
      "evidence": ""
    }}
  ]
}}

================================ EXTRACTION RULES ================================

1. INCLUDE ALL MALIGNANCIES
You MUST extract:
- All solid tumors (e.g., esophageal cancer, lung cancer, gastric cancer)
- All hematologic malignancies (leukemia, lymphoma, myeloma)
- Tumors mentioned in past medical history, prior diagnoses, discharge summaries
⚠️ Even if not the main disease in this admission, you MUST include it.

--------------------------------
2. DO NOT MISS PRIOR CANCERS
If the text mentions "history of cancer", "既往…癌", "previously diagnosed with…" → extract as a tumor event.

--------------------------------
3. RETAIN UNCERTAIN CANDIDATE LESIONS
Keep a documented candidate tumor or malignant lesion, including a historical diagnosis,
or imaging-only/suspected lesion, with its EXACT wording ("考虑", "待排", "不除外", "可疑").
Do NOT silently omit it just because the documentation is uncertain.
Preserve negation (e.g. "未见肺癌") and the clinician's metastatic/recurrence statements
in the evidence field; negative mentions are NOT independently diagnosed tumors.
The reasoning stage, NOT extraction, decides malignancy and independence.

--------------------------------
4. EVIDENCE MUST BE VERBATIM
Copy the ORIGINAL diagnostic sentence(s). DO NOT summarize or paraphrase.

--------------------------------
5. DATE
Copy the most precise DOCUMENTED diagnosis date (YYYY-MM-DD, YYYY-MM or YYYY). NEVER invent the day or month. If unknown → "".

--------------------------------
6. NO CLINICAL REASONING IN EXTRACTION
DO NOT decide metastasis, recurrence, or SPC. Just extract what is documented.

--------------------------------
7. CANDIDATE TUMOR EVENT IDENTITY
An event is a documented lesion/candidate diagnosis, not each visit or treatment.
Merge repeated pathology, treatment, or follow-up records only when clearly linked
to the same lesion. Retain its documented diagnosis date, not the treatment date.
Matching site/histology or a short time interval alone does not justify merging;
elapsed time alone does not justify splitting a single lesion.
If identity is unclear, keep separate candidates and preserve uncertainty without
assuming independent primaries. Keep new malignant findings, additional lesions,
and documented recurrence/metastasis visible in the evidence.

--------------------------------
8. LANGUAGE
Output must be valid JSON only. No explanation outside JSON.

================================ INPUT ================================
{text}
"""

def reasoning_prompt(tumors: list) -> str:
    return f"""You are an experienced oncology clinician specializing in esophageal cancer and multiple primary cancers.

Based on the extracted tumor events below, determine whether the patient has a second primary cancer (SPC).

================================ DEFINITIONS ================================
SPC (Second Primary Cancer): A new, independent primary malignancy that is NOT:
- Metastasis from an existing primary tumor
- Local recurrence of the same primary tumor
- Direct extension/invasion from an adjacent tumor
- Regional lymph node involvement from the same primary

================================ STUDY CRITERIA ================================
1. SPC requires an esophageal primary malignancy and at least one other independent primary malignancy. Hematologic malignancies are included. Benign tumors, carcinoma in situ, and HGIN are excluded at all sites.

2. If the available records do not establish the required malignancies or leave their independent primary origins uncertain, classify as non-SPC.

3. If the same lesion is subsequently confirmed as invasive malignancy, assess it using the invasive diagnosis.

4. Assess tumor site, histology, chronology, and documented clinical context together. Do not count metastasis, recurrence, or direct extension as independent primaries.

5. For tumors in the same organ with the same histology, require pathological evidence and a documented treatment plan that supports a separate primary. A separate treatment plan alone does not establish independence or exclude recurrence.

6. For adjacent tumors with similar histology, require imaging or other diagnostic evidence supporting independent origins. Time is supportive, never decisive by itself.

7. Except for the specific requirement in criterion 5, pathological confirmation is not mandatory when a documented clinical diagnosis establishes malignancy and supports an independent primary origin.

SPC_type definitions:
- 0: non-SPC (no second primary cancer)
- 1: metachronous SPC (diagnosed >6 months after the first primary)
- 2: synchronous SPC (diagnosed ≤6 months from the first primary)
- 3: SPC with indeterminate timing (SPC confirmed but interval cannot be resolved)

Evidence_level definitions (strength of diagnosis evidence; NOT SPC confidence):
- A: pathology/biopsy/histology, including immunohistochemistry
- B: clinical or imaging evidence without pathology
- C: history-only or uncertain/conflicting evidence
For each individual tumor, use the STRONGEST valid evidence available anywhere in the extracted records.
For an SPC patient, the patient-level grade is the LOWER grade of the index esophageal primary
and the relevant independent second primary (A+A=A, A+B=B, A+C=C，B+C=C).
For a non-SPC patient, use the esophageal tumor's grade.

================================ OUTPUT ================================
Output valid JSON only, in English only. No explanation outside JSON.
{{"is_spc": true/false, "SPC_type": 0/1/2/3, "Evidence_level": "A"/"B"/"C", "reason": ""}}

================================ EXTRACTED TUMOR EVENTS ================================
{json.dumps(tumors, ensure_ascii=False)}
"""

SC_CRITERIA_TEXT = '1. SPC requires an esophageal primary malignancy and at least one other independent primary malignancy. Hematologic malignancies are included. Benign tumors, carcinoma in situ, and HGIN are excluded at all sites.\n\n2. If the available records do not establish the required malignancies or leave their independent primary origins uncertain, classify as non-SPC.\n\n3. If the same lesion is subsequently confirmed as invasive malignancy, assess it using the invasive diagnosis.\n\n4. Assess tumor site, histology, chronology, and documented clinical context together. Do not count metastasis, recurrence, or direct extension as independent primaries.\n\n5. For tumors in the same organ with the same histology, require pathological evidence and a documented treatment plan that supports a separate primary. A separate treatment plan alone does not establish independence or exclude recurrence.\n\n6. For adjacent tumors with similar histology, require imaging or other diagnostic evidence supporting independent origins. Time is supportive, never decisive by itself.\n\n7. Except for the specific requirement in criterion 5, pathological confirmation is not mandatory when a documented clinical diagnosis establishes malignancy and supports an independent primary origin.'

SC_ORGANS = {
    'esophagus': r'食管|食道|esophag',
    'stomach': r'胃|gastric|stomach',
    'lung': r'肺|支气管|lung|pulmonary|bronch',
    'colorectum': r'结肠|直肠|colorectal|colon|rectum',
    'liver': r'肝|liver|hepatic',
    'head_neck': r'下咽|口咽|喉|口腔|hypopharyn|laryn|oropharyn',
    'breast': r'乳腺|乳房|breast',
    'thyroid': r'甲状腺|thyroid',
    'kidney': r'肾|kidney|renal',
    'bladder': r'膀胱|bladder',
    'prostate': r'前列腺|prostate',
    'pancreas': r'胰腺|pancrea',
    'blood': r'血液|白血病|淋巴瘤|骨髓瘤|CLL|SLL|leukemia|lymphoma|myeloma',
    'lymph_node': r'淋巴结|lymph node',
}

SC_MALIGNANT = r'癌|恶性肿瘤|白血病|淋巴瘤|骨髓瘤|CLL|SLL|carcinoma|cancer|malignan|lymphoma|leukemia|myeloma'

SC_UNCERTAIN = r'疑似|可疑|考虑|待排|不除外|不能排除|可能|未确诊|不能确诊|无法确诊|suspect|possible|cannot exclude|not confirmed|cannot confirm|rule out|\?|？'

SC_PREINVASIVE = r'原位癌|高级别上皮内瘤变|高(?:度|级别)异型增生|HGIN|carcinoma in situ|high.grade (?:intraepithelial|dysplasia)'

def _sc_organ(site):
    site = str(site or '')
    if re.search(r'食管胃交界|胃食管交界|esophagogastric|gastroesophageal junction', site, re.I):
        return 'junction_unspecified'
    matches = [key for key, pattern in SC_ORGANS.items() if re.search(pattern, site, re.I)]
    return matches[0] if len(matches) == 1 else None

def _sc_clauses(text):
    return [piece.strip() for piece in re.split(r'[。；;\n]', str(text or '')) if piece.strip()]

def _sc_negated_or_suspected(text):
    # Missing pathology is not a negation of a clinical tumor diagnosis.
    text = re.sub(r'(?:无|暂无|尚无|没有)病理(?:证据|报告)?', '', text, flags=re.I)
    return bool(re.search(SC_UNCERTAIN, text, re.I) or re.search(
        r'(?:未见|否认|排除|没有|不支持|无)[^，,。；;]{0,12}(?:' + SC_MALIGNANT + r')|'
        r'\b(?:no|without|not)\b[^.;]{0,20}(?:carcinoma|cancer|malignan|lymphoma|leukemia)', text, re.I))

def _sc_histology(tumor):
    hist = str(tumor.get('histology', ''))
    if re.search(r'腺鳞|adenosquamous', hist, re.I):
        return None
    patterns = {'squamous': r'鳞(?:状细胞)?癌|squamous', 'adenocarcinoma': r'腺癌|adenocarcinoma',
                'cll_sll': r'CLL|SLL|慢性淋巴细胞白血病|小淋巴细胞淋巴瘤',
                'lymphoma': r'淋巴瘤|lymphoma', 'leukemia': r'白血病|leukemia',
                'myeloma': r'骨髓瘤|myeloma', 'small_cell': r'小细胞癌|small.cell carcinoma'}
    matched = {key for key, pattern in patterns.items() if re.search(pattern, hist, re.I)
               and re.search(pattern, str(tumor.get('evidence', '')), re.I)}
    if 'cll_sll' in matched:
        matched -= {'lymphoma', 'leukemia'}
    return next(iter(matched)) if len(matched) == 1 else None

def _sc_fact(tumor, source, covered_evidence=()):
    """Recognize narrow, literal evidence templates; never infer lesion linkage."""
    evidence = str(tumor.get('evidence', ''))
    organ = _sc_organ(tumor.get('site'))
    histology = _sc_histology(tumor)
    if organ == 'lymph_node' and histology in ('cll_sll', 'lymphoma', 'leukemia', 'myeloma'):
        organ = 'blood'
    fact = {'organ': organ, 'evidence': evidence, 'source_verified': bool(evidence) and evidence in source,
            'status': 'unresolved', 'grade': None, 'histology': histology,
            'date': str(tumor.get('date', '')), 'extra_support_unlinked': False,
            'metastatic_diagnosis': False}
    if not fact['source_verified'] or organ not in SC_ORGANS:
        return fact
    aliases = SC_ORGANS[organ]
    organs_in_evidence = {key for key, pattern in SC_ORGANS.items() if re.search(pattern, evidence, re.I)}
    if organ == 'blood':
        organs_in_evidence.discard('lymph_node')
    # Clauses already grouped into one extracted event may carry the biopsy
    # result without repeating the site. This does not merge separate events.
    bound = _sc_clauses(evidence) if organs_in_evidence == {organ} else [s for s in _sc_clauses(evidence) if re.search(aliases, s, re.I)]
    # Other mentions may belong to the same tumor or a different lesion. Their
    # site/histology alone never licenses merging, upgrading, or downgrading.
    fact['extra_support_unlinked'] = any(
        s not in evidence and not any(s in ev for ev in covered_evidence) and re.search(aliases, s, re.I) and re.search(SC_MALIGNANT, s, re.I)
        and re.search(r'病理|活检|确诊|诊断|新病灶|新原发|第二原发|复发|转移|histopath|biopsy|diagnos|new lesion|second primary|metasta|recur', s, re.I)
        and not _sc_negated_or_suspected(s) for s in _sc_clauses(source))
    if not bound:
        return fact
    unambiguous = [s for s in bound if not any(key != organ and not (organ == 'blood' and key == 'lymph_node') and re.search(pattern, s, re.I)
                    for key, pattern in SC_ORGANS.items())]
    strongest = None
    confirmed = []
    ambiguous_historical_pathology = False
    ambiguous_pathology_result = False
    diagnosis_parts = [part.strip() for s in unambiguous for part in re.split(r'[，,]', s) if part.strip()]
    fact['metastatic_diagnosis'] = any(
        not _sc_negated_or_suspected(s) and re.search(r'转移性.{0,6}癌|metastatic.{0,12}carcinoma', s, re.I)
        for s in diagnosis_parts)
    history_context = bool(re.search(r'既往|个人史|病史|history of|previously diagnosed', evidence, re.I))
    for sentence in diagnosis_parts:
        if _sc_negated_or_suspected(sentence):
            if re.search(r'病理|活检|免疫组化|IHC|histopathology|biopsy|immunohistochemistry',sentence,re.I) and re.search(SC_MALIGNANT,sentence,re.I):
                ambiguous_pathology_result = True
            continue
        has_diagnosis = bool(re.search(SC_MALIGNANT + '|' + SC_PREINVASIVE, sentence, re.I))
        path = has_diagnosis and bool(re.search(
            r'(?:病理|活检|免疫组化|IHC|histopathology|biopsy|immunohistochemistry)[^。；;\n]{0,60}(?:示|诊断|证实|确诊|提示|为|[:：]|show|reveal|confirm)', sentence, re.I))
        if re.search(r'(?:未|尚未|未曾|没有|无|暂无|尚无|拟|计划|建议)[^，,。；;]{0,6}(?:病理|活检|免疫组化|IHC)',sentence,re.I):
            path = False
        history = has_diagnosis and bool(re.search(r'既往|个人史|病史|history of|previously diagnosed', sentence, re.I))
        clinical = has_diagnosis and bool(re.search(r'确诊|诊断为|诊断[:：]|临床诊断|影像诊断|CT诊断|diagnosed with|diagnosis[:：]', sentence, re.I))
        # A past biopsy can support A when its actual diagnostic result is
        # quoted; a history-only reference to a biopsy cannot invent A.
        if path and history_context and not re.search(r'病理报告|活检报告|免疫组化报告|IHC report|histopathology report|biopsy report', evidence, re.I):
            ambiguous_historical_pathology = True
        elif path:
            strongest = 'A'
            confirmed.append(sentence)
        elif clinical and not history:
            strongest = max((strongest or 'C', 'B'), key={'A': 3, 'B': 2, 'C': 1}.get)
            confirmed.append(sentence)
        elif history:
            strongest = strongest or 'C'
            confirmed.append(sentence)
    if ambiguous_historical_pathology and strongest != 'A':
        strongest = None
    if strongest in ('B', 'C') and fact['extra_support_unlinked']:
        strongest = None
    preinvasive = bool(re.search(SC_PREINVASIVE, evidence, re.I))
    # "No invasion" is not an invasive component; an affirmative invasive
    # component prevents an in-situ-only exclusion.
    invasive = any(re.search(r'浸润(?:性|癌)|微浸润|\binvasive\b', s, re.I)
                   and not re.search(r'未见[^，,]{0,8}浸润|无[^，,]{0,8}浸润|non.invasive|no invasion', s, re.I)
                   for s in unambiguous)
    if strongest and preinvasive and not invasive:
        fact.update(status='preinvasive_only', grade=strongest)
    elif strongest:
        fact.update(status='documented_malignancy', grade=strongest)
    elif not ambiguous_historical_pathology and not ambiguous_pathology_result and not fact['extra_support_unlinked'] and (
            relevant := [s for s in diagnosis_parts if re.search(SC_MALIGNANT, s, re.I)]) and all(_sc_negated_or_suspected(s) for s in relevant):
        fact.update(status='suspected_or_negated_only', grade='C')
    return fact

def _sc_date_bounds(value):
    import calendar
    value = str(value or '').strip()
    value = re.sub(r'^(\d{4})年$', r'\1', value)
    value = re.sub(r'^(\d{4})年(\d{1,2})月$', r'\1-\2', value)
    match = re.fullmatch(r'(\d{4})(?:[-/.年](\d{1,2}))?(?:[-/.月](\d{1,2})(?:日)?)?', value)
    if not match:
        return None
    year, month, day = (int(v) if v is not None else None for v in match.groups())
    try:
        if day is not None:
            exact = datetime.date(year, month, day)
            return exact, exact
        if month is not None:
            return datetime.date(year, month, 1), datetime.date(year, month, calendar.monthrange(year, month)[1])
        return datetime.date(year, 1, 1), datetime.date(year, 12, 31)
    except (ValueError, TypeError):
        return None

def _sc_pair_time(a, b):
    """Use bounds for partial dates; never invent a diagnosis day or month."""
    import calendar
    def plus_six(day):
        m = day.month - 1 + 6
        year, month = day.year + m // 12, m % 12 + 1
        return datetime.date(year, month, min(day.day, calendar.monthrange(year, month)[1]))
    a, b = _sc_date_bounds(a), _sc_date_bounds(b)
    if a is None or b is None:
        return 3
    if b[0] > plus_six(a[1]) or a[0] > plus_six(b[1]):
        return 1
    if b[1] <= plus_six(a[0]) and a[1] <= plus_six(b[0]):
        return 2
    return 3

def _sc_explicit_index_relation(fact):
    if not fact['source_verified']:
        return None
    for sentence in _sc_clauses(fact['evidence']):
        if re.search(SC_UNCERTAIN, sentence, re.I) or re.search(r'未见|否认|排除|无[^，,]{0,8}(?:转移|复发)|\bno\b|\bnot\b', sentence, re.I):
            continue
        if _sc_explicit_independence(sentence):
            continue
        if fact['organ'] == 'esophagus' and re.search(r'与(?:初诊|原|上述)食管(?:癌|病灶).{0,10}同一病灶|same lesion as the (?:index|original) esophageal', sentence, re.I):
            return 'same_lesion'
        if re.search(r'食[管道]癌(?:术后|治疗后)?(?:吻合口|局部|原位)?复发|esophageal cancer recurrence', sentence, re.I):
            return 'index_recurrence'
        if fact['organ'] == 'lymph_node' and re.search(r'转移性.{0,6}癌|淋巴结转移|metastatic.{0,20}(?:carcinoma|lymph node)', sentence, re.I):
            return 'nodal_metastasis'
        if fact['organ'] in SC_ORGANS and fact['organ'] != 'esophagus':
            target = SC_ORGANS[fact['organ']]
            if re.search(r'(?:食管癌|食道癌)[^。；;]{0,25}(?:转移至|转移到|侵犯|侵及)[^。；;]{0,12}(?:' + target + r')', sentence, re.I):
                return 'index_spread'
            if re.search(r'(?:食管癌|食道癌)[^。；;]{0,12}(?:' + target + r')[^。；;]{0,4}转移', sentence, re.I):
                return 'index_spread'
            if re.search(r'(?:' + target + r')[^。；;]{0,12}(?:转移|侵犯)[^。；;]{0,16}(?:来源于|来自|源自)食[管道]', sentence, re.I):
                return 'index_spread'
    return None

def _sc_explicit_independence(evidence):
    terms = r'独立原发|第二原发|双原发|多原发|新原发|independent primary|second primary|separate primar'
    negation = (r'不支持|并非|非独立|(?:未见|没有|无|否认|不是|不符合|未能证实|不能证实|不能确定)'
                r'[^，,。；;\n]{0,20}(?:独立原发|第二原发|双原发|多原发|新原发)|'
                r'(?:独立原发|第二原发|双原发|多原发|新原发)[^，,。；;\n]{0,12}(?:未确立|未证实|不足|不明确|不能确定|待定)|'
                r'\b(?:not|no|without)\b[^.;]{0,35}(?:independent|second|separate|new) primar')
    return any(re.search(terms, s, re.I) and not _sc_negated_or_suspected(s)
               and not re.search(negation, s, re.I) for s in _sc_clauses(evidence))

def _sc_unresolved_origin_documented(fact):
    return fact['source_verified'] and bool(re.search(
        r'原发(?:灶|来源)?不明|(?:肿瘤|癌|病灶).{0,8}来源不明|无法(?:明确|确定).{0,8}(?:独立|原发)|'
        r'不能确定.{0,8}(?:独立|第二原发)|'
        r'(?:独立原发|第二原发)[^，,。；;\n]{0,12}(?:依据不足|证据不足|未能确立|未确立|尚未证实|不能确定)|'
        r'whether.{0,30}primary.{0,20}(?:unclear|unresolved)|origin (?:is )?(?:unclear|unresolved)',
        fact['evidence'], re.I))

SC_PROGRAM_VERSION = 'iterative_priority_review_v1_1_0_20261119'

SC_CHECK_DEFINITIONS = {
    'SC_SCOPE': 'Benign tumors, carcinoma in situ, and HGIN are excluded at all sites; subsequent invasive diagnosis determines eligibility.',
    'SC_CONTEXT': 'Assess site, histology, chronology, and documented clinical context together.',
    'SC_SITE_HISTOLOGY': 'Different sites or histologies support independent primaries unless evidence supports metastasis, direct extension, or recurrence.',
    'SC_SAME_ORGAN': 'Same-organ tumors require individual assessment.',
    'SC_SYNCHRONOUS': 'For synchronous tumors with similar histology, different sites and absence of metastasis alone are insufficient; require additional independent-origin support.',
    'SC_TIME': 'Time is supportive, never decisive by itself.',
}

def study_program_check(tumors, prediction, source):
    """Bounded source-anchored checks of STUDY CRITERIA, not the six S3 rules.

    Require an identifiable index/second pair and full output recomputation for
    automatic action. Failure to recognize evidence is never a clinical negative.
    No standalone CLL/history, anastomotic-location, suspicion-only, or grade-only
    correction is added under the guise of this criteria intervention.
    """
    checks = {key: {'rule_id': key, 'criterion': text, 'status': 'no_program_trigger',
                    'code': 'no_bounded_trigger', 'message': 'No supported program trigger; not proof of clinical correctness.',
                    'source_quotes': [], 'suggested_prediction': None}
              for key, text in SC_CHECK_DEFINITIONS.items()}
    def flag(key, code, message, quotes=(), proposal=None):
        checks[key].update(status='correctable' if proposal is not None else 'review_required',
                           code=code, message=message,
                           source_quotes=[q for q in quotes if q and q in source],
                           suggested_prediction=proposal)
    covered = [str(t.get('evidence', '')) for t in tumors]
    facts = [_sc_fact(t, source, covered) for t in tumors]
    if not facts or any(not f['source_verified'] for f in facts):
        flag('SC_CONTEXT', 'source_linkage_not_verified', 'Extracted source linkage is incomplete. This is program nonrecognition, not clinical evidence of non-SPC.')
        return list(checks.values())
    known_organs = {f['organ'] for f in facts}
    missing = [s for s in _sc_clauses(source)
               if not any(s in ev for ev in covered) and not _sc_negated_or_suspected(s)
               and re.search(SC_MALIGNANT, s, re.I)
               and re.search(r'病理|活检|诊断|确诊|既往|个人史|病史|history|biopsy|diagnos', s, re.I)
               and any(key not in known_organs and key != 'lymph_node' and re.search(pattern, s, re.I)
                       for key, pattern in SC_ORGANS.items())]
    if missing:
        flag('SC_CONTEXT', 'potential_unextracted_site', 'The source may contain another unextracted candidate. Do not force a complete clinical decision from incomplete program evidence.', missing)
        return list(checks.values())
    if len(facts) != 2:
        flag('SC_CONTEXT', 'selected_pair_not_identified', 'Candidate count and the four-field output do not identify a unique clinical tumor pair. No count-based veto or guessed pair selection is allowed.')
        return list(checks.values())
    indices = [i for i, f in enumerate(facts) if f['organ'] == 'esophagus']
    if len(indices) > 1:
        indices = [i for i in indices if re.search(r'(?:^|[。；;\n])\s*(?:初诊食管|原发食管|index esophageal|original esophageal)', facts[i]['evidence'], re.I)]
    if len(indices) != 1:
        flag('SC_CONTEXT', 'index_identity_not_verified', 'The esophageal index cannot be uniquely linked; do not infer index identity from list order.')
        return list(checks.values())
    index = facts[indices[0]]; other = facts[1-indices[0]]
    quotes = (index['evidence'], other['evidence'])
    if any(f['extra_support_unlinked'] for f in (index, other)):
        flag('SC_CONTEXT', 'additional_evidence_not_linked', 'Additional source evidence has not been linked to a candidate. Site or histology similarity alone cannot establish lesion identity.', quotes)
        return list(checks.values())
    relation = _sc_explicit_index_relation(other)
    independent_documented = _sc_explicit_independence(other['evidence'])
    if relation and independent_documented:
        flag('SC_CONTEXT', 'conflicting_origin_statements', 'The source has conflicting relationship statements. No physician conflict-resolution hierarchy is applied by the program.', quotes)
        return list(checks.values())
    exclusions = []
    if relation:
        exclusions.append(('SC_SAME_ORGAN' if relation == 'same_lesion' else 'SC_SITE_HISTOLOGY',
                           'source_documented_'+relation))
    if other['status'] == 'preinvasive_only':
        exclusions.append(('SC_SCOPE', 'additional_in_situ_or_hgin_only'))
    origin_unresolved = _sc_unresolved_origin_documented(other)
    if origin_unresolved:
        if independent_documented:
            flag('SC_CONTEXT', 'conflicting_uncertainty_and_independence', 'Independent-origin and unresolved-origin statements coexist. Clinical adjudication is outside this program action.', quotes)
            return list(checks.values())
        exclusions.append(('SC_CONTEXT', 'record_explicitly_unresolved_independent_origin'))
    pair_confirmed = all(f['status'] == 'documented_malignancy' for f in (index, other))
    hist_known = bool(index['histology'] and other['histology'])
    hist_different = hist_known and index['histology'] != other['histology']
    hist_similar = hist_known and index['histology'] == other['histology']
    sites_known = index['organ'] in SC_ORGANS and other['organ'] in SC_ORGANS
    sites_different = sites_known and index['organ'] != other['organ']
    same_organ = sites_known and index['organ'] == other['organ']
    pair_time = _sc_pair_time(index['date'], other['date'])
    # No special blood-cancer independence shortcut: this is the same general
    # site/histology/context assessment for every tumor type.
    eligible_support = pair_confirmed and not exclusions and not other['metastatic_diagnosis'] and (
        independent_documented or hist_different or (sites_different and pair_time == 1))
    if pair_time == 2 and not hist_different and not independent_documented and not exclusions:
        eligible_support = False
        flag('SC_SYNCHRONOUS', 'additional_origin_support_not_verified',
             'Synchronous similar or unresolved histology needs individual origin review. The program has not verified additional support; this does not prove the source lacks it.', quotes)
    if not exclusions and pair_time == 3 and sites_different and not (hist_different or independent_documented):
        flag('SC_TIME', 'timing_and_origin_support_not_resolved',
             'Chronology is not resolved enough to apply the synchronous criterion. Time alone cannot establish independence.', quotes)
    if same_organ and not eligible_support and not exclusions:
        flag('SC_SAME_ORGAN', 'same_organ_individual_assessment_needed',
             'Same-organ origin is not resolved by these bounded source templates. No automatic merge or independence assumption is made.', quotes)
    proposed = None
    if prediction['is_spc'] and exclusions:
        if index['grade'] in ('A','B','C'):
            proposed = {'is_spc':False, 'SPC_type':0, 'Evidence_level':index['grade'],
                        'reason':'STUDY CRITERIA program action: the source-supported additional candidate is not established as an eligible independent primary. The non-SPC grade follows the esophageal diagnosis evidence.'}
            for key, code in exclusions:
                flag(key, code, 'A source-supported study exclusion or documented unresolved primary origin contradicts the SPC prediction.', quotes, proposed)
        else:
            flag('SC_CONTEXT', 'cannot_recompute_index_grade', 'A criterion may require a change, but the complete output grade cannot be computed reliably. Retain the prediction and flag; do not invent a grade.', quotes)
    elif not prediction['is_spc'] and eligible_support:
        if all(f['grade'] in ('A','B','C') for f in (index,other)):
            grade = min((index['grade'],other['grade']), key={'A':3,'B':2,'C':1}.get)
            proposed = {'is_spc':True, 'SPC_type':pair_time, 'Evidence_level':grade,
                        'reason':'STUDY CRITERIA program action: documented tumor site/histology and clinical context support independent eligible malignancies. Timing and evidence-source grade are computed separately.'}
            flag('SC_SAME_ORGAN' if same_organ else 'SC_SITE_HISTOLOGY', 'supported_independent_pair',
                 'An identified, source-supported pair satisfies the bounded site/histology and context criteria.', quotes, proposed)
        else:
            flag('SC_CONTEXT', 'cannot_recompute_pair_grade', 'The pair may support independence, but a complete evidence-source grade cannot be verified. No partial override or default C is used.', quotes)
    if not pair_confirmed and not exclusions and proposed is None:
        flag('SC_CONTEXT', 'tumor_existence_not_machine_verified', 'One or more diagnosis sources fall outside the bounded evidence templates. Program nonrecognition is not a clinical absence determination.', quotes)
    if other['metastatic_diagnosis'] and not relation:
        flag('SC_SITE_HISTOLOGY', 'metastatic_origin_not_linked', 'The record describes a metastatic tumor but its originating primary is not reliably linked. No guessed origin is used.', quotes)
    return list(checks.values())

def study_open_checks(checks):
    return [c for c in checks if c['status'] in ('correctable','review_required')]

def priority_review_checks(source):
    """Source-anchored review prompts only; never propose or overwrite a label."""
    sentences = [match.group().strip() for match in re.finditer(r'[^。；;\n]+[。；;]?', source)
                 if match.group().strip()]
    categories = [
        ('SC_PRIORITY_HISTORY', r'既往|个人史|病史|history\s+of|previously\s+diagnosed|prior\s+(?:cancer|malignan)',
         'Review documented prior malignancies even when treated or in remission. '
         'No recurrence is not absence of the original cancer. Separate patient history '
         'from family history, negated diagnoses, and benign history; check missing extraction.'),
        ('SC_PRIORITY_JUNCTION', r'食管胃结合|胃食管结合|食管胃交界|胃食管交界|贲门|吻合口|吻合圈|esophagogastric|gastroesophageal|cardia|anastomos|\bEGJ\b|\bGEJ\b',
         'Reconcile junction/gastric/esophageal/history/anastomotic descriptions against the '
         'same operation, specimen and pathology. Shared pathology in that linked disease '
         'chain must not be split into independent primaries because names differ. Use '
         'same-lesion, recurrence, metastasis or extension as supported; shared histology '
         'alone in unrelated lesions is not proof of metastasis.'),
        ('SC_PRIORITY_HEMATOLOGIC', r'白血病|淋巴瘤|骨髓瘤|CLL|SLL|leuk[ae]mia|lymphoma|myeloma',
         'Leukemia, lymphoma, CLL/SLL and myeloma are malignancies, including prior treated '
         'disease without a solid mass. Review their eligibility and independence from the '
         'esophageal tumor. Uncertain third lesions cannot negate an otherwise established '
         'esophageal/hematologic pair. Explain any exclusion from the final conclusion.'),
    ]
    checks = []
    malignant = r'癌|白血病|淋巴瘤|骨髓瘤|CLL|SLL|cancer|carcinoma|malignan|leuk[ae]mia|lymphoma|myeloma'
    for rule_id, pattern, message in categories:
        quotes = list(dict.fromkeys(sentence for sentence in sentences if re.search(pattern, sentence, re.I)
                      and (rule_id != 'SC_PRIORITY_HISTORY' or re.search(malignant, sentence, re.I))))
        if quotes:
            checks.append(dict(rule_id=rule_id, criterion=message, status='review_required',
                code='priority_source_review', message=message, source_quotes=quotes,
                suggested_prediction=None))
    return checks

def apply_hard_study(tumors, prediction, source):
    """Execute one complete compatible source-supported correction; no model call."""
    before = study_program_check(tumors, prediction, source)
    proposed = [c['suggested_prediction'] for c in before if c['status'] == 'correctable']
    keys = {tuple(p[k] for k in ('is_spc','SPC_type','Evidence_level')) for p in proposed}
    final = dict(prediction)
    if len(keys) == 1:
        final = dict(proposed[0])
    changed = any(final[k] != prediction[k] for k in ('is_spc','SPC_type','Evidence_level'))
    after = study_program_check(tumors, final, source) if changed else before
    return final, {'checks_before':before,'checks_after':after,'program_corrected':changed,
                   'correction_conflict':len(keys)>1,'program_unresolved':bool(study_open_checks(after)),
                   'clinical_rules_completely_verified':False,
                   'criteria_basis':'STUDY CRITERIA; no S3 six-rule checker',
                   'reason':'Complete source-supported criterion corrections only; uncovered cases retain the model prediction with flags.'}

def _prediction_key(value):
    return tuple(value[k] for k in ('is_spc', 'SPC_type', 'Evidence_level'))

def reflection_prompt(tumors, previous, checks, round_number):
    issues = study_open_checks(checks)
    return reasoning_prompt(tumors) + f'''

================================ ADVISORY STUDY CRITERIA REVIEW ================================
Review basis (STUDY CRITERIA only):
{SC_CRITERIA_TEXT}

Previous prediction:
{json.dumps(previous, ensure_ascii=False)}

Program checks with verbatim source quotations where available:
{json.dumps(issues, ensure_ascii=False)}

This is prediction round {round_number} of {MAX_ITERATIONS}, including the initial
prediction. Reassess the same candidate events against the study criteria above.
The program's source-linkage or recognition failure is not proof that clinical
evidence is absent. You may agree or disagree with its suggestions. In reason,
address each flagged SC_* criterion on a separate line as SC_ID AGREE: ... or
SC_ID DISAGREE: ... . For a disagreement, quote the supporting source statement
verbatim in double quotes. Make changes only when supported by the records.
The checks are advisory: they do not override your prediction. Return the same
four-field prediction JSON only.
For SC_PRIORITY_* checks, explicitly account for the quoted history, junction
identity or hematologic malignancy. The original source quotations are available
even if that cancer was omitted from the extracted candidate list. Do not treat
an extraction omission as clinical absence. Reassess all eligible pairs involving
the esophageal primary, rather than requiring every third lesion to be resolved.
Negation/family history must be distinguished from the patient's own malignancy.
'''

def advisory_dispositions_complete(reason, checks, source):
    for check in study_open_checks(checks):
        match = re.search(re.escape(check['rule_id']) + r'\b\s*:?\s*(AGREE|DISAGREE)\b([^\n]*)', reason, re.I)
        if not match:
            return False
        if match.group(1).upper() == 'DISAGREE':
            quotes = re.findall(r'["“]([^"”]+)["”]', match.group(2))
            if not any(quote in source for quote in quotes):
                return False
    return True

def process_reasoning(tumors, source, call):
    """The sole clinical-mechanism difference is direct action vs advisory review."""
    raw = call(reasoning_prompt(tumors), 'reasoning')
    initial = parse_output(raw)
    validate_prediction(initial)
    trace = {'mode': MODE, 'criteria_basis':'STUDY CRITERIA with source-anchored priority review',
             'priority_review_ids': [c['rule_id'] for c in priority_review_checks(source)],
             'criteria_text_sha256':digest(SC_CRITERIA_TEXT), 'initial_prediction': dict(initial), 'initial_raw_output': raw,
             'reasoning_rounds': 1, 'revision_rounds': 0, 'rule_check_rounds': 0,
             'program_corrections': 0, 'iterations': [], 'clinical_rules_completely_verified': False}
    if MODE == 'hard':
        final, post = apply_hard_study(tumors, initial, source)
        validate_prediction(final)
        trace.update(post)
        trace.update(rule_check_rounds=2 if post['program_corrected'] else 1,
                     program_corrections=int(post['program_corrected']),
                     stop_reason='program_correction_applied' if post['program_corrected'] else 'program_unresolved_prediction_retained' if post['program_unresolved'] else 'no_program_trigger',
                     open_checks=study_open_checks(post['checks_after']),
                     advisory_dispositions_complete=None)
        trace['iterations'].append({'round': 1, 'prediction': initial, 'raw_output': raw, 'checks': post['checks_before']})
        return final, raw, trace
    if MODE != 'iterative':
        raise ValueError('invalid_program_reasoning_mode')
    current, last_raw, last_feedback = initial, raw, []
    for round_number in range(1, MAX_ITERATIONS + 1):
        checks = study_program_check(tumors, current, source) + priority_review_checks(source)
        trace['rule_check_rounds'] += 1
        trace['iterations'].append({'round': round_number, 'prediction': dict(current), 'raw_output': last_raw,
                                    'checks': checks, 'feedback_checks': last_feedback})
        pending = study_open_checks(checks)
        if not pending:
            trace['stop_reason'] = 'no_program_trigger' if round_number == 1 else 'program_triggers_resolved_by_model'
            break
        priority_pending = [c for c in pending if c['rule_id'].startswith('SC_PRIORITY_')]
        if round_number > 1 and _prediction_key(current) == _prediction_key(previous) and (
                not priority_pending or advisory_dispositions_complete(current['reason'], priority_pending, source)):
            trace['stop_reason'] = 'advisory_stable_with_open_program_checks'
            break
        if round_number == MAX_ITERATIONS:
            trace['stop_reason'] = 'advisory_prediction_budget_exhausted'
            break
        previous = current
        last_feedback = checks
        last_raw = call(reflection_prompt(tumors, current, checks, round_number + 1), 'reflection')
        current = parse_output(last_raw)
        validate_prediction(current)
        trace['reasoning_rounds'] += 1
        trace['revision_rounds'] += 1
    trace['open_checks'] = pending
    trace['program_unresolved'] = bool(pending)
    trace['advisory_dispositions_complete'] = (not last_feedback) or advisory_dispositions_complete(current['reason'], last_feedback, source)
    return current, last_raw, trace
