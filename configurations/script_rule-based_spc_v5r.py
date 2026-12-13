from spc_v5r_safety import (
    audited_case, terminal_case_ids, write_run_summary, require_case_source, audit_case_costs, prepare_run, checked_prediction, save_failed_output, record_llm_metadata, NUM_CTX, NUM_PREDICT,
    spc_type_from_dates, strongest_evidence, patient_evidence, explicit_progression,
)

"""
Rule-Based SPC Identification Baseline (Non-LLM) v2
====================================================

Regex candidate extraction followed by deterministic clinical heuristics.
The study task matches the LLM methods; both extraction and decision algorithms
differ. No LLM is called. Heuristics can miss clinical context and are not a
complete implementation of clinical adjudication.

Privacy: The script runs locally, and the timeline_text does not leave the local machine. 

Input：LLM_input_timeline_annotated_anonymized.csv（patient_id, timeline_text）
Output：output_rule_baseline.csv

"""

import pandas as pd
import datetime as _s3_datetime
import json
import re
import os
from datetime import datetime
from typing import List, Dict, Tuple, Optional

# ================================================================
# 配置
# ================================================================

INPUT_FILE = os.environ.get("SPC_INPUT_FILE", "LLM_input_annotated_22.csv")
RUN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "LOCAL_RESULTS_PRIVATE", os.environ.get("SPC_RUN_ID", "dev_trial1"))
OUTPUT_FILE = os.path.join(RUN_DIR, "script_rule-based_spc_v5_revised_predictions.csv")

# ================================================================
# 一、癌症诊断语句识别（核心改进）
# ================================================================

# 癌症关键词（必须出现才认为是诊断语句）
CANCER_KEYWORDS = [
    r"癌", r"恶性肿瘤", r"CA\b", r"carcinoma", r"cancer",
    r"肿瘤", r"瘤", r"neoplasm", r"tumor", r"tumour",
    r"淋巴瘤", r"白血病", r"骨髓瘤", r"肉瘤",
    r"melanoma", r"sarcoma", r"lymphoma", r"leukemia", r"(?<![A-Za-z])CLL(?![A-Za-z])", r"(?<![A-Za-z])SLL(?![A-Za-z])", r"(?<![A-Za-z])HGIN(?![A-Za-z])",
]

# 排除模式（出现这些则不是独立原发诊断）
EXCLUDE_IN_CONTEXT = [
    r"转移", r"继发", r"复发", r"metastas", r"recurren",
    r"良性", r"benign", r"息肉", r"囊肿", r"纤维瘤",
    r"脂肪瘤", r"腺瘤", r"血管瘤", r"错构瘤", r"畸胎瘤",
    r"Warthin", r"腺淋巴瘤",  # Warthin瘤是良性的
    r"未见", r"未提示", r"排除", r"不考虑", r"不支持",
    r"否认", r"无.*(?:证据|发现|病灶)", r"不除外",
    r"可疑", r"疑似", r"待排", r"待查",
    r"炎症", r"结核", r"结节病",
    r"放射性", r"化疗后改变", r"放疗后",
    r"个人史", r"既往史",  # 单纯的个人史提及，无具体诊断
]

# 确认关键词（出现这些则提升可信度）
CONFIRM_KEYWORDS = [
    r"病理", r"活检", r"查见", r"确诊", r"免疫组化",
    r"IHC", r"穿刺", r"手术", r"切除", r"ESD",
    r"术后病理", r"活检报告", r"石蜡切片",
]

# 影像关键词（中等可信度）
IMAGING_KEYWORDS = [
    r"CT", r"MRI", r"PET", r"超声", r"影像",
    r"内镜", r"胃镜", r"肠镜", r"支气管镜",
    r"增强", r"占位", r"肿块", r"新生物",
]

# ================================================================
# 二、器官映射
# ================================================================

ORGAN_MAP = {
    "慢性淋巴细胞白血病": "血液", "小淋巴细胞淋巴瘤": "血液",
    "白血病": "血液", "淋巴瘤": "血液", "骨髓瘤": "血液",
    "CLL": "血液", "SLL": "血液", "lymphoma": "血液", "leukemia": "血液",
    # 消化系统
    "食管": "食管", "食道": "食管", "esophag": "食管",
    "贲门": "贲门", "胃底贲门": "贲门", "胃贲门": "贲门",
    "胃": "胃", "gastric": "胃", "stomach": "胃",
    "胃底": "胃", "胃体": "胃", "胃窦": "胃", "胃角": "胃",
    "残胃": "胃", "胃小弯": "胃",
    "十二指肠": "十二指肠", "duodenum": "十二指肠",
    "结肠": "结肠", "colon": "结肠",
    "直肠": "直肠", "rectum": "直肠",
    "乙状结肠": "结肠", "升结肠": "结肠", "横结肠": "结肠",
    "降结肠": "结肠", "盲肠": "结肠",
    "肝": "肝", "肝脏": "肝", "liver": "肝", "hepatic": "肝",
    "胆囊": "胆囊", "胆管": "胆管", "胆道": "胆管",
    "胰腺": "胰腺", "胰": "胰腺", "pancrea": "胰腺",
    # 呼吸系统
    "肺": "肺", "lung": "肺", "pulmonary": "肺",
    "支气管": "肺", "气管": "气管", "trachea": "气管",
    "左肺": "肺", "右肺": "肺", "左上肺": "肺", "左下肺": "肺",
    "右上肺": "肺", "右下肺": "肺", "肺门": "肺",
    # 头颈
    "喉": "喉", "larynx": "喉", "laryngeal": "喉",
    "下咽": "下咽", "hypopharynx": "下咽",
    "口咽": "口咽", "oropharynx": "口咽",
    "鼻咽": "鼻咽", "nasopharynx": "鼻咽",
    "口腔": "口腔", "舌": "舌", "唇": "唇",
    "腮腺": "腮腺", "甲状腺": "甲状腺", "thyroid": "甲状腺",
    # 泌尿
    "肾": "肾", "肾脏": "肾", "kidney": "肾", "renal": "肾",
    "膀胱": "膀胱", "bladder": "膀胱",
    "前列腺": "前列腺", "prostate": "前列腺",
    # 妇科
    "宫颈": "宫颈", "cervix": "宫颈", "cervical": "宫颈",
    "子宫": "子宫", "uterus": "子宫",
    "卵巢": "卵巢", "ovary": "卵巢",
    "子宫内膜": "子宫内膜", "endometr": "子宫内膜",
    "乳腺": "乳腺", "乳房": "乳腺", "breast": "乳腺",
    "外阴": "外阴", "阴道": "阴道",
    # 其他
    "脑": "脑", "brain": "脑", "cerebral": "脑", "颅内": "脑",
    "骨": "骨", "bone": "骨", "骨骼": "骨",
    "皮肤": "皮肤", "skin": "皮肤", "cutaneous": "皮肤",
    "胸膜": "胸膜", "pleura": "胸膜",
    "腹膜": "腹膜", "peritoneum": "腹膜",
    "睾丸": "睾丸", "testis": "睾丸",
    "食管胃交界": "贲门", "食管胃连接": "贲门",
    "食管胃连接处": "贲门",
}

# 按长度降序排列，优先匹配更长的词
ORGAN_KEYS_SORTED = sorted(ORGAN_MAP.keys(), key=len, reverse=True)

# ================================================================
# 三、组织学识别
# ================================================================

HISTOLOGY_PATTERNS = [
    (r"CLL|SLL|慢性淋巴细胞白血病|小淋巴细胞淋巴瘤", "CLL/SLL"),
    (r"HGIN|high.grade intraepithelial", "高级别上皮内瘤变"),
    (r"鳞状细胞癌", "鳞状细胞癌"), (r"鳞癌", "鳞状细胞癌"),
    (r"角化.*?鳞", "鳞状细胞癌"),
    (r"腺癌", "腺癌"), (r"adenocarcinoma", "腺癌"),
    (r"黏液腺癌", "黏液腺癌"), (r"印戒细胞癌", "印戒细胞癌"),
    (r"神经内分泌", "神经内分泌肿瘤"), (r"neuroendocrine", "神经内分泌肿瘤"),
    (r"小细胞癌", "小细胞癌"), (r"大细胞神经内分泌", "大细胞神经内分泌癌"),
    (r"淋巴瘤", "淋巴瘤"), (r"白血病", "白血病"),
    (r"肝细胞癌", "肝细胞癌"), (r"胆管细胞癌", "胆管细胞癌"),
    (r"cholangiocarcinoma", "胆管细胞癌"),
    (r"肉瘤", "肉瘤"), (r"sarcoma", "肉瘤"),
    (r"恶性黑色素瘤", "恶性黑色素瘤"), (r"melanoma", "恶性黑色素瘤"),
    (r"间质瘤", "胃肠道间质瘤"), (r"GIST", "胃肠道间质瘤"),
    (r"移行细胞癌", "移行细胞癌"),
    (r"基底细胞癌", "基底细胞癌"),
    (r"胶质母细胞瘤", "胶质母细胞瘤"),
    (r"高级别上皮内瘤变", "高级别上皮内瘤变"),
    (r"低级别上皮内瘤变", "低级别上皮内瘤变"),
    (r"原位癌", "原位癌"), (r"上皮内瘤变", "上皮内瘤变"),
    (r"异型增生", "异型增生"),
]

# ================================================================
# 四、日期提取
# ================================================================

DATE_PATTERNS = [
    r"(\d{4})[年\-\/\.](\d{1,2})[月\-\/\.](\d{1,2})[日号]?",
    r"(\d{4})[年\-\/\.](\d{1,2})[月]?",
    r"(\d{4})年",
    r"(\d{4})-(\d{2})-(\d{2})",
    r"(\d{4})/(\d{2})/(\d{2})",
]

# ================================================================
# 五、解剖连续性（对齐 Hybrid RULE 3）
# ================================================================

CONTIGUOUS_PAIRS = {
    ("食管", "贲门"), ("食管", "胃"), ("食管", "气管"),
    ("食管", "支气管"), ("食管", "下咽"), ("食管", "喉"),
    ("食管", "纵隔"), ("贲门", "胃"),
    ("下咽", "喉"), ("下咽", "食管"), ("喉", "气管"),
    ("口腔", "口咽"), ("口咽", "下咽"),
    ("结肠", "直肠"), ("胆囊", "肝"), ("胆管", "肝"),
}

# ================================================================
# 核心函数
# ================================================================

def identify_organ(text: str) -> Optional[str]:
    """从文本中识别器官"""
    for key in ORGAN_KEYS_SORTED:
        if key in text or re.search(re.escape(key), text, re.IGNORECASE):
            return ORGAN_MAP[key]
    return None


def identify_histology(text: str) -> Optional[str]:
    """从文本中识别组织学"""
    for pattern, label in HISTOLOGY_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return label
    return None


def extract_date_from_text(text: str) -> Optional[str]:
    """从文本中提取日期"""
    for pattern in DATE_PATTERNS:
        m = re.search(pattern, text)
        if m:
            groups = m.groups()
            try:
                if len(groups) >= 3:
                    return f"{groups[0]}-{int(groups[1]):02d}-{int(groups[2]):02d}"
                elif len(groups) >= 2:
                    return f"{groups[0]}-{int(groups[1]):02d}"
                elif len(groups) >= 1:
                    return f"{groups[0]}"
            except (ValueError, IndexError):
                continue
    return None


def parse_date(date_str: str) -> Optional[datetime]:
    """解析日期"""
    if not date_str:
        return None
    for fmt in ["%Y-%m-%d", "%Y-%m", "%Y"]:
        try:
            return datetime.strptime(date_str.strip(), fmt)
        except ValueError:
            continue
    return None


def months_between(d1: Optional[datetime], d2: Optional[datetime]) -> Optional[int]:
    if d1 is None or d2 is None:
        return None
    return abs((d1.year - d2.year) * 12 + d1.month - d2.month)


def has_cancer_keyword(text: str) -> bool:
    """检查是否包含癌症关键词"""
    for kw in CANCER_KEYWORDS:
        if re.search(kw, text, re.IGNORECASE):
            return True
    return False


def is_excluded(text: str) -> bool:
    """检查是否应排除"""
    for pattern in EXCLUDE_IN_CONTEXT:
        if re.search(pattern, text, re.IGNORECASE):
            return True
    return False


def has_confirmation(text: str) -> bool:
    """检查是否有病理确认"""
    for kw in CONFIRM_KEYWORDS:
        if re.search(kw, text, re.IGNORECASE):
            return True
    return False


def has_imaging(text: str) -> bool:
    """检查是否有影像支持"""
    for kw in IMAGING_KEYWORDS:
        if re.search(kw, text, re.IGNORECASE):
            return True
    return False


def are_contiguous(site1: str, site2: str) -> bool:
    if not site1 or not site2:
        return False
    for a, b in CONTIGUOUS_PAIRS:
        if (a in site1 and b in site2) or (b in site1 and a in site2):
            return True
        if (a in site1 and a in site2) or (b in site1 and b in site2):
            return True
    return False


def same_histology_type(h1: str, h2: str) -> bool:
    if not h1 or not h2:
        return False
    h1, h2 = h1.lower(), h2.lower()
    scc = {"鳞", "squamous"}
    adc = {"腺癌", "adenocarcinoma"}
    nec = {"神经内分泌", "小细胞", "neuroendocrine"}
    if any(s in h1 for s in scc) and any(s in h2 for s in scc):
        return True
    if any(s in h1 for s in adc) and any(s in h2 for s in adc):
        return True
    if any(s in h1 for s in nec) and any(s in h2 for s in nec):
        return True
    if h1 == h2:
        return True
    return False


def is_preinvasive(hist: str) -> bool:
    if not hist:
        return False
    h = hist.lower()
    return any(kw in h for kw in [
        "原位", "in situ", "上皮内瘤变", "异型增生",
        "hgin", "lgin", "dysplasia"
    ])


# ================================================================
# Step 1: 从 timeline_text 提取肿瘤事件（v2：找诊断语句）
# ================================================================

def extract_tumors_from_text(timeline_text: str) -> List[Dict]:
    """Conservative candidate mention extraction plus *limited* treatment linkage.

    No LLM, timeline modeling, treatment graph or arbitrary date-window clustering.
    A documented treatment/follow-up mention is linked to a diagnosis mention ONLY
    if site/histology do not conflict, the diagnosis anchor is unique, and the
    note does not introduce a new lesion/primary, metastasis or recurrence.
    Ambiguous same-site/same-histology diagnoses stay separate candidates.
    """
    if pd.isna(timeline_text) or not str(timeline_text).strip():
        return []
    segments = re.split(r'[。\n；;！!]', str(timeline_text))
    mentions=[]
    seen=set()
    for seg in segments:
        seg=seg.strip()
        if len(seg)<6 or not has_cancer_keyword(seg):
            continue
        organ=identify_organ(seg)
        if not organ:
            continue
        # Candidate extraction retains diagnostic uncertainty and negation.
        histology=identify_histology(seg) or ""
        date=extract_date_from_text(seg) or ""
        evidence=seg
        key=(organ,histology,date,evidence)
        if key in seen:
            continue
        seen.add(key)
        mentions.append({"site": organ, "histology": histology, "date": date,
                         "evidence": evidence})

    # A very small *mention-linkage* step, not tumor identity inference.
    # The same site + histology alone NEVER triggers a merge.
    treatment_pattern=re.compile(
        r'术后|辅助化疗|辅助放疗|术后化疗|术后放疗|根治术后|'
        r'post.?operative|adjuvant|post.?surgical', re.I)
    new_primary_pattern=re.compile(
        r'双原发|多原发|第二原发|独立原发|新原发|新发|再次确诊|初诊|首次确诊|'
        r'新发现|新病灶|另一病灶|另发|复查发现|复诊发现|复查检出|'
        r'second primary|new primary|separate primary', re.I)
    progression_pattern=re.compile(r'转移|复发|metastas|recurren', re.I)
    # Distinct recorded subsites must not be conflated solely because the
    # normalized organ/histology coincide.
    subsite_pattern=re.compile(
        r'食管上段|食管中段|食管下段|胸上段|胸中段|胸下段|颈段食管|'
        r'左上肺|左下肺|右上肺|右下肺|左上叶|左下叶|右上叶|右下叶', re.I)
    explicit_relation=re.compile(r'同一病灶|原病灶|既往病灶|上述病灶|该病灶|same lesion', re.I)
    diagnosis_pattern=re.compile(r'病理|活检|确诊|诊断为|提示鳞癌|提示腺癌|biopsy|patholog', re.I)

    # Anchor choice uses documentation rather than assuming early date means
    # the original primary; visits are not required to be in date order.
    anchor_positions=[]
    for i,m in enumerate(mentions):
        ev=m["evidence"]
        if new_primary_pattern.search(ev) or progression_pattern.search(ev):
            # Still retained as a candidate event, just not a linking anchor.
            continue
        if diagnosis_pattern.search(ev) and not treatment_pattern.search(ev):
            anchor_positions.append(i)
    merged_into=set()
    for i,m in enumerate(mentions):
        if i in anchor_positions or i in merged_into:
            continue
        ev=m["evidence"]
        if not (treatment_pattern.search(ev) or explicit_relation.search(ev)):
            continue
        if new_primary_pattern.search(ev) or progression_pattern.search(ev):
            continue
        matching=[]
        for j in anchor_positions:
            anchor=mentions[j]
            if m["site"] != anchor["site"]:
                continue
            # If both have specified histologies, they must agree. An
            # unspecified histology in a follow-up needs a UNIQUE anchor.
            if m["histology"] and anchor["histology"] and m["histology"] != anchor["histology"]:
                continue
            s1=set(subsite_pattern.findall(ev))
            s2=set(subsite_pattern.findall(anchor["evidence"]))
            if s1 and s2 and s1.isdisjoint(s2):
                continue
            matching.append(j)
        if len(matching) != 1:
            continue  # Ambiguous identity; do not guess.
        j=matching[0]
        anchor=mentions[j]
        anchor.setdefault("linked_followup_mentions", []).append(ev)
        # Treatment date must not replace the initial diagnosis date.
        merged_into.add(i)
    return [m for i,m in enumerate(mentions) if i not in merged_into]


# ================================================================
# Step 2: 规则判断（与 Hybrid 6条规则完全对齐）
# ================================================================

def _s3_date_bounds(value):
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
            exact = _s3_datetime.date(year, month, day)
            return exact, exact
        if month is not None:
            return _s3_datetime.date(year, month, 1), _s3_datetime.date(year, month, calendar.monthrange(year, month)[1])
        return _s3_datetime.date(year, 1, 1), _s3_datetime.date(year, 12, 31)
    except (ValueError, TypeError):
        return None


def _s3_pair_time(a, b):
    """Use bounds for partial dates; never invent a diagnosis day or month."""
    import calendar
    def plus_six(day):
        m = day.month - 1 + 6
        year, month = day.year + m // 12, m % 12 + 1
        return _s3_datetime.date(year, month, min(day.day, calendar.monthrange(year, month)[1]))
    a, b = _s3_date_bounds(a), _s3_date_bounds(b)
    if a is None or b is None:
        return 3
    if b[0] > plus_six(a[1]) or a[0] > plus_six(b[1]):
        return 1
    if b[1] <= plus_six(a[0]) and a[1] <= plus_six(b[0]):
        return 2
    return 3

def _regex_event_texts(tumor):
    return [str(tumor.get('evidence', ''))] + [str(s) for s in tumor.get('linked_followup_mentions', [])]


def _regex_diagnostic_support(tumor):
    """Decision-stage regex evidence heuristic, not an extraction decision."""
    malignancy = r'癌|恶性肿瘤|白血病|淋巴瘤|骨髓瘤|肉瘤|黑色素瘤|CLL|SLL|carcinoma|cancer|malignan|lymphoma|leukemia|myeloma|sarcoma|melanoma'
    uncertain = r'疑似|可疑|考虑|待排|不除外|不能排除|可能|担心|家族史|suspect|possible|cannot exclude|rule out|\?|？'
    grades=[]
    supported=False
    for text in _regex_event_texts(tumor):
        history_context=bool(re.search(r'既往|个人史|病史|history of|previously diagnosed',text,re.I))
        for statement in re.split(r'[。；;\n，,]',text):
            if not re.search(malignancy+'|HGIN|高级别上皮内瘤变|原位癌',statement,re.I):
                continue
            if re.search(uncertain,statement,re.I) or re.search(r'(无|未见|否认|排除|没有|不支持)[^，,]{0,12}('+malignancy+')',statement,re.I):
                continue
            if re.search(r'良性|benign',statement,re.I):
                continue
            supported=True
            path=bool(re.search(r'(病理|活检|免疫组化|IHC|histopathology|biopsy).{0,60}(示|诊断|证实|确诊|提示|为|[:：]|show|reveal|confirm)',statement,re.I))
            if re.search(r'(?:未|尚未|未曾|没有|无|暂无|尚无|拟|计划|建议)[^，,。；;]{0,6}(?:病理|活检|免疫组化|IHC)',statement,re.I):
                path=False
            history=bool(re.search(r'既往|个人史|病史|术后|放疗后|化疗后|history|previously',statement,re.I))
            if path and (not history_context or re.search(r'病理报告|活检报告|免疫组化报告|IHC report|histopathology report|biopsy report',text,re.I)):
                grades.append('A')
            elif history:
                grades.append('C')
            else:
                grades.append('B')
    return supported,strongest_evidence(grades) or 'C'


def _regex_independence_documented(tumor):
    return any(re.search(r'双原发|多原发|第二原发|独立原发|新原发|second primary|independent primary|separate primar',s,re.I)
               and not re.search(r'考虑|疑似|可疑|不除外|不能排除|不支持|否认|\?|？|suspect|possible|not independent',s,re.I)
               for text in _regex_event_texts(tumor) for s in re.split(r'[。；;\n]',text))


def _regex_progression_excludes_candidate(tumor):
    """History of an independent recurrent cancer is not erased as index spread."""
    if _regex_independence_documented(tumor):
        return False
    for text in _regex_event_texts(tumor):
        for s in re.split(r'[。；;\n]',text):
            if re.search(r'考虑|疑似|可能|不除外|不能排除|未见|否认|排除|无.{0,6}(?:转移|复发)|\?|？',s,re.I):
                continue
            target=re.escape(str(tumor.get('site','')))
            if re.search(r'转移性.{0,6}癌|食[管道]癌(?:术后|治疗后)?(?:吻合口|局部|原位)?复发|metastatic.{0,20}carcinoma',s,re.I):
                return True
            if target and re.search(r'食[管道]癌.{0,12}(?:转移至|转移到|侵犯|侵及).{0,6}'+target+r'|食[管道]癌.{0,6}'+target+r'.{0,3}转移',s,re.I):
                return True
    return False

def judge_spc(tumors: List[Dict]) -> Dict:
    """Regex baseline: explicit heuristic predictions, not clinical adjudication.

    The method remains regex-only. Location/histology alone never denotes
    metastasis. A negative means no qualifying pair was detected by these
    heuristics; it does not prove that the full clinical record has no SPC.
    """
    if not tumors:
        return {'is_spc':False,'SPC_type':0,'Evidence_level':'C',
                'reason':'Regex detected no candidate tumor; this is an extraction-limited prediction.',
                'rule_applied':'regex_no_candidate'}
    support={id(t):_regex_diagnostic_support(t) for t in tumors}
    indices=[t for t in tumors if t['site']=='食管' and support[id(t)][0]]
    if not indices:
        return {'is_spc':False,'SPC_type':0,'Evidence_level':'C',
                'reason':'Regex did not establish an esophageal index diagnosis from the candidate evidence.',
                'rule_applied':'regex_index_not_established'}
    index=indices[0]
    index_grade=support[id(index)][1]
    candidates=[]
    review_codes=[]
    for other in tumors:
        if other is index:
            continue
        joined=' '.join(_regex_event_texts(other))
        if is_preinvasive(other.get('histology','')) or re.search(r'原位癌|HGIN|carcinoma in situ|high.grade intraepithelial',joined,re.I):
            # An affirmative invasive component prevents an in-situ-only veto.
            invasive=any(re.search(r'浸润性.{0,8}癌|微浸润|\binvasive carcinoma\b',s,re.I)
                         and not re.search(r'未见.{0,8}浸润|无.{0,8}浸润|no invasion|non.invasive',s,re.I)
                         for s in re.split(r'[。；;\n，,]',joined))
            if not invasive:
                continue
        if not support[id(other)][0] or _regex_progression_excludes_candidate(other):
            continue
        same=same_histology_type(index.get('histology',''),other.get('histology',''))
        unspecified=not index.get('histology') or not other.get('histology')
        documented=_regex_independence_documented(other)
        timing=_s3_pair_time(index.get('date'),other.get('date'))
        if other['site']==index['site'] and (same or unspecified) and not documented:
            review_codes.append('same_organ_independence_not_detected')
            continue
        if timing in (2,3) and (same or unspecified) and not documented:
            review_codes.append('synchronous_or_unknown_time_additional_support_not_detected')
            continue
        # No anatomical adjacency veto. Distinct sites, compatible chronology,
        # and eligible diagnosis evidence remain available for the decision.
        candidates.append((other,timing))
    if not candidates:
        return {'is_spc':False,'SPC_type':0,'Evidence_level':index_grade,
                'reason':'Regex did not detect a sufficiently supported independent pair. This is a heuristic prediction, not a diagnosis of metastasis.',
                'rule_applied':';'.join(sorted(set(review_codes))) or 'regex_no_eligible_pair'}
    other,timing=candidates[0]
    grade=patient_evidence(index_grade,support[id(other)][1])
    return {'is_spc':True,'SPC_type':timing,'Evidence_level':grade,
            'reason':'Regex detected an eligible independent pair using site, histology, chronology and documented clinical context.',
            'rule_applied':'regex_supported_pair'}


# ================================================================
# Main
# ================================================================

def main():
    import csv
    import time
    from pathlib import Path
    with open(INPUT_FILE,encoding='utf-8-sig',newline='') as handle:
        inputs=list(csv.DictReader(handle))
    if not inputs or not {'patient_id','timeline_text'}<=set(inputs[0]):
        raise RuntimeError('invalid_input_columns')
    expected=[r['patient_id'] for r in inputs]
    if len(expected)!=len(set(expected)):
        raise RuntimeError('duplicate_input_case_ids')
    prepare_run(INPUT_FILE,OUTPUT_FILE,__file__,[])
    done=terminal_case_ids(OUTPUT_FILE)
    results=[]
    if Path(OUTPUT_FILE).exists():
        with open(OUTPUT_FILE,encoding='utf-8-sig',newline='') as handle:
            results=list(csv.DictReader(handle))
    for row in inputs:
        if row['patient_id'] in done:
            continue
        with audited_case(row['patient_id'],row['timeline_text'],output_path=OUTPUT_FILE):
            require_case_source(row['timeline_text'])
            started=time.monotonic()
            tumors=extract_tumors_from_text(row['timeline_text'])
            final=judge_spc(tumors)
            checked_prediction(final,None,where='regex decision',output_path=OUTPUT_FILE)
            results.append({'patient_id':row['patient_id'],**final,'extracted_tumors':json.dumps(tumors,ensure_ascii=False),
                            'n_tumors_extracted':len(tumors),**audit_case_costs(OUTPUT_FILE),'time_sec':round(time.monotonic()-started,6)})
            # Atomic output, preserving terminal failures separately.
            temporary=OUTPUT_FILE+'.tmp'
            pd.DataFrame(results).to_csv(temporary,index=False,encoding='utf-8-sig')
            os.replace(temporary,OUTPUT_FILE)
        write_run_summary(OUTPUT_FILE,expected)
    summary=write_run_summary(OUTPUT_FILE,expected)
    print('Processed {processed}/{expected}; valid {valid}; technical failures {failed}'.format(**summary))
    return 0 if summary['status']=='complete' else 2


if __name__ == "__main__":
    raise SystemExit(main())
