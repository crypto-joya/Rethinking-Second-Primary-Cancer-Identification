from spc_v5r_safety import (
    prepare_run, checked_prediction, save_failed_output, record_llm_metadata, NUM_CTX, NUM_PREDICT, spc_type_from_dates, strongest_evidence, patient_evidence, explicit_progression, audited_case, terminal_case_ids, write_run_summary, audited_call_llm, begin_audit_case, audit_case_details, require_case_source, audit_case_costs,
)

import pandas as pd
import requests
import json
import time
import os
import re
from datetime import datetime
from tqdm import tqdm
from typing import Tuple, Dict, List, Any

# =========================
# Config
# =========================
API_URL = os.environ.get("SPC_OLLAMA_URL", "http://localhost:11434/api/generate")
MODEL_EXTRACT = "deepseek-r1:32b"
MODEL_REASON = "deepseek-r1:32b"
INPUT_FILE = os.environ.get("SPC_INPUT_FILE", "LLM_input_annotated_22.csv")
RUN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "LOCAL_RESULTS_PRIVATE", os.environ.get("SPC_RUN_ID", "dev_trial1"))
OUTPUT_FILE = os.path.join(RUN_DIR, "script_2_hybrid_base_v5_revised_predictions.csv")
ERROR_LOG = os.path.join(RUN_DIR, "script_2_hybrid_base_v5_error.log")
MAX_RETRIES = 3
TIMEOUT = 720

# =========================
# LLM
# =========================
def call_llm(model: str, prompt: str, *, audit_stage: str) -> str:
    return audited_call_llm(model=model, prompt=prompt, stage=audit_stage,
                            output_path=OUTPUT_FILE, api_url=API_URL,
                            max_attempts=MAX_RETRIES, timeout=TIMEOUT)

# =========================
# Utils
# =========================
def log_error(msg: str):
    with open(ERROR_LOG, "a") as f:
        f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")

def clean_json(raw: str) -> str:
    if raw is None:
        return ""
    # Remove thinking process tags like <think...</think >
    raw = re.sub(r"<think[\s\S]*?</think\s*>", "", raw, flags=re.DOTALL)
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        return m.group(0)
    stripped = re.sub(r"```.*?```", "", raw, flags=re.DOTALL)
    m = re.search(r"\{.*\}", stripped, re.DOTALL)
    return m.group(0) if m else raw

def safe_json(raw: str) -> dict:
    try:
        return json.loads(clean_json(raw))
    except:
        return None

# =========================
# Step 1: Extraction (v4 — with deduplication)
# =========================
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

def extract(text: str) -> Tuple[list, str]:
    """Extract tumor events. Returns (parsed_tumors_list, raw_llm_output)."""
    raw = call_llm(MODEL_EXTRACT, extract_prompt(text), audit_stage='extraction')
    d = safe_json(raw)
    if not isinstance(d, dict) or not isinstance(d.get("tumors"), list):
        save_failed_output(raw, where="extraction", output_path=OUTPUT_FILE,
                           error="malformed extraction JSON")
        raise RuntimeError("Extraction returned malformed JSON; not a valid single-tumor/non-SPC result")
    tumors = d["tumors"]
    return tumors, raw or ""

# =========================
# Step 2: Reasoning (v4 — with clinical decision rules)
# =========================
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

# Mapping for SPC_type in case LLM returns text instead of numbers
SPC_TYPE_MAP = {
    "0": 0, "non-spc": 0, "none": 0,
    "1": 1, "metachronous": 1, "metachronous spc": 1,
    "2": 2, "synchronous": 2, "synchronous spc": 2,
    "3": 3, "indeterminate": 3, "indeterminate spc": 3
}

def reason(tumors: list) -> Tuple[Dict[str, Any], str]:
    raw = call_llm(MODEL_REASON, reasoning_prompt(tumors), audit_stage='reasoning')
    d = safe_json(raw)

    if not d:
        return {"is_spc": None, "SPC_type": None, "Evidence_level": None, "reason": "parse_error"}, raw

    # Handle is_spc bool, int, and string properly
    is_spc = d.get("is_spc")
    if isinstance(is_spc, bool):
        pass
    elif isinstance(is_spc, int):
        is_spc = bool(is_spc) if is_spc in (0, 1) else None
    elif isinstance(is_spc, str):
        raw_bool = is_spc.lower().strip()
        is_spc = True if raw_bool in ("true", "yes", "1") else False if raw_bool in ("false", "no", "0") else None
    else:
        is_spc = None

    # Handle SPC_type string mapping and validation
    spc_type = d.get("SPC_type")
    if isinstance(spc_type, int):
        pass
    elif isinstance(spc_type, str):
        mapped = SPC_TYPE_MAP.get(str(spc_type).lower().strip())
        if mapped is not None:
            spc_type = mapped
        else:
            try:
                spc_type = int(spc_type)
            except:
                spc_type = None
    else:
        spc_type = None

    if spc_type not in [0, 1, 2, 3]:
        spc_type = None

    # Handle Evidence_level case-insensitively
    evidence = d.get("Evidence_level", "")
    if isinstance(evidence, str):
        evidence = evidence.upper().strip()
    if evidence not in ["A", "B", "C"]:
        evidence = None

    return {
        "is_spc": is_spc,
        "SPC_type": spc_type,
        "Evidence_level": evidence,
        "reason": d.get("reason", "")
    }, raw

# =========================
# Resume
# =========================
def load_existing() -> Tuple[pd.DataFrame, set]:
    if os.path.exists(OUTPUT_FILE):
        try:
            df = pd.read_csv(OUTPUT_FILE, dtype={"patient_id": str})
            if "patient_id" in df.columns:
                return df, set(df["patient_id"])
            else:
                return pd.DataFrame(), set()
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            return pd.DataFrame(), set()
    return pd.DataFrame(), set()

# =========================
# Main
# =========================
def main():
    if not os.path.exists(INPUT_FILE):
        print(f"Error: Input file '{INPUT_FILE}' not found.")
        return
    prepare_run(INPUT_FILE, OUTPUT_FILE, __file__, [MODEL_EXTRACT, MODEL_REASON])
    df = pd.read_csv(INPUT_FILE, dtype={'patient_id': str})
    required_cols = {'patient_id', 'timeline_text'}
    if not required_cols.issubset(set(df.columns)):
        missing = required_cols - set(df.columns)
        raise ValueError(f'Input CSV missing required columns: {missing}')
    existing, done = load_existing()
    done.update(terminal_case_ids(OUTPUT_FILE))
    results = existing.to_dict('records')
    for _, row in tqdm(df.iterrows(), total=len(df)):
        pid = row['patient_id']
        if pid in done:
            continue
        with audited_case(str(pid), row['timeline_text'], output_path=OUTPUT_FILE):
            require_case_source(row['timeline_text'])
            start = time.time()
            tumors, extract_raw = extract(row['timeline_text'])
            final, reason_raw = reason(tumors)
            audit_case_details(reasoning_rounds=1, revision_rounds=0)
            checked_prediction(final, reason_raw, where='hybrid reasoning', output_path=OUTPUT_FILE)
            results.append({'patient_id': pid, 'is_spc': final['is_spc'], 'SPC_type': final['SPC_type'], 'Evidence_level': final['Evidence_level'], 'reason': final['reason'], 'extracted_tumors': json.dumps(tumors, ensure_ascii=False), 'extract_raw_output': extract_raw, 'raw_output': reason_raw, 'time_sec': round(time.time() - start, 2)})
            results[-1].update(audit_case_costs(OUTPUT_FILE))
            tmp = OUTPUT_FILE + '.tmp'
            pd.DataFrame(results).to_csv(tmp, index=False)
            os.replace(tmp, OUTPUT_FILE)
    print(f"\n{'=' * 50}")
    print(f' Valid predictions: {len(results)} patients')
    print(f' Output: {OUTPUT_FILE}')
    print(f"{'=' * 50}")
    summary = write_run_summary(OUTPUT_FILE, df['patient_id'].astype(str).tolist())
    print('Processed: {processed}/{expected}; valid predictions: {valid}; technical failures: {failed}'.format(**summary))
    if summary['failed'] or summary['unprocessed']:
        raise SystemExit(2)

if __name__ == "__main__":
    main()
