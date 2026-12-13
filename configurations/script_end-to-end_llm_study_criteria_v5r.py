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

# =========================
# Config
# =========================
API_URL = os.environ.get("SPC_OLLAMA_URL", "http://localhost:11434/api/generate")
MODEL = "deepseek-r1:32b"

INPUT_FILE = os.environ.get("SPC_INPUT_FILE", "LLM_input_annotated_22.csv")
RUN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "LOCAL_RESULTS_PRIVATE", os.environ.get("SPC_RUN_ID", "dev_trial1"))
OUTPUT_FILE = os.path.join(RUN_DIR, "script_end-to-end_llm_v5_revised_predictions.csv")
ERROR_LOG = os.path.join(RUN_DIR, "script_end-to-end_llm_v5_error.log")

MAX_RETRIES = 3
TIMEOUT = 720


# =========================
# Prompt — Pure Reasoning (baseline, no clinical rules)
# =========================
def build_prompt(text) -> str:
    return f"""You are an experienced oncology clinician specializing in esophageal cancer and multiple primary cancers.

Based on the longitudinal clinical records below, determine whether the patient has a second primary cancer (SPC).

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

================================ CLINICAL RECORDS ================================
{text}
"""


# =========================
# LLM
# =========================
def call_llm(prompt, *, audit_stage: str) -> str:
    return audited_call_llm(model=MODEL, prompt=prompt, stage=audit_stage,
                            output_path=OUTPUT_FILE, api_url=API_URL,
                            max_attempts=MAX_RETRIES, timeout=TIMEOUT)


# =========================
# JSON 清洗
# =========================
def extract_valid_json(raw):

    if raw is None:
        return None

    # 1. 去掉 <think
    raw = re.sub(r"<think[\s\S]*?</think\s*>", "", raw, flags=re.DOTALL)

    # 2. 修复 True/False
    raw = raw.replace("True", "true").replace("False", "false")

    # 3. 找所有 JSON 块（非贪婪）
    matches = re.findall(r"\{[\s\S]*?\}", raw)

    # 4. 返回第一个合法 JSON
    for m in matches:
        try:
            json.loads(m)
            return m
        except:
            continue

    return None


# =========================
# 解析
# =========================
def parse_output(raw):

    json_str = extract_valid_json(raw)

    if not json_str:
        return {
            "is_spc": None,
            "SPC_type": None,
            "Evidence_level": None,
            "reason": "parse_error"
        }

    try:
        data = json.loads(json_str)
    except:
        return {
            "is_spc": None,
            "SPC_type": None,
            "Evidence_level": None,
            "reason": "json_error"
        }

    # 标准化
    is_spc = data.get("is_spc")
    if isinstance(is_spc, str):
        raw_bool = is_spc.lower().strip()
        is_spc = True if raw_bool in ("true", "yes", "1") else False if raw_bool in ("false", "no", "0") else None

    spc_type = data.get("SPC_type")
    if isinstance(spc_type, str):
        try:
            spc_type = int(spc_type)
        except:
            spc_type = None

    evidence = data.get("Evidence_level")
    if isinstance(evidence, str):
        evidence = evidence.upper().strip()
    if evidence not in ["A", "B", "C"]:
        evidence = None

    return {
        "is_spc": is_spc if isinstance(is_spc, bool) else None,
        "SPC_type": spc_type if spc_type in [0, 1, 2, 3] else None,
        "Evidence_level": evidence,
        "reason": data.get("reason", "")
    }


# =========================
# Utils
# =========================
def log_error(msg):
    with open(ERROR_LOG, "a") as f:
        f.write(f"[{datetime.now()}] {msg}\n")


def load_existing():
    if os.path.exists(OUTPUT_FILE):
        try:
            df = pd.read_csv(OUTPUT_FILE, dtype={"patient_id": str})
            if "patient_id" in df.columns:
                return df, set(df["patient_id"])
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            pass
    return pd.DataFrame(), set()


# =========================
# Main
# =========================
def main():
    if not os.path.exists(INPUT_FILE):
        print(f"Error: Input file '{INPUT_FILE}' not found.")
        return
    prepare_run(INPUT_FILE, OUTPUT_FILE, __file__, [MODEL])
    df = pd.read_csv(INPUT_FILE, dtype={'patient_id': str})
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
            raw = call_llm(build_prompt(row['timeline_text']), audit_stage='end_to_end')
            if raw is None:
                parsed = {'is_spc': None, 'SPC_type': None, 'Evidence_level': None, 'reason': 'LLM_FAIL'}
            else:
                parsed = parse_output(raw)
            audit_case_details(reasoning_rounds=1, revision_rounds=0)
            checked_prediction(parsed, raw, where='LLM-only response', output_path=OUTPUT_FILE)
            results.append({'patient_id': pid, 'is_spc': parsed['is_spc'], 'SPC_type': parsed['SPC_type'], 'Evidence_level': parsed['Evidence_level'], 'reason': parsed['reason'], 'raw_output': raw if raw else '', 'time_sec': round(time.time() - start, 2)})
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
