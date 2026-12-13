"""Frozen prompt functions only; never executes the original batch worker."""
import json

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
