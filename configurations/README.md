# C1–C7 standalone source scripts

| Configuration | Source version | Entry point |
| --- | --- | --- |
| C1 | v5r | [script_rule-based_spc_v5r.py](script_rule-based_spc_v5r.py) |
| C2 | v5r | [script_end-to-end_llm_no_study_criteria_v5r.py](script_end-to-end_llm_no_study_criteria_v5r.py) |
| C3 | v5r | [script_end-to-end_llm_study_criteria_v5r.py](script_end-to-end_llm_study_criteria_v5r.py) |
| C4 | v4.2.6 | [script_timeline_single_call__v4_2_6.py](script_timeline_single_call__v4_2_6.py) |
| C5 | v5r | [script_2_hybrid_base_no_study_criteria_v5r.py](script_2_hybrid_base_no_study_criteria_v5r.py) |
| C6 | v5r | [script_2_hybrid_base_study_criteria_v5r.py](script_2_hybrid_base_study_criteria_v5r.py) |
| C7 | v2.2.0 | [script_timeline_reasoning__v2_2_0.py](script_timeline_reasoning__v2_2_0.py) |

Install dependencies with `python3 -m pip install -r requirements.txt`. Use a CSV with `patient_id` and `timeline_text` columns. For C1, C2, C3, C5 and C6, set `SPC_INPUT_FILE` and run the corresponding script in Python. C1 is regex based. For C4 and C7, use `--input FILE --output FILE`; add `--execute` to enable inference. See each script for its model settings and available options. The standalone timeline scripts retain their original dataset and Ollama compatibility checks.

The scripts retain their original prompts and logic. This directory records the source versions listed above. The graphical workbench has its own execution and audit layer.
