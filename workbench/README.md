# SPC Workbench v0.3.30

A locally hosted, bilingual research interface for C3 with optional case-library support.

1. Install Python 3.10 or later. Install the dependencies in `requirements.txt` for XLSX support.
2. Start Ollama and download a compatible local text model.
3. Run `python3 app.py` from this directory and open http://127.0.0.1:8766/.
4. Import a CSV or XLSX file with one patient per row. The default columns are `patient_id` and `timeline_text`. The application includes a synthetic demonstration.

To translate a case-library card, switch to English and click **Translate this card**. Translations run in the selected local model and are cached locally until the source card changes. Clinical records, quotations, and original model rationales display in their source language.

The public package includes general reference cards and a synthetic import template. It excludes the study datasets, study-derived case examples, and local run history. Keep generated application data in the ignored `LOCAL_DATA_PRIVATE/` directory.
