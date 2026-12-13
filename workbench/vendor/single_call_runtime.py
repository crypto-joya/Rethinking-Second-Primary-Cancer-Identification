"""Bounded technical recovery for streamed single-call timeline output."""
import copy
import json
import re

from vendor.extraction_normalization import RepetitionDetected

REPETITION_MESSAGE = 'Single call事件或病灶序列重复两轮；本次输出已中止。'
TABLE = re.compile(r'"(events|tumors)"\s*:\s*\[')
FIELDS = ('record_id', 'site', 'histology', 'current_status', 'tumor_type',
          'type_basis', 'record_relation', 'diagnosis_date_text',
          'diagnosis_date_basis', 'Evidence_level', 'evidence')


class SingleCallLoopGuard:
    """Compare complete rows within a table, never infer lesion identity.

    IDs and prose can change on every loop, so signatures use the clinical
    fields plus source record and evidence. Tables have separate histories.
    A repeated row (AA) or block (ABAB, ABCABC, ...) triggers on round two.
    No output is deleted or turned into a clinical decision by this guard.
    """
    def __init__(self):
        self.buffer = ''
        self.cursor = 0
        self.table = None
        self.keys = []
        self.hit = None

    def feed(self, text):
        self.buffer += text
        decoder = json.JSONDecoder()
        while True:
            if self.table is None:
                match = TABLE.search(self.buffer, self.cursor)
                if not match:
                    return
                self.table = match[1]
                self.cursor = match.end()
                self.keys = []
            while self.cursor < len(self.buffer) and self.buffer[self.cursor] in ' ,\r\n\t':
                self.cursor += 1
            if self.cursor >= len(self.buffer):
                return
            if self.buffer[self.cursor] == ']':
                self.cursor += 1
                self.table = None
                continue
            if self.buffer[self.cursor] != '{':
                return
            try:
                row, end = decoder.raw_decode(self.buffer, self.cursor)
            except ValueError:
                return
            self.cursor = end
            # Let ordinary schema validation handle malformed rows.
            if not isinstance(row, dict) or not all(k in row for k in ('site', 'histology', 'evidence')):
                self.keys.append(None)
                continue
            clinical = {key: row[key] for key in FIELDS if key in row}
            if isinstance(clinical.get('evidence'), list):
                clinical['evidence'] = sorted(set(clinical['evidence'])) if all(
                    isinstance(ref, str) for ref in clinical['evidence']) else clinical['evidence']
            self.keys.append(json.dumps(clinical, ensure_ascii=False, sort_keys=True))
            for width in range(1, len(self.keys) // 2 + 1):
                previous, latest = self.keys[-2 * width:-width], self.keys[-width:]
                if None not in latest and previous == latest:
                    self.hit = dict(table=self.table, threshold=2, repeated_rounds=2,
                                    block_size=width, complete_rows=len(self.keys),
                                    policy='same_clinical_fields_record_and_evidence; IDs_and_prose_ignored')
                    raise RepetitionDetected(REPETITION_MESSAGE)

    def audit(self):
        return copy.deepcopy(self.hit)


def generate_step(inference, model, prompt, source_chars, schema, audit):
    """One initial attempt, at most one technical retry; keep both responses."""
    from engine import RunError
    audit.update(stage='timeline_single_call', maximum_retries=1, attempts=[])
    for attempt in range(2):
        stage = 'timeline_single_call' if attempt == 0 else 'timeline_single_call_output_retry_1'
        entry = dict(stage=stage, accepted=False)
        audit['attempts'].append(entry)
        feedback = '' if attempt == 0 else (
            '\n\nTECHNICAL OUTPUT RETRY: The preceding generation repeated rows or '
            'reached the output limit. Return one complete JSON for the SAME full '
            'patient input. Reuse lesion IDs; emit each diagnostic change once. '
            'Do not regenerate unchanged history. Preserve relevant past and '
            'hematologic cancers, uncertain lesions and contrary evidence. '
            'Do not fabricate facts or infer the clinical answer from this feedback. '
            'Use the same criteria and compact JSON. No text outside JSON.')
        try:
            raw = inference.generate_raw(model, prompt + feedback, stage, source_chars, schema)
        except RunError as error:
            entry['error'] = str(error)
            if getattr(error, 'repetition_audit', None):
                entry['loop_guard'] = error.repetition_audit
            retryable = str(error) in (REPETITION_MESSAGE,
                '模型输出达到长度上限；本例按失败保存，不生成SPC结论。')
            if not retryable or attempt == 1:
                error.partial_result = dict(getattr(error, 'partial_result', {}),
                                            technical_recovery={'single_call': copy.deepcopy(audit)})
                raise
        else:
            entry['accepted'] = True
            return raw
