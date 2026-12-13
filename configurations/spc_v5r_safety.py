"""Conservative support functions for targeted v5 SPC correction.

Do NOT classify a missing LLM output as non-SPC. This module does not impose
an alternate LLM JSON schema; the original v5 four fields remain authoritative.
"""
from __future__ import annotations

import calendar
import datetime as dt
import hashlib
import json
import os
import platform
import sys
import pathlib
import tempfile
from typing import Any, Dict, Iterable, Optional

EXPECTED_INPUT_SHA256 = {
    "dev": "57bd60e0588cb7b9f69120ede2dd5650034e5d65526a17e5e1849fe48f124621",
    "test": "22e2656550a9b049db84f298445b74c559fbff66766216a03e31632a869db97c",
}
EXPECTED_MODEL_DIGEST = {
    "deepseek-r1:32b": "edba8017331d15236e57480eb45406c0d721db77a4cdcf234df500fc2ad3960c",
    "qwen2.5:14b": "7cdf5a0187d5c58cc5d369b255592f7841d1c4696d45a8c8a9489440385b22f6",
    "qwen2.5:32b": "9f13ba1299afea09d9a956fc6a85becc99115a6d596fae201a5487a03bdc4368",
}

NUM_CTX = int(os.environ.get("SPC_NUM_CTX", "32768"))
NUM_PREDICT = int(os.environ.get("SPC_NUM_PREDICT", "8192"))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_json(path: str, payload: dict) -> None:
    parent = pathlib.Path(path).parent
    parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".manifest_", dir=str(parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def prepare_run(input_path: str, output_path: str, script_path: str, models: Iterable[str] = ()) -> dict:
    """Freeze inputs, code, model tags/digests and options for safe resume.

    Queries local runtime metadata and input hashes; never sends clinical text.
    """
    phase = os.environ.get("SPC_PHASE", "dev").strip()
    if phase not in EXPECTED_INPUT_SHA256:
        raise ValueError("SPC_PHASE must be dev or test")
    models = tuple(dict.fromkeys(models))
    digest = sha256_file(input_path)
    expected = EXPECTED_INPUT_SHA256[phase]
    if digest != expected:
        raise RuntimeError(f"Input SHA-256 mismatch for {phase}: {digest}. Original input was not changed.")
    if phase == "test" and os.environ.get("SPC_TEST_UNLOCK") != "I_HAVE_FROZEN_DEV_CODE":
        raise RuntimeError("Test dataset locked until developer code is frozen; set SPC_TEST_UNLOCK explicitly.")
    actual_digests: Dict[str, str] = {}
    ollama_version = None
    if models:
        
        _local_endpoint(os.environ.get("SPC_OLLAMA_URL", "http://localhost:11434/api/generate"))
        import requests
        base = os.environ.get("SPC_OLLAMA_URL", "http://localhost:11434/api/generate")
        tags_url = base.rsplit("/api/generate", 1)[0] + "/api/tags"
        response = requests.get(tags_url, timeout=15)
        response.raise_for_status()
        installed = {x.get("name"): x.get("digest") for x in response.json().get("models", [])}
        try:
            v = requests.get(base.rsplit("/api/generate", 1)[0] + "/api/version", timeout=5)
            v.raise_for_status()
            ollama_version = v.json().get("version")
        except Exception:
            ollama_version = "unavailable"
        for m in models:
            d = installed.get(m)
            if not d:
                raise RuntimeError(f"Ollama model not installed: {m}")
            if d != EXPECTED_MODEL_DIGEST[m]:
                raise RuntimeError(f"Model digest mismatch for {m}: {d}; expected {EXPECTED_MODEL_DIGEST[m]}")
            actual_digests[m] = d

    manifest = {
        "phase": phase,
        "run_id": os.environ.get("SPC_RUN_ID", "dev_trial1"),
        "input_sha256": digest,
        "code_sha256": sha256_file(script_path),
        "model_digests": actual_digests,
        "model_tags": list(models),
        "ollama_url": os.environ.get("SPC_OLLAMA_URL", "http://localhost:11434/api/generate"),
        "ollama_version_observed": ollama_version,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "options": {"temperature": 0.6, "seed": 42, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT},
        "other_ollama_sampling_options": "not explicitly set; model/runtime defaults",
        "llm_json_schema": "Original v5: is_spc, SPC_type, Evidence_level, reason",
        "source": "Targeted modification of original git_SPC_LLM v5; no v6 runtime engine",
    }
    manifest["audit"] = collect_audit_provenance(script_path, models, ollama_version, manifest["ollama_url"])
    dest = pathlib.Path(output_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = str(dest.with_suffix(".manifest.json"))
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            earlier = json.load(f)
        if earlier != manifest:
            raise RuntimeError("RESUME BLOCKED: code/input/model/options changed. Start a NEW SPC_RUN_ID.")
    else:
        if dest.exists():
            raise RuntimeError("RESUME BLOCKED: existing predictions without manifest. Use a new SPC_RUN_ID.")
        _atomic_json(manifest_path, manifest)
    snapshot = dest.parent / 'source_snapshot'
    snapshot.mkdir(exist_ok=True)
    for filename, expected_sha in manifest['audit']['runtime_source_sha256'].items():
        origin = pathlib.Path(script_path).resolve().parent / filename
        if sha256_file(origin) != expected_sha:
            raise RuntimeError('source_changed_during_prepare')
        target = snapshot / filename
        if target.exists() and sha256_file(target) != expected_sha:
            raise RuntimeError('source_snapshot_changed_use_new_run_id')
        if not target.exists():
            target.write_bytes(origin.read_bytes())
    return manifest


def require_valid_prediction(result: dict, *, where: str) -> None:
    """Structural validation of the original four-field output, not new JSON schema."""
    if not isinstance(result, dict):
        raise CasePredictionValidationError(f"{where}: result not a dict")
    if type(result.get("is_spc")) is not bool:
        raise CasePredictionValidationError(f"{where}: missing/invalid is_spc; do not record a non-SPC")
    typ = result.get("SPC_type")
    if type(typ) is not int or typ not in (0, 1, 2, 3):
        raise CasePredictionValidationError(f"{where}: invalid SPC_type")
    if result.get("is_spc") and typ == 0:
        raise CasePredictionValidationError(f"{where}: SPC positive but SPC_type=0")
    if result.get("is_spc") is False and typ != 0:
        raise CasePredictionValidationError(f"{where}: SPC negative but SPC_type!=0")
    if result.get("Evidence_level") not in ("A", "B", "C"):
        raise CasePredictionValidationError(f"{where}: missing/invalid evidence grade")
    if not isinstance(result.get("reason"), str):
        raise CasePredictionValidationError(f"{where}: non-string reason")


def record_llm_metadata(payload: dict, *, output_path: str, model: str) -> None:
    """Save non-identifying Ollama token/counter metadata for reproducibility.

    A token count is not by itself proof that no implicit truncation occurred.
    """
    record = {
        "model_tag": model,
        "prompt_eval_count": payload.get("prompt_eval_count"),
        "eval_count": payload.get("eval_count"),
        "done_reason": payload.get("done_reason"),
        "load_duration_ns": payload.get("load_duration"),
        "total_duration_ns": payload.get("total_duration"),
        "requested_num_ctx": NUM_CTX,
        "requested_num_predict": NUM_PREDICT,
    }
    output_path += ".ollama_metadata.jsonl"
    pathlib.Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def save_failed_output(raw: Optional[str], *, where: str, output_path: str, error: str = "") -> None:
    """Append malformed response locally without ever uploading PHI or passing it through a service.

    These are PRIVATE files; do not share them publicly.
    """
    path = output_path + ".technical_failures.jsonl"
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"stage": where, "error": error, "raw_response": raw}, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def checked_prediction(result: dict, raw: Optional[str], *, where: str, output_path: str) -> None:
    try:
        require_valid_prediction(result, where=where)
    except (RuntimeError, ValueError) as e:
        save_failed_output(raw, where=where, output_path=output_path, error=str(e))
        raise


def add_months(day: dt.date, months: int) -> dt.date:
    month0 = day.month - 1 + months
    y = day.year + month0 // 12
    m = month0 % 12 + 1
    return dt.date(y, m, min(day.day, calendar.monthrange(y, m)[1]))


def exact_date(value: Any) -> Optional[dt.date]:
    """Only full YYYY-MM-DD dates can resolve the six-calendar-month boundary.

    A YYYY or YYYY-MM approximation is not a genuine dated diagnosis.
    """
    import re
    s = str(value or "").strip()
    match = re.fullmatch(r"(\d{4})[-/.年](\d{1,2})[-/.月](\d{1,2})(?:日)?", s)
    if not match:
        return None
    try:
        return dt.date(*map(int, match.groups()))
    except ValueError:
        return None


def spc_type_from_dates(date1: Any, date2: Any) -> int:
    a, b = exact_date(date1), exact_date(date2)
    if a is None or b is None:
        return 3
    early, late = sorted((a, b))
    return 2 if late <= add_months(early, 6) else 1


def strongest_evidence(grades: Iterable[str]) -> Optional[str]:
    rank = {"A": 3, "B": 2, "C": 1}
    found = [g for g in grades if g in rank]
    return max(found, key=rank.get) if found else None


def patient_evidence(index_level: Optional[str], secondary_level: Optional[str] = None) -> Optional[str]:
    rank = {"A": 3, "B": 2, "C": 1}
    if index_level not in rank:
        return None
    if secondary_level is None:
        return index_level
    if secondary_level not in rank:
        return None
    return min((index_level, secondary_level), key=rank.get)


def explicit_progression(text: str) -> bool:
    """Strong *explicit* relation cues, without treating any 'metastasis' mention as a veto."""
    import re
    s = str(text or "").lower()
    if re.search(r"(无|未见|排除|否认|没有|not|no|without)[^。;；,，]{0,12}(转移|复发|metasta|recurr)", s):
        return False
    return bool(re.search(r"(考虑|提示|符合|确诊|明确|证实|病理证实)[^。;；,，]{0,12}(转移|复发)|(?:confirmed|consistent with)\s+(?:metasta|recurr)|\bmetastatic\b", s))


# Candidate audit integration; original four-field outputs are preserved.



class CasePredictionValidationError(RuntimeError):
    """Invalid prediction, distinct from fatal setup errors."""
    pass





import collections
import copy
import csv
import datetime
import importlib.metadata
import re
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse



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


EXTRACTION_SCHEMA = {
    'type': 'object',
    'properties': {'tumors': {
        'type': 'array',
        'items': {
            'type': 'object',
            'properties': {key: {'type': 'string'} for key in ('site', 'histology', 'date', 'evidence')},
            'required': ['site', 'histology', 'date', 'evidence'],
            'additionalProperties': False,
        },
    }},
    'required': ['tumors'],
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


def validate_extraction(value: dict) -> None:
    if set(value) != {'tumors'} or not isinstance(value['tumors'], list):
        raise AuditFailure('invalid_extraction_fields')
    fields = {'site', 'histology', 'date', 'evidence'}
    for tumor in value['tumors']:
        if not isinstance(tumor, dict) or set(tumor) != fields or not all(isinstance(tumor[k], str) for k in fields):
            raise AuditFailure('invalid_extraction_event')


@dataclass(frozen=True)
class RuntimePolicy:
    context_tokens: int = 32768
    maximum_generated_tokens: int = 8192
    temperature: float = 0.6
    seed: int = 42

    def __post_init__(self):
        if self.context_tokens < 1 or self.maximum_generated_tokens < 1:
            raise ValueError('invalid_token_budget')


class LocalRequestAudit:
    """One attempt per call. Any retry policy must be specified by the caller."""

    def __init__(self, log_path: Path, *, policy=RuntimePolicy(), endpoint='http://localhost:11434/api/generate', post: Callable | None = None):
        url = urlparse(endpoint)
        if url.scheme != 'http' or url.hostname not in ('localhost', '127.0.0.1', '::1') or url.path != '/api/generate' or url.username or url.password:
            raise ValueError('endpoint_must_be_local_ollama')
        self.log_path = Path(log_path)
        self.policy = policy
        self.endpoint = endpoint
        if post is None:
            import requests
            post = requests.post
        self.post = post
        self.last_response = None

    def _record(self, record):
        record = dict(record)
        record['time_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.log_path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
        with os.fdopen(fd, 'a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + '\n')
            handle.flush()
            os.fsync(handle.fileno())

    def generate(self, *, case_id: str, stage: str, model: str, prompt: str, attempt: int = 1, source_text: str | None = None, timeout: int = 720, format_schema=None, frozen_values=None, repair_round: int = 0, task_prompt_sha256=None) -> dict:
        self.last_response = None
        if stage not in ('extraction', 'reasoning', 'initial_reasoning', 'reflection', 'end_to_end'):
            raise ValueError('invalid_stage')
        if model not in ('deepseek-r1:32b', 'qwen2.5:14b', 'qwen2.5:32b'):
            raise ValueError('unapproved_model_tag')
        if not isinstance(case_id, str) or not case_id or not isinstance(prompt, str) or not prompt:
            raise ValueError('invalid_request_identity_or_prompt')
        if type(attempt) is not int or attempt < 1:
            raise ValueError('invalid_attempt')
        record = {
            'request_id': uuid.uuid4().hex,
            'format_repair_round': repair_round,
            'task_prompt_sha256': task_prompt_sha256 or digest(prompt),
            'preserved_fields': sorted(frozen_values or {}),
            'request_started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'case_id': case_id, 'stage': stage, 'model': model, 'attempt': attempt,
            'prompt_sha256': digest(prompt), 'prompt_chars': len(prompt),
            'source_sha256': digest(source_text) if source_text is not None else None,
            'source_chars': len(source_text) if source_text is not None else None,
            'source_embedded_complete': bool(source_text) and source_text in prompt if source_text is not None else None,
            'requested_context_tokens': self.policy.context_tokens,
            'requested_maximum_generated_tokens': self.policy.maximum_generated_tokens,
            'effective_context_tokens_verified': None,
            'pre_render_token_count': None,
            'pre_render_token_count_measured': False,
            'truncate': False, 'shift': False,
        }
        if stage in ('extraction', 'end_to_end') and not record['source_embedded_complete']:
            record['status'] = 'failed_source_not_complete'
            self._record(record)
            raise AuditFailure('source_not_complete')
        payload = {
            'model': model, 'prompt': prompt, 'stream': False,
            'truncate': False, 'shift': False,
            'options': {'temperature': self.policy.temperature, 'seed': self.policy.seed,
                        'num_ctx': self.policy.context_tokens, 'num_predict': self.policy.maximum_generated_tokens},
        }
        validation_schema = format_schema if format_schema is not None else (EXTRACTION_SCHEMA if stage == 'extraction' else PREDICTION_SCHEMA)
        record['validation_schema_sha256'] = digest(json.dumps(validation_schema, sort_keys=True, ensure_ascii=False))
        record['generation_schema_enabled'] = False
        record['request_payload_sha256'] = digest(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':')))
        record['status'] = 'submitted'
        self._record(record)
        try:
            response = self.post(self.endpoint, json=payload, timeout=timeout, allow_redirects=False,
                                 proxies={'http': '', 'https': '', 'all': ''})
        except Exception as error:
            record.update(status='transport_failure', error_type=type(error).__name__)
            self._record(record)
            raise AuditFailure('transport_failure', retryable=True) from None
        record['http_status'] = response.status_code
        if response.status_code != 200:
            record['status'] = 'http_failure'
            self._record(record)
            raise AuditFailure('http_failure', retryable=response.status_code in (408, 429, 500, 502, 503, 504), http_status=response.status_code)
        try:
            result = response.json()
            self.last_response = result
            if not isinstance(result, dict):
                raise AuditFailure('invalid_response_object')
            for key in ('prompt_eval_count', 'eval_count'):
                count = result.get(key)
                if type(count) is int and count >= 0 and not (key == 'prompt_eval_count' and count == 0):
                    record[key] = count
            if any(key not in record for key in ('prompt_eval_count', 'eval_count')):
                raise AuditFailure('missing_token_metrics')
            record['done_reason'] = result.get('done_reason')
            record['combined_returned_token_count'] = record['prompt_eval_count'] + record['eval_count']
            if result.get('done') is not True or result.get('done_reason') != 'stop':
                raise AuditFailure('generation_not_normal_stop')
            raw = result.get('response')
            if not isinstance(raw, str):
                raise AuditFailure('missing_response_text')
            record['response_sha256'] = digest(raw)
            value = parse_output(raw)
            (validate_extraction if stage == 'extraction' else validate_prediction)(value)
            if any(value.get(field) != original for field, original in (frozen_values or {}).items()):
                raise AuditFailure('repair_changed_valid_field')
        except (AuditFailure, ValueError, TypeError) as error:
            code = str(error) if isinstance(error, AuditFailure) else 'invalid_response_json'
            record.update(status='invalid_or_incomplete_response', failure_code=code)
            self._record(record)
            raise AuditFailure(code) from None
        record['status'] = 'validated_response'
        self._record(record)
        return result


MAX_FORMAT_REPAIRS = 1


FORMAT_FAILURES = {
    'invalid_output_json', 'invalid_output_object', 'invalid_response_object',
    'invalid_prediction_fields', 'invalid_is_spc', 'invalid_spc_type',
    'inconsistent_spc_flag_and_type', 'invalid_evidence_grade', 'invalid_reason_type',
    'missing_response_text', 'invalid_extraction_fields', 'invalid_extraction_event',
}


CASE_FAILURES = FORMAT_FAILURES | {
    'invalid_response_json',
    'transport_failure', 'http_failure', 'missing_token_metrics',
    'generation_not_normal_stop', 'source_not_complete', 'missing_case_source_text',
    'repair_changed_valid_field', 'format_repair_failed',
}


def frozen_prediction_fields(raw):
    """Preserve valid structured clinical decisions, without consulting human labels."""
    try:
        value = parse_output(raw)
    except AuditFailure:
        return {}
    frozen = {}
    if type(value.get('is_spc')) is bool:
        frozen['is_spc'] = value['is_spc']
    if type(value.get('SPC_type')) is int and value['SPC_type'] in (0, 1, 2, 3):
        frozen['SPC_type'] = value['SPC_type']
    if 'is_spc' in frozen and 'SPC_type' in frozen and frozen['is_spc'] != (frozen['SPC_type'] != 0):
        frozen.pop('is_spc')
        frozen.pop('SPC_type')
    if value.get('Evidence_level') in ('A', 'B', 'C'):
        frozen['Evidence_level'] = value['Evidence_level']
    return frozen


def repair_schema(frozen):
    schema = copy.deepcopy(PREDICTION_SCHEMA)
    for field, value in frozen.items():
        schema['properties'][field]['enum'] = [value]
    return schema


def repair_prompt(original, failure_code, frozen=None):
    return original + """

================================ OUTPUT FORMAT REPAIR ================================
The preceding response failed output validation (""" + failure_code + """).
Return one complete JSON object in the original task format, using the original
clinical definitions and evidence above. Do not invent evidence or select a
category merely to satisfy validation. Preserve these previously valid structured
clinical decision fields exactly. Provide any missing or invalid fields and a
reason consistent with the evidence and these fixed decisions; its wording may
be restated:
""" + json.dumps(frozen or {}, ensure_ascii=False, sort_keys=True)


def _append_json(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
    with os.fdopen(fd, 'a', encoding='utf-8') as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


_CASE = ContextVar('spc_audit_case', default=None)


AUDIT_POLICY_VERSION = 'passive_audit_H1_ollama04016_20261115_v1'


def begin_audit_case(case_id, source_text):
    if not isinstance(source_text, str) or not source_text:
        raise AuditFailure('missing_case_source_text')
    _CASE.set({'case_id': str(case_id), 'source_text': source_text})


def _local_endpoint(endpoint):
    p = urlparse(endpoint)
    if p.scheme != 'http' or p.hostname not in ('localhost', '127.0.0.1', '::1') or p.path != '/api/generate' or p.username or p.password:
        raise AuditFailure('endpoint_must_be_local_ollama')
    return endpoint


def audited_call_llm(*, model, prompt, stage, output_path, api_url, max_attempts, timeout):
    
    
    
    case = _CASE.get()
    if case is None:
        raise AuditFailure("missing_case_audit_context")
    require_case_source(case['source_text'])
    _local_endpoint(api_url)
    audit = LocalRequestAudit(Path(str(output_path) + ".request_audit.jsonl"), endpoint=api_url,
                             policy=RuntimePolicy(context_tokens=NUM_CTX, maximum_generated_tokens=NUM_PREDICT))
    current_prompt, frozen, schema = prompt, {}, None
    request_number = 0
    for repair_round in range(MAX_FORMAT_REPAIRS + 1):
        for transport_attempt in range(1, max_attempts + 1):
            request_number += 1
            try:
                response = audit.generate(case_id=case["case_id"], stage=stage, model=model,
                    prompt=current_prompt, attempt=request_number,
                    source_text=case["source_text"] if stage in ("extraction", "end_to_end") else None,
                    timeout=timeout, format_schema=schema, frozen_values=frozen,
                    repair_round=repair_round, task_prompt_sha256=digest(prompt))
                record_llm_metadata(response, output_path=output_path, model=model)
                return response["response"]
            except AuditFailure as error:
                payload = audit.last_response if isinstance(audit.last_response, dict) else {}
                save_failed_output(payload.get("response"), where=stage + " format_round=" + str(repair_round),
                                   output_path=output_path, error=str(error))
                if error.retryable and transport_attempt < max_attempts:
                    time.sleep(3)
                    continue
                if str(error) in FORMAT_FAILURES and repair_round < MAX_FORMAT_REPAIRS:
                    if stage != "extraction":
                        frozen = frozen_prediction_fields(payload.get("response") or "")
                        schema = repair_schema(frozen)
                    current_prompt = repair_prompt(prompt, str(error), frozen)
                    audit._record({"status": "format_repair_scheduled", "case_id": case["case_id"],
                                   "stage": stage, "format_repair_round": repair_round + 1,
                                   "failure_code": str(error), "task_prompt_sha256": digest(prompt),
                                   "preserved_fields": sorted(frozen)})
                    break
                raise AuditFailure(str(error), retryable=False, http_status=error.http_status) from None
    raise AuditFailure("format_repair_failed")


def collect_audit_provenance(script_path, models, ollama_version, endpoint):
    """Collect nonclinical runtime provenance; this does not launch inference."""
    
    _local_endpoint(endpoint)
    if models and ollama_version != '0.40.16':
        raise AuditFailure('ollama_version_requires_revalidation')
    import requests
    model_templates = {}
    base = endpoint.rsplit('/api/generate', 1)[0]
    for model in models:
        response = requests.post(base + '/api/show', json={'model': model}, timeout=15, allow_redirects=False)
        if response.status_code != 200:
            raise AuditFailure('model_provenance_unavailable')
        data = response.json()
        if data.get('remote_host') or data.get('remote_model'):
            raise AuditFailure('remote_model_not_allowed')
        details = {}
        for key in ('template', 'system', 'parameters'):
            value = data.get(key, '')
            if not isinstance(value, str):
                raise AuditFailure('invalid_model_provenance')
            details[key + '_sha256'] = hashlib.sha256(value.encode()).hexdigest()
        details['renderer'] = data.get('renderer')
        details['parser'] = data.get('parser')
        details['template_source'] = data.get('template_source')
        details['format'] = data.get('details', {}).get('format')
        details['quantization_level'] = data.get('details', {}).get('quantization_level')
        details['model_context_metadata'] = {k: v for k, v in data.get('model_info', {}).items() if k.endswith('.context_length') and isinstance(v, (int, float))}
        model_templates[model] = details
    root = Path(script_path).resolve().parent
    dependencies = {}
    for package in ('pandas', 'requests', 'tqdm'):
        try:
            dependencies[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            dependencies[package] = 'not_installed'
    schema = json.dumps({'prediction': PREDICTION_SCHEMA, 'extraction': EXTRACTION_SCHEMA}, sort_keys=True)
    return {
        'policy_version': AUDIT_POLICY_VERSION,
        'truncate': False, 'shift': False,
        'context_requested': NUM_CTX, 'generation_limit_requested': NUM_PREDICT,
        'pre_render_token_count_measured': False,
        'effective_context_tokens_measured': False,
        'local_validation_schema_sha256': hashlib.sha256(schema.encode()).hexdigest(),
        'generation_schema_enabled': False,
        'runtime_source_sha256': {p.name: sha256_file(p) for p in {Path(script_path).resolve(), Path(__file__).resolve()}},
        'model_templates': model_templates,
        'dependencies': dependencies,
        'retry_policy': 'up to existing MAX_RETRIES for transient transport failures; at most one output-format repair; preserve valid initial prediction fields; no semantic or gold-label retries',
        'terminal_failure_policy': 'record terminal case failure and continue later cases; retain valid-only predictions and separate outcome/coverage logs; do not impute labels; report nonzero exit when failures remain',
        'readiness': 'H1-only evaluation freeze; Ollama 0.40.16 local API compatibility validated separately; no clinical prompt changes',
    }


def read_jsonlines(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def request_costs(events):
    submitted = {e['request_id']: e for e in events if e['status'] == 'submitted'}
    endings = {e['request_id']: e for e in events if e.get('request_id') in submitted and e['status'] != 'submitted'}
    known = [e for e in endings.values() if type(e.get('prompt_eval_count')) is int and type(e.get('eval_count')) is int]
    known_inputs = [e['prompt_eval_count'] for e in endings.values() if type(e.get('prompt_eval_count')) is int]
    known_outputs = [e['eval_count'] for e in endings.values() if type(e.get('eval_count')) is int]
    complete = len(known) == len(submitted)
    inputs, outputs = sum(known_inputs), sum(known_outputs)
    elapsed = 0.0
    for rid, e in endings.items():
        elapsed += max(0.0, (datetime.datetime.fromisoformat(e['time_utc']) - datetime.datetime.fromisoformat(submitted[rid]['time_utc'])).total_seconds())
    return {'llm_call_count': len(submitted), 'llm_response_count': sum(e.get('http_status') == 200 for e in endings.values()),
            'format_repair_count': sum(e['status'] == 'format_repair_scheduled' for e in events),
            'transport_failure_attempts': sum(e['status'] in ('transport_failure', 'http_failure') for e in endings.values()),
            'input_tokens': inputs if len(known_inputs) == len(submitted) else None,
            'output_tokens': outputs if len(known_outputs) == len(submitted) else None,
            'total_tokens': inputs + outputs if complete else None, 'known_input_tokens': inputs,
            'known_output_tokens': outputs, 'token_counts_complete': complete,
            'requests_without_complete_token_counts': len(submitted) - len(known),
            'requests_without_terminal_record': len(submitted) - len(endings),
            'llm_elapsed_sec': round(elapsed, 6)}


def case_costs(events):
    result = request_costs(events)
    stages = sorted({e['stage'] for e in events if e['status'] == 'submitted'})
    result['stage_costs'] = {stage: request_costs([e for e in events if e.get('stage') == stage]) for stage in stages}
    return result


def require_case_source(source_text):
    if not isinstance(source_text, str) or not source_text.strip():
        raise AuditFailure('missing_case_source_text')


def audit_case_details(**values):
    """Attach nonclinical processing counters; no diagnosis is inferred here."""
    case = _CASE.get()
    if case is None:
        raise AuditFailure('missing_case_audit_context')
    allowed = {'reasoning_rounds', 'revision_rounds', 'rule_check_rounds',
               'program_corrections', 'advisory_checks_remaining', 'stop_reason',
               'all_program_checks_cleared', 'advisory_dispositions_complete', 'reasoning_mode'}
    if not set(values) <= allowed:
        raise ValueError('unapproved_case_metric')
    case.setdefault('details', {}).update(values)


def audit_case_costs(output_path):
    case = _CASE.get()
    if case is None:
        raise AuditFailure('missing_case_audit_context')
    events = [e for e in read_jsonlines(str(output_path) + '.request_audit.jsonl') if e.get('case_id') == case['case_id']]
    costs = case_costs(events)
    return {**{k: v for k, v in costs.items() if k != 'stage_costs'},
            'stage_costs_json': json.dumps(costs['stage_costs'], ensure_ascii=False)}


@contextmanager
def audited_case(case_id, source_text, *, output_path):
    started = time.monotonic()
    record = {'case_id': str(case_id), 'case_attempt_id': uuid.uuid4().hex,
              'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}
    try:
        # A context manager cannot suppress an error before its first yield.
        # Validate inside the case body / request hook, so a missing record is
        # recorded as one failed case and later cases still execute.
        _CASE.set({'case_id': str(case_id), 'source_text': source_text})
        yield
    except CasePredictionValidationError:
        record.update(status='failed', failure_code='postprocess_prediction_invalid')
    except AuditFailure as error:
        if str(error) not in CASE_FAILURES:
            record.update(status='fatal', failure_code='configuration_or_unclassified_audit_failure')
            raise
        record.update(status='failed', failure_code=str(error))
    except Exception as error:
        record.update(status='fatal', failure_type=type(error).__name__)
        raise
    else:
        record['status'] = 'valid'
    finally:
        case = _CASE.get()
        if case is not None and case['case_id'] == str(case_id):
            record.update(case.get('details', {}))
        record['elapsed_seconds'] = round(time.monotonic() - started, 6)
        events = [e for e in read_jsonlines(str(output_path) + '.request_audit.jsonl') if e.get('case_id') == str(case_id)]
        record.update(case_costs(events))
        _append_json(str(output_path) + '.case_metrics.jsonl', record)
        _append_json(str(output_path) + '.case_outcomes.jsonl', record)
        _CASE.set(None)


def terminal_case_ids(output_path):
    """Resume only a matching, settled run; never retry terminal failures silently."""
    records = read_jsonlines(str(output_path) + '.case_outcomes.jsonl')
    latest = {r['case_id']: r for r in records}
    if any(r['status'] == 'fatal' for r in latest.values()):
        raise RuntimeError('fatal_case_requires_review_and_new_run_id')
    events = read_jsonlines(str(output_path) + '.request_audit.jsonl')
    if {e['case_id'] for e in events} - set(latest):
        raise RuntimeError('interrupted_case_requires_new_run_id')
    output = Path(output_path)
    rows = []
    if output.exists():
        with output.open(encoding='utf-8-sig', newline='') as handle:
            rows = list(csv.DictReader(handle))
    saved = [r['patient_id'] for r in rows]
    if len(saved) != len(set(saved)) or set(saved) != {k for k, r in latest.items() if r['status'] == 'valid'}:
        raise RuntimeError('prediction_ledger_mismatch')
    return {k for k, r in latest.items() if r['status'] in ('valid', 'failed')}


def write_run_summary(output_path, expected_ids):
    expected = set(expected_ids)
    if len(expected) != len(expected_ids):
        raise RuntimeError('duplicate_expected_case_ids')
    path = Path(output_path)
    rows = []
    if path.exists():
        with path.open(encoding='utf-8-sig', newline='') as handle:
            rows = list(csv.DictReader(handle))
    valid_ids = [r['patient_id'] for r in rows]
    if len(valid_ids) != len(set(valid_ids)) or not set(valid_ids) <= expected:
        raise RuntimeError('unexpected_or_duplicate_prediction_ids')
    for row in rows:
        flag = row['is_spc'].lower()
        if flag not in ('true', 'false') or row['SPC_type'] not in ('0', '1', '2', '3') or row['Evidence_level'] not in ('A', 'B', 'C'):
            raise RuntimeError('invalid_saved_prediction')
        if (flag == 'true') != (row['SPC_type'] != '0'):
            raise RuntimeError('inconsistent_saved_prediction')
    outcomes = read_jsonlines(str(output_path) + '.case_outcomes.jsonl')
    if any(r['case_id'] not in expected for r in outcomes):
        raise RuntimeError('unexpected_outcome_case_id')
    latest = {r['case_id']: r for r in outcomes}
    if {k for k, r in latest.items() if r['status'] == 'valid'} != set(valid_ids):
        raise RuntimeError('prediction_ledger_mismatch')
    counts = collections.Counter(r['status'] for r in latest.values())
    events = read_jsonlines(str(output_path) + '.request_audit.jsonl')
    if any(e.get('case_id') not in expected for e in events):
        raise RuntimeError('unexpected_audit_case_id')
    summary = {'expected': len(expected), 'processed': len(latest), 'valid': len(valid_ids),
               'failed': counts['failed'], 'fatal': counts['fatal'], 'unprocessed': len(expected - set(latest)),
               'prediction_coverage': len(valid_ids) / len(expected) if expected else None,
               'status': 'complete' if len(valid_ids) == len(expected) else 'processed_with_failures' if set(latest) == expected else 'incomplete',
               'failure_does_not_mean_non_spc': True, 'case_identifiers_or_text_in_summary': False,
               'costs_include_failed_cases': True,
               'time_sec_total': round(sum(r['elapsed_seconds'] for r in latest.values()), 6),
               **case_costs(events)}
    for name in ('reasoning_rounds', 'revision_rounds', 'rule_check_rounds', 'program_corrections'):
        if any(name in r for r in latest.values()):
            summary[name + '_total'] = sum(r.get(name, 0) for r in latest.values())
    summary['mean_time_sec_per_processed_case'] = summary['time_sec_total'] / len(latest) if latest else None
    summary['mean_model_calls_per_processed_case'] = summary['llm_call_count'] / len(latest) if latest else None
    summary['program_flags_remaining_cases'] = sum(r.get('advisory_checks_remaining', 0) > 0 for r in latest.values())
    summary['advisory_feedback_not_machine_verified_cases'] = sum(r.get('reasoning_mode') == 'iterative' and r.get('advisory_dispositions_complete') is False for r in latest.values())
    summary['reviewer_model_calls'] = summary['stage_costs'].get('rule_review', {}).get('llm_call_count', 0)
    summary['program_flags_do_not_mean_missing_predictions'] = True
    _atomic_json(str(output_path) + '.run_summary.json', summary)
    return summary
