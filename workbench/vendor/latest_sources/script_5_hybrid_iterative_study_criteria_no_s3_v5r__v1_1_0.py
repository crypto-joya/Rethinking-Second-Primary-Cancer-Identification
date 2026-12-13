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


AUDIT_POLICY_VERSION = 'passive_audit_protocol_alignment_20261110_v1'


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
        'readiness': 'development revision; protocol and development validation must be frozen before evaluation',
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



# New variant: unchanged S4 extraction; first reasoning matches with-STUDY Base, without S3.
API_URL = os.environ.get("SPC_OLLAMA_URL", "http://localhost:11434/api/generate")
MODEL_EXTRACT = "deepseek-r1:32b"
MODEL_REASON = "deepseek-r1:32b"
MODE = 'iterative'
INPUT_FILE = os.environ.get("SPC_INPUT_FILE", "LLM_input_annotated_22.csv")
RUN_DIR = Path(__file__).resolve().parent / "LOCAL_RESULTS_PRIVATE" / os.environ.get("SPC_RUN_ID", "study_criteria_variants_20261111_dev")
OUTPUT_FILE = str(RUN_DIR / 'script_5_hybrid_iterative_study_criteria_no_s3_v5_revised_predictions.csv')
MAX_RETRIES = 3
MAX_ITERATIONS = 3  # prediction rounds including the initial prediction; Iterative only
TIMEOUT = 720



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






# Embedded identically into both new scripts; no runtime helper module.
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


def _save_prediction_csv(path, rows):
    import io
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix='.predictions_', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as handle:
            handle.write(output.getvalue())
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main():
    if not Path(INPUT_FILE).exists():
        raise RuntimeError('input_file_missing')
    with Path(INPUT_FILE).open(encoding='utf-8-sig', newline='') as handle:
        inputs = list(csv.DictReader(handle))
    if not inputs or not {'patient_id', 'timeline_text'} <= set(inputs[0]):
        raise RuntimeError('invalid_input_columns')
    expected = [row['patient_id'] for row in inputs]
    if len(expected) != len(set(expected)):
        raise RuntimeError('duplicate_input_case_ids')
    manifest = prepare_run(INPUT_FILE, OUTPUT_FILE, __file__, [MODEL_EXTRACT, MODEL_REASON])
    protocol = {'version': SC_PROGRAM_VERSION, 'mode': MODE,
                'initial_prompt_sha256': digest(reasoning_prompt([])),
                'extraction_prompt_sha256': digest(extract_prompt('')),
                'checker_is_program_not_llm': True, 'reviewer_model_calls': 0,
                'first_prompt_matches_main_hybrid': False,
                'first_prompt_matches_with_study_base': True,
                'initial_prompt_contains_study_criteria': True,
                'initial_prompt_contains_s3': False,
                'criteria_text_sha256': digest(SC_CRITERIA_TEXT),
                'criteria_basis': 'STUDY CRITERIA with source-anchored priority review',
                'priority_review_ids': ['SC_PRIORITY_HISTORY', 'SC_PRIORITY_JUNCTION', 'SC_PRIORITY_HEMATOLOGIC'],
                'priority_checks_are_advisory_only': True,
                'stable_prediction_requires_priority_dispositions': True,
                'criteria_ids': list(SC_CHECK_DEFINITIONS),
                'maximum_prediction_rounds': 1 if MODE == 'hard' else MAX_ITERATIONS,
                'source_used_for_program_verification': True,
                'full_original_source_added_to_reflection_prompt': False,
                'program_unresolved_policy': 'retain_complete_model_prediction_and_record_flag',
                'clinical_insufficiency_policy': 'source_supported_non_spc_without_confidence_based_regrading',
                'evidence_level_is_spc_confidence': False,
                'doctor_conflict_resolution_in_model': False,
                'runtime_source_sha256': manifest['audit']['runtime_source_sha256']}
    protocol_path = Path(OUTPUT_FILE + '.mechanism_protocol.json')
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise RuntimeError('protocol_changed_use_new_run_id')
    _atomic_json(str(protocol_path), protocol)
    done = terminal_case_ids(OUTPUT_FILE)
    existing = []
    if Path(OUTPUT_FILE).exists():
        with Path(OUTPUT_FILE).open(encoding='utf-8-sig', newline='') as handle:
            existing = list(csv.DictReader(handle))
    for row in inputs:
        pid, source = row['patient_id'], row['timeline_text']
        if pid in done:
            continue
        with audited_case(pid, source, output_path=OUTPUT_FILE):
            require_case_source(source)
            started = time.monotonic()
            def call(prompt, stage):
                return audited_call_llm(model=MODEL_EXTRACT if stage == 'extraction' else MODEL_REASON,
                                        prompt=prompt, stage=stage, output_path=OUTPUT_FILE,
                                        api_url=API_URL, max_attempts=MAX_RETRIES, timeout=TIMEOUT)
            extract_raw = call(extract_prompt(source), 'extraction')
            tumors = parse_output(extract_raw)['tumors']
            final, last_raw, trace = process_reasoning(tumors, source, call)
            validate_prediction(final)
            trace.update(case_id=pid, final_prediction=final)
            _append_json(OUTPUT_FILE + '.reasoning_trace.jsonl', trace)
            audit_case_details(reasoning_rounds=trace['reasoning_rounds'], revision_rounds=trace['revision_rounds'],
                               reasoning_mode=MODE,
                               rule_check_rounds=trace['rule_check_rounds'], program_corrections=trace['program_corrections'],
                               advisory_checks_remaining=len(trace['open_checks']), stop_reason=trace['stop_reason'],
                               all_program_checks_cleared=not trace['program_unresolved'],
                               advisory_dispositions_complete=trace['advisory_dispositions_complete'])
            initial = trace['initial_prediction']
            existing.append({'patient_id': pid, **final, 'extracted_tumors': json.dumps(tumors, ensure_ascii=False),
                             'extract_raw_output': extract_raw, 'raw_output': last_raw,
                             'initial_raw_output': trace['initial_raw_output'],
                             'pre_rule_is_spc': initial['is_spc'], 'pre_rule_SPC_type': initial['SPC_type'],
                             'pre_rule_Evidence_level': initial['Evidence_level'], 'pre_rule_reason': initial['reason'],
                             'agent_rounds': trace['reasoning_rounds'], 'revision_rounds': trace['revision_rounds'],
                             'rule_check_rounds': trace['rule_check_rounds'], 'program_corrections': trace['program_corrections'],
                             'program_unresolved': trace['program_unresolved'],
                             'open_rule_ids': json.dumps([c['rule_id'] for c in trace['open_checks']]),
                             'rule_status': trace['stop_reason'],
                             'advisory_dispositions_complete': trace['advisory_dispositions_complete'],
                             **audit_case_costs(OUTPUT_FILE),
                             'time_sec': round(time.monotonic() - started, 6)})
            _save_prediction_csv(OUTPUT_FILE, existing)
        summary = write_run_summary(OUTPUT_FILE, expected)
        print('Processed {processed}/{expected}; valid {valid}; technical failures {failed}'.format(**summary), flush=True)
    summary = write_run_summary(OUTPUT_FILE, expected)
    return 0 if summary['status'] == 'complete' else 2



if __name__ == "__main__":
    raise SystemExit(main())
