"""Local token-budget observer. Never changes prompts, generation options or labels."""
import datetime, hashlib, json, re, subprocess
from pathlib import Path
import requests
import spc_v5r_safety as S

MODEL='deepseek-r1:32b'
BASE='http://127.0.0.1:11434'
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    p=Path(p);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def get(path):
    r=requests.get(BASE+path,timeout=20,proxies={'http':'','https':'','all':''});r.raise_for_status();return r.json()
def post(path,value,timeout=30,base=BASE):
    r=requests.post(base+path,json=value,timeout=timeout,allow_redirects=False,proxies={'http':'','https':'','all':''});r.raise_for_status();return r.json()

class Native:
    def __init__(self):
        self.refresh()
    def refresh(self):
        loaded=get('/api/ps')['models']
        assert len(loaded)==1 and loaded[0]['name']==MODEL and loaded[0]['context_length']==32768
        rows=subprocess.run(['ps','-axo','pid=,command='],capture_output=True,text=True,check=True).stdout.splitlines()
        ports=[int(re.search(r'--port[= ]+(\d+)',r).group(1)) for r in rows if 'llama-server' in r and re.search(r'--port[= ]+(\d+)',r)]
        assert len(ports)==1,'Require one local tokenizer runner'
        self.base='http://127.0.0.1:'+str(ports[0])
    def measure(self,prompt):
        # Ollama may replace its local runner between calls. Rediscover the
        # port; the pinned loaded model/context checks still apply each time.
        self.refresh()
        rendered=post('/apply-template',{'messages':[{'role':'user','content':prompt}],'add_generation_prompt':True},base=self.base)['prompt']
        assert prompt in rendered,'Task prompt absent from native rendering'
        count=len(post('/tokenize',{'content':rendered,'add_special':True,'parse_special':True},base=self.base)['tokens'])
        return {'task_prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),
                'rendered_prompt_sha256':hashlib.sha256(rendered.encode()).hexdigest(),
                'rendered_input_tokens':count,'maximum_input_plus_output_tokens':count+8192,
                'budget_fits':count+8192<=32768,'task_prompt_complete_in_rendering':True}

def install_observer(native,log):
    original=S.LocalRequestAudit
    class Observed(original):
        def generate(self,**kw):
            measured=native.measure(kw['prompt'])
            entry={**measured,'case_id':kw['case_id'],'stage':kw['stage'],
                   'format_repair_round':kw.get('repair_round',0),'attempt':kw.get('attempt',1),
                   'started_utc':utc(),'source_complete':kw.get('source_text') in kw['prompt'] if kw.get('source_text') else None}
            if not measured['budget_fits']:
                S._append_json(str(log),{**entry,'status':'blocked_context_budget'})
                raise S.AuditFailure('native_context_budget_exceeded')
            self.last_response=None
            mismatch=False
            try:return super().generate(**kw)
            finally:
                response=self.last_response if isinstance(self.last_response,dict) else {}
                actual=response.get('prompt_eval_count')
                entry.update(completed_utc=utc(),returned_prompt_eval_count=actual,
                             input_count_matches_native=actual==measured['rendered_input_tokens'] if type(actual) is int else None,
                             status='response_observed' if response else 'no_response')
                S._append_json(str(log),entry)
                mismatch=type(actual) is int and actual!=measured['rendered_input_tokens']
                if mismatch:raise S.AuditFailure('native_input_count_mismatch')
    S.LocalRequestAudit=Observed

def verify_environment(reference):
    assert get('/api/version')['version']=='0.40.16'
    installed=next(m for m in get('/api/tags')['models'] if m['name']==MODEL)
    assert installed['digest']==S.EXPECTED_MODEL_DIGEST[MODEL]
    data=post('/api/show',{'model':MODEL});old=reference['model_templates'][MODEL]
    assert not data.get('remote_host') and not data.get('remote_model')
    for key in ['template','system','parameters']:assert hashlib.sha256(data.get(key,'').encode()).hexdigest()==old[key+'_sha256']
    for key in ['renderer','parser','template_source']:assert data.get(key)==old[key]
    return {'ollama_version':'0.40.16','model_digest':installed['digest'],
            'model_template_system_parameters_match_E0_E1':True,'remote_model':False}
