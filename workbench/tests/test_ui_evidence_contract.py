"""Citation failure must not erase or silently validate a clinical prediction."""
import copy,csv,io,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import app,engine
from preserve_ui_classifications import preserve_run

SOURCE='【2024-01-01】\n食管活检：鳞状细胞癌。'
FINAL=dict(is_spc=False,SPC_type=0,Evidence_level='A',reason='Synthetic classification only.')


class Fake:
    def __init__(self,values):self.values=iter(values);self.calls=[]
    def generate(self,model,prompt,stage,source_chars=0,schema=None):
        self.calls.append(dict(prompt=prompt,schema=schema));return next(self.values)


def config(method='E1_UI'):
    return app.validate_config(dict(method=method,model='test:local'))


def case():return dict(patient_id='SYNTHETIC',timeline_text=SOURCE,original_chars=len(SOURCE),source_sha256=engine.sha(SOURCE))


class EvidenceContractTests(unittest.TestCase):
    def test_full_source_review_clues_are_identical_across_methods(self):
        with tempfile.TemporaryDirectory() as directory:
            work = app.Workbench(directory)
            text = SOURCE+'\n食管活检见高级别上皮内瘤变。\n既往前列腺癌病史，复查未见复发。'
            document = dict(case(), timeline_text=text, source_sha256=engine.sha(text))
            evidence = engine.source_catalog(text)[0]
            expected = None
            for i, method in enumerate(engine.METHODS):
                with self.subTest(method=method['id']):
                    run = dict(id=f'archived-{i}', config=config(method['id']), method=method, cases=[document])
                    work.runs[run['id']] = run
                    original = dict(final=FINAL, evidence=[evidence] if i%2 else [], status='success',
                                    evidence_status='verified' if i%2 else 'missing')
                    path = work.case_path(run['id'], 0)
                    app.atomic(path, original)
                    result = work.case_result(run['id'], 0)
                    clues = result['source_review_clues']
                    self.assertEqual({c['cue'] for c in clues}, {'history','boundary_lesion','tumor_diagnosis'})
                    if expected is None:
                        expected = clues
                    self.assertEqual(clues, expected)
                    self.assertEqual(result['final'], original['final'])
                    self.assertEqual(result['evidence'], original['evidence'])
                    self.assertEqual(result['evidence_status'], original['evidence_status'])
                    self.assertEqual(json.loads(path.read_text()), original)
                    self.assertNotIn('source_review_clues', work.state(run)['rows'][0])
                    row = next(csv.DictReader(io.StringIO(app.export_csv(work, run).decode('utf-8-sig'))))
                    self.assertEqual(json.loads(row['source_review_clues']), expected)
                    self.assertEqual(json.loads(row['evidence']), original['evidence'])

    def test_manual_review_controls_final_export_and_optionally_adds_experience(self):
        with tempfile.TemporaryDirectory() as directory:
            work = app.Workbench(directory)
            test_case = dict(case(), timeline_text='🩺'+SOURCE)
            test_case['source_sha256'] = engine.sha(test_case['timeline_text'])
            run = dict(id='synthetic', config=config(), method=engine.METHOD_MAP['E1_UI'], cases=[test_case])
            work.runs[run['id']] = run
            raw = dict(FINAL, reason='The patient meets the criteria for SPC.')
            path = work.case_path(run['id'], 0)
            app.atomic(path, dict(final=raw, classification_status='valid', status='evidence_incomplete'))
            before = path.read_bytes()
            text = '食管活检'
            start = test_case['timeline_text'].index(text)
            marks = [dict(start=start, end=start+len(text), quote=text, purpose='diagnosis')]
            review = dict(is_spc=True, SPC_type=3, Evidence_level=None, reason='人工核对后判为SPC。',
                          marks=marks, publish=True, keywords=['食管活检'], lesson='分别核对两处证据。')
            with self.assertRaises(engine.RunError):
                work.submit_review(run['id'], 0, dict(review, marks=[dict(marks[0], start=start-1)]))
            result = work.submit_review(run['id'], 0, review)['result']
            self.assertTrue(result['final']['is_spc'])
            self.assertEqual(result['model_final'], raw)
            self.assertEqual(result['human_review']['spans'][0]['quote'], text)
            self.assertEqual(work.state(run)['human_reviewed'], 1)
            row = next(csv.DictReader(io.StringIO(app.export_csv(work, run).decode('utf-8-sig'))))
            self.assertEqual((row['is_spc'], row['model_is_spc'], row['conclusion_source']), ('True','False','human'))
            cfg = app.validate_config(dict(method='E1_UI', model='test:local', use_builtin_experience=True), work.reviewed_cards())
            self.assertIn(result['human_review']['experience_card'], cfg['experience_cards'])
            with self.assertRaises(engine.RunError):
                work.submit_review(run['id'], 0, review)
            revised = work.submit_review(run['id'], 0, dict(review, revision=1, publish=False))['result']
            self.assertEqual(len(revised['human_review_history']), 2)
            self.assertEqual(work.reviewed_cards(), [])
            self.assertEqual(path.read_bytes(), before)

    def test_contradictions_within_reason_remain_flagged(self):
        with tempfile.TemporaryDirectory() as directory:
            work = app.Workbench(directory)
            run = dict(id='synthetic', config=config(), method=engine.METHOD_MAP['E1_UI'], cases=[case()])
            final = dict(FINAL, reason='符合SPC的定义。结论为非SPC。')
            path = work.case_path(run['id'], 0)
            app.atomic(path, dict(final=final, classification_status='valid', status='evidence_incomplete'))
            before = path.read_bytes()
            result = work.case_result(run['id'], 0)
            self.assertEqual(result['model_final'], final)
            self.assertNotIn('final', result)
            self.assertTrue(result['review_required'])
            self.assertEqual(work.state(run)['classification_conflicts'], 1)
            row = next(csv.DictReader(io.StringIO(app.export_csv(work, run).decode('utf-8-sig'))))
            self.assertEqual((row['is_spc'], row['Evidence_level'], row['status']), ('', '', 'classification_conflict'))
            self.assertEqual(path.read_bytes(), before)

    def test_uncertain_or_negated_reason_does_not_quarantine_matching_negative(self):
        for reason in ('可能符合SPC的定义。','目前不符合SPC的定义。','不符合SPC的定义。',
                       'It may be a synchronous SPC (type 2).',
                       'No evidence that this is a synchronous SPC (type 2).'):
            result = dict(final=dict(FINAL, reason=reason), classification_status='valid')
            self.assertEqual(app.review_ui_result(result), result)

    def test_english_explicit_spc_and_timing_conflicts_preserve_model_output(self):
        reason = 'Documented lesions were reviewed. Therefore, it is a synchronous SPC (type 2).'
        for kind in (0, 1, 2, 3):
            final = dict(FINAL, reason=reason, is_spc=kind!=0, SPC_type=kind)
            result = dict(final=final, classification_status='valid')
            reviewed = app.review_ui_result(result)
            if kind == 2:
                self.assertEqual(reviewed, result)
            else:
                self.assertEqual(reviewed['classification_status'], 'aligned_to_model_reason')
                self.assertEqual(reviewed['model_final'], final)
                self.assertEqual(reviewed['conclusion_source'], 'model_reason')
                self.assertTrue(reviewed['final']['is_spc'])
                self.assertEqual(reviewed['final']['SPC_type'], 2)

    def test_explicit_conclusion_does_not_invent_timing(self):
        for reason, kind in [('结论为SPC。', 3), ('结论为同步SPC。', 2), ('结论为异时SPC（类型1）。', 1)]:
            aligned = app.review_ui_result(dict(final=dict(FINAL, reason=reason), classification_status='valid'))
            self.assertEqual(aligned['final']['SPC_type'], kind)
            self.assertTrue(aligned['final']['is_spc'])
        positive = dict(FINAL, reason='结论为非SPC。', is_spc=True, SPC_type=2)
        aligned = app.review_ui_result(dict(final=positive, classification_status='valid'))
        self.assertEqual(aligned['final']['SPC_type'], 0)
        self.assertFalse(aligned['final']['is_spc'])

    def test_one_unified_six_field_contract_replaces_four_field_example(self):
        prompt=engine.reference_prompt(engine.e1_prompts.build_prompt(SOURCE),engine.source_catalog(SOURCE))
        self.assertNotIn('"is_spc": true/false',prompt)
        self.assertEqual(prompt.count('All SIX fields'),1)
        self.assertEqual(prompt.count('================================ OUTPUT'),1)
        self.assertIn(SOURCE,prompt)
        self.assertIn('Never invent a citation',prompt)
        for method in ['E1_UI','H1_UI']:self.assertEqual(engine.METHOD_MAP[method]['version'],'ui-3')

    def test_schema_requires_all_fields_and_limits_references_to_real_ids(self):
        catalog=engine.source_catalog(SOURCE);schema=engine.reference_schema(catalog)
        self.assertEqual(set(schema['required']),{'SPC_type','Evidence_level','reason','review_required','uncertainty_summary','evidence'})
        ref=schema['properties']['evidence']['items']
        self.assertEqual(ref['properties']['source_id']['enum'],[c['source_id'] for c in catalog])
        self.assertFalse(ref['additionalProperties']);self.assertFalse(schema['additionalProperties'])

    def test_ui_derives_spc_from_single_type_including_unknown_timing(self):
        for kind in (0, 1, 2, 3):
            wire = dict(SPC_type=kind, Evidence_level='B', reason='Synthetic')
            result = engine.process_case(case(), config(), Fake([wire]))
            self.assertIs(result['final']['is_spc'], kind != 0)
            self.assertEqual(result['final']['SPC_type'], kind)
        with self.assertRaises(engine.RunError):
            engine.decode_reference_decision(dict(is_spc=True, SPC_type=0, Evidence_level='B', reason='Synthetic'))

    def test_prior_prostate_history_and_non_spc_boundary_finding_locate_original_text(self):
        text = SOURCE+'\n因患者既往前列腺癌病史，安排复查，未见前列腺癌复发。\n食管活检高级别上皮内瘤变。\n否认前列腺癌病史。'
        wire = dict(SPC_type=0, Evidence_level='B', reason='Only current esophageal findings discussed.')
        fake = Fake([wire])
        result = engine.process_case(dict(case(), timeline_text=text), config(), fake)
        self.assertTrue(result['history_evidence_omitted'])
        self.assertTrue(result['review_required'])
        self.assertEqual(result['evidence_status'], 'missing')
        self.assertEqual(result['evidence'], [])
        self.assertTrue(any(span['cue']=='tumor_diagnosis' for span in result['candidate_evidence']))
        spans = [span for span in result['candidate_evidence'] if span['cue']!='tumor_diagnosis']
        self.assertEqual([span['cue'] for span in spans], ['history', 'boundary_lesion'])
        self.assertIn('未见前列腺癌复发', spans[0]['quote'])
        for span in spans:
            self.assertEqual(text[span['start']:span['end']], span['quote'])
            self.assertIn(span['source_id'], fake.calls[0]['prompt'].split('SOURCE REFERENCES:')[0])
        cited = dict(wire, evidence=[dict(source_id=span['source_id'], purpose='assessment') for span in spans],
                     review_required=False, uncertainty_summary='')
        checked = engine.assess_ui_evidence(engine.decode_reference_decision(cited), engine.source_catalog(text))
        self.assertFalse(checked.get('history_evidence_omitted'))
        self.assertEqual(checked['evidence_status'], 'verified')
        self.assertEqual(checked['candidate_evidence'], [])

    def test_missing_citations_preserve_original_classification_without_highlights(self):
        fake=Fake([copy.deepcopy(FINAL)])
        result=engine.process_case(case(),config(),fake)
        self.assertEqual(result['final'],FINAL)
        self.assertEqual(result['classification_status'],'valid');self.assertEqual(result['evidence_status'],'missing')
        self.assertTrue(result['review_required']);self.assertIsNone(result['model_review_required'])
        self.assertEqual(result['evidence'],[]);self.assertIn('evidence',fake.calls[0]['schema']['required'])

    def test_h1_schema_and_sources_remain_limited_to_extraction(self):
        source=SOURCE+'\n未提取的其他病史UNEXTRACTED_SECRET'
        extracted={'tumors':[dict(site='食管',histology='鳞状细胞癌',date='',evidence='食管活检：鳞状细胞癌。')]}
        final=dict(FINAL,review_required=False,uncertainty_summary='',evidence=[dict(source_id='E00001',purpose='diagnosis')])
        fake=Fake([extracted,final]);result=engine.process_case(dict(case(),timeline_text=source),config('H1_UI'),fake)
        self.assertNotIn('UNEXTRACTED_SECRET',fake.calls[1]['prompt'])
        self.assertEqual(result['evidence_status'],'verified')
        self.assertEqual(fake.calls[1]['schema']['properties']['evidence']['items']['properties']['source_id']['enum'],['E00001'])

    def test_worker_and_export_distinguish_citation_incomplete_from_inference_failure(self):
        class API:
            def request(self,path,payload=None,timeout=None):
                if path=='/api/show':return dict(template='<|im_start|>',model_info={'tokenizer.ggml.model':'gpt2'})
                self.payload=payload
                return dict(done=True,done_reason='stop',prompt_eval_count=100,eval_count=20,response=json.dumps(FINAL))
        with tempfile.TemporaryDirectory() as directory:
            work=app.Workbench(directory);api=API()
            run=dict(id='synthetic',status='running',config=config(),method=engine.METHOD_MAP['E1_UI'],cases=[case()],total=1,pause_requested=False)
            work.runs['synthetic']=run
            with patch.object(app,'Ollama',return_value=api):work.worker('synthetic')
            result=json.loads(work.case_path('synthetic',0).read_text())
            self.assertEqual(result['status'],'evidence_incomplete');self.assertEqual(result['final'],FINAL)
            state=work.state(run)
            self.assertEqual((state['completed'],state['success'],state['failed'],state['evidence_incomplete']),(1,0,0,1))
            row=next(csv.DictReader(io.StringIO(app.export_csv(work,run).decode('utf-8-sig'))))
            self.assertEqual(row['is_spc'],'False');self.assertEqual(row['evidence_status'],'missing')
            self.assertEqual(row['status'],'evidence_incomplete');self.assertIn('evidence',api.payload['format']['required'])
            self.assertTrue(result['stages'][0]['response_schema_sha256'])

    def fixture(self,directory):
        folder=Path(directory)/'runs/original';run=dict(id='original',status='completed',config={'method':'E1_UI'},
            method={'id':'E1_UI','version':'ui-1'},file_name='synthetic.csv',total=1,cases=[case()])
        app.atomic(folder/'run.json',run)
        stage=dict(input_verified=True,output_truncated=False,prompt_sha256=engine.sha(SOURCE),rendered_prompt_sha256='a'*64,capacity_tokens=100)
        app.atomic(folder/'cases/000000.json',dict(status='failure',error='证据定位版未返回证据引用；没有生成可复核结论。',stages=[stage]))
        (folder/'raw').mkdir()
        request=dict(kind='request',prompt=SOURCE,prompt_sha256=engine.sha(SOURCE),rendered_prompt_sha256='a'*64)
        response=dict(kind='response',response=dict(done=True,done_reason='stop',prompt_eval_count=100,response=json.dumps(FINAL)))
        (folder/'raw/000000.jsonl').write_text(json.dumps(request)+'\n'+json.dumps(response)+'\n')
        return folder

    def test_archival_presentation_preserves_decision_but_never_fabricates_refs(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=self.fixture(directory)
            before={str(p.relative_to(folder)):p.read_bytes() for p in folder.rglob('*') if p.is_file()}
            summary=preserve_run(directory,'original')
            self.assertEqual((summary['verified'],summary['incomplete'],summary['inference_calls']),(0,1,0))
            target=Path(directory)/'runs'/summary['run_id']
            result=json.loads((target/'cases/000000.json').read_text());run=json.loads((target/'run.json').read_text())
            self.assertEqual(result['final'],FINAL);self.assertEqual(result['evidence'],[])
            self.assertEqual(result['status'],'evidence_incomplete');self.assertEqual(run['method']['version'],'ui-1')
            self.assertEqual(before,{str(p.relative_to(folder)):p.read_bytes() for p in folder.rglob('*') if p.is_file()})


if __name__=='__main__':unittest.main()
