"""Display-only clinical text clues retain qualifiers and exact source offsets."""
import sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import app,engine


def catalog(text):
    return engine.source_catalog('【2024-01-01】\n'+text)


class SourceReviewCueTests(unittest.TestCase):
    def test_independent_pathology_endoscopy_and_postoperative_CA_are_visible(self):
        texts=['“食管”溃疡型中分化鳞状细胞癌，侵及外膜下层。',
               '会诊病检提示：胃底查见鳞状细胞癌。',
               '外院胃镜提示“食管癌”，来院进一步检查。',
               '食管癌术后，胃印戒细胞CA吻合口支架植入术后。']
        for text in texts:
            with self.subTest(text=text):
                spans=engine.source_review_cues(catalog(text))
                self.assertTrue(spans)
                self.assertTrue(any(s['cue']=='tumor_mention' for s in spans))
                self.assertTrue(all(s['matched'] for s in spans))

    def test_markers_and_nonmalignant_findings_are_not_cancer_clues(self):
        for text in ['CA125升高，CA19-9待复查。','胃CA19-9升高。','胃 CA 125 升高。',
                     '鳞状细胞癌抗原升高。','食管癌相关抗原待复查。','胃食管反流，慢性胃炎。']:
            with self.subTest(text=text):self.assertEqual(engine.source_review_cues(catalog(text)),[])

    def test_negation_suspicion_family_and_spread_remain_explicit(self):
        samples=[('胃镜未见食管癌。','negated'),('活检未见癌细胞。','negated'),('不能排除胃癌。','uncertain'),
                 ('父亲患胃癌。','family'),('食管癌伴淋巴结转移。','metastasis'),
                 ('腹膜结节考虑转移瘤。','metastasis'),('食管癌术后复发可能。','recurrence'),('既往胃癌病史。','history')]
        for text,context in samples:
            with self.subTest(text=text):
                cues=engine.source_review_cues(catalog(text));self.assertTrue(cues)
                self.assertTrue(any(context in c.get('cue_context',[]) for c in cues))
                self.assertTrue(all(c['quote']==text for c in cues))
        uncertain=engine.source_review_cues(catalog('不能排除胃癌。'))
        self.assertNotIn('negated',uncertain[0].get('cue_context',[]))
        family=engine.source_review_cues(catalog('父亲患胃癌病史。'))
        self.assertNotIn('history',family[0].get('cue_context',[]))
        self.assertNotEqual(family[0]['cue'],'history')

    def test_original_unicode_offsets_and_repeated_occurrences_are_preserved(self):
        source='【2024-01-01】\n🙂“食管”鳞状细胞癌。\n【2024-02-01】\n🙂“食管”鳞状细胞癌。'
        cues=engine.source_review_cues(engine.source_catalog(source))
        self.assertEqual(len(cues),2)
        self.assertNotEqual(cues[0]['start'],cues[1]['start'])
        self.assertNotEqual(cues[0]['record_id'],cues[1]['record_id'])
        for c in cues:self.assertEqual(source[c['start']:c['end']],c['quote'])

    def test_boundary_and_hematologic_findings_are_retained_without_upgrading_them(self):
        for text in ['病理提示高级别上皮内瘤变。','确诊慢性淋巴细胞白血病／小淋巴细胞淋巴瘤。']:
            with self.subTest(text=text):
                cues=engine.source_review_cues(catalog(text));self.assertTrue(cues)
                self.assertNotIn('Evidence_level',cues[0]);self.assertNotIn('is_spc',cues[0])

    def test_display_expansion_is_not_used_in_model_prompt_or_legacy_feedback(self):
        refs=catalog('胃镜提示“食管癌”。')
        self.assertEqual(engine.evidence_cues(refs),[])
        self.assertTrue(engine.source_review_cues(refs))
        with patch.object(engine,'source_review_cues',side_effect=AssertionError('Display clues reached inference')):
            prompt=engine.reference_prompt(engine.e1_prompts.build_prompt('胃镜提示“食管癌”。'),refs)
            result=engine.with_review_cues({},engine.evidence_cues(refs),dict(is_spc=False,reason='Synthetic reason'))
        self.assertNotIn('Review these source IDs',prompt)
        self.assertEqual(result['candidate_evidence'],[])

    def test_archived_case_gains_display_clues_without_mutating_files_or_final(self):
        with tempfile.TemporaryDirectory() as directory:
            work=app.Workbench(directory)
            source='【2024-01-01】\n胃印戒细胞CA术后。'
            run=dict(id='synthetic-clue',config=dict(method='E1'),cases=[dict(patient_id='SYNTHETIC',timeline_text=source)])
            work.runs[run['id']]=run
            original=dict(status='success',final=dict(is_spc=False,SPC_type=0,Evidence_level='C',reason='Synthetic original verdict.'))
            path=work.case_path(run['id'],0);app.atomic(path,original);before=path.read_bytes()
            result=work.case_result(run['id'],0)
            self.assertTrue(result['source_review_clues'])
            self.assertEqual(result['final'],original['final']);self.assertEqual(result['status'],'success')
            self.assertEqual(path.read_bytes(),before)
            self.assertNotIn('source_review_clues',work.case_result(run['id'],0,include_source_review_clues=False))
