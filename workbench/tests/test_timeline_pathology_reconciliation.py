import copy
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipelines import chronology_override as m


def fixture():
    quote='2024.02.25 病理：（食管）鳞状细胞癌，（胃窦）腺癌。'
    ref=dict(record_id='R0001',quote=quote)
    records=[dict(record_id='R0001',text=quote)]
    base=dict(current_status='confirmed_malignancy',tumor_type='primary',type_basis='explicit_documentation',
              Evidence_level='A',merged_into=None,evidence=[ref],diagnosis_date_text='2024-02-25',diagnosis_date_basis='documented_diagnosis_date')
    ledger=m.empty_ledger()
    ledger['tumors']={'Z1':dict(base,site='食管',histology='鳞状细胞癌'), 'Z2':dict(base,site='胃窦',histology='腺癌')}
    ledger['relations']={'Z1|Z2':dict(tumor_a='Z1',tumor_b='Z2',relation='independent_primary',
        basis='explicit_documentation',support=[ref],opposition=[])}
    final=dict(is_spc=False,SPC_type=0,Evidence_level='A',reason='矛盾阴性输出。',index_tumor_id='Z1',
               second_primary_tumor_id='Z2',review_required=False,uncertainty_summary='')
    return final,ledger,records


class PathologyReconciliationTests(unittest.TestCase):
    def test_verified_pair_corrects_fields_and_preserves_original(self):
        f,l,r=fixture();before=copy.deepcopy((f,l,r));out,a=m.reconcile_documented_pathology_pair(f,l,r)
        self.assertEqual((out['is_spc'],out['SPC_type'],out['Evidence_level']),(True,2,'A'))
        self.assertTrue(out['review_required']);self.assertEqual(a['original'],f)
        self.assertEqual((f,l,r),before)

    def test_ambiguous_same_histology_same_site_or_unverified_never_override(self):
        for change in ['same_hist','same_site','no_support','opposition','wrong_source','uncertain','metastasis','missing_id','unsupported_hist']:
            f,l,r=fixture()
            if change=='same_hist':l['tumors']['Z2']['histology']='鳞状细胞癌'
            if change=='same_site':l['tumors']['Z2']['site']='食管'
            if change=='no_support':l['relations']['Z1|Z2']['support']=[]
            if change=='opposition':l['relations']['Z1|Z2']['opposition']=[dict(record_id='R0001',quote='反对')]
            if change=='wrong_source':r[0]['text']='另一句原文'
            if change=='uncertain':l['tumors']['Z2']['current_status']='uncertain'
            if change=='metastasis':l['tumors']['Z2']['tumor_type']='metastasis'
            if change=='missing_id':f['second_primary_tumor_id']=''
            if change=='unsupported_hist':l['tumors']['Z2']['histology']='肿瘤'
            with self.subTest(change=change):
                out,a=m.reconcile_documented_pathology_pair(f,l,r);self.assertEqual(out,f);self.assertIsNone(a)

    def test_unsupported_or_proxy_date_is_unknown_type_not_zero(self):
        for date,basis in [('','unknown'),('2020-01-01','documented_diagnosis_date'),('2024-02-25','document_date_proxy')]:
            f,l,r=fixture();l['tumors']['Z2'].update(diagnosis_date_text=date,diagnosis_date_basis=basis)
            out,a=m.reconcile_documented_pathology_pair(f,l,r)
            self.assertTrue(out['is_spc']);self.assertEqual(out['SPC_type'],3)

    def test_negation_noninvasive_and_metastatic_wording_never_override(self):
        for word in ['未见','原位','考虑','转移']:
            f,l,r=fixture();text=r[0]['text'].replace('腺癌',word+'腺癌');r[0]['text']=text
            # Update all references to remain verbatim but explicitly unsuitable.
            for t in l['tumors'].values():t['evidence']=[dict(record_id='R0001',quote=text)]
            l['relations']['Z1|Z2']['support']=[dict(record_id='R0001',quote=text)]
            self.assertIsNone(m.reconcile_documented_pathology_pair(f,l,r)[1])
