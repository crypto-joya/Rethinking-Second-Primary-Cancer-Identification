# Upstream synthetic regression suite; import routed to the bundled version.
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import copy
import unittest
from pipelines import single as m


class ZIdentifierTests(unittest.TestCase):
    def test_prompt_preserves_tnm_source_and_uses_z_namespace(self):
        source = '【2024-01-01】\n食管癌分期Ta2 N0M0，另记cT2N0M0。'
        prompt = m.patient_prompt(source)
        self.assertIn('Use Z1, Z2, Z3', prompt)
        self.assertIn('index_tumor_id="Z0"', prompt)
        self.assertIn('Ta2 N0M0', prompt)
        self.assertIn('cT2N0M0', prompt)
        self.assertNotIn('cZ2N0M0', prompt)

    def test_normalization_changes_only_id_metadata(self):
        value = dict(events=[dict(tumor_id='Z001', change_summary='分期T2N0M0')],
            tumors=[dict(tumor_id='Z001', merged_into='Z001', evidence=['原文Ta2 N0M0'])],
            relations=[], final=dict(index_tumor_id='Z001', second_primary_tumor_id='', is_spc=False))
        out = m.normalize_ids(value)
        self.assertEqual(out['tumors'][0]['tumor_id'], 'Z1')
        self.assertEqual(out['tumors'][0]['merged_into'], '')
        self.assertEqual(out['tumors'][0]['evidence'], value['tumors'][0]['evidence'])
        self.assertEqual(out['events'][0]['change_summary'], '分期T2N0M0')
        self.assertEqual(value['tumors'][0]['tumor_id'], 'Z001')

    def test_alias_display_uses_exact_membership(self):
        value = dict(tumors=[dict(tumor_id='Z1', merged_into=''), dict(tumor_id='Z2', merged_into='Z1'),
            dict(tumor_id='Z10', merged_into='')], relations=[])
        groups = m.display_groups(value)
        self.assertEqual(groups['Z1'], 'Z1/Z2')
        self.assertEqual(groups['Z10'], 'Z10')

    def test_empty_index_maps_to_z0_and_is_accepted(self):
        value = m.normalize_ids(dict(events=[], tumors=[], relations=[], final=dict(is_spc=False,
            SPC_type=0, Evidence_level='C', reason='未确立索引肿瘤', index_tumor_id='',
            second_primary_tumor_id='', review_required=True, uncertainty_summary='待核实')))
        self.assertEqual(value['final']['index_tumor_id'], 'Z0')
        m.validate_response(value, [], {})

    def test_schema_constrains_z_in_all_tables(self):
        records, catalog = m.whole_catalog('【2024-01-01】\n食管癌。')
        props = m.schema(catalog, records)['properties']
        for table in ['events', 'tumors']:
            self.assertEqual(props[table]['items']['properties']['tumor_id']['pattern'], '^Z[1-9][0-9]*$')
        self.assertIn('^Z', props['final']['properties']['index_tumor_id']['pattern'])


if __name__ == '__main__':
    unittest.main()
