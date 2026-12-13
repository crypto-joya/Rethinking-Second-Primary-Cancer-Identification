"""Bulk imports persist atomically and preserve prior cards and batch snapshots."""
import copy,json,tempfile,unittest
from unittest.mock import patch
from test_case_library_management import CARD,app,engine,seed_run,workbench

NEW_CARD=dict(id='IMPORTED-E1',source_case='SYNTHETIC-NEW',keywords=['前列腺'],
              case_summary='虚构导入案例。',lesson='核查既往诊断。')


class CaseLibraryImportTests(unittest.TestCase):
    def test_import_survives_restart_and_is_available_only_to_future_snapshots(self):
        with tempfile.TemporaryDirectory() as directory:
            work=workbench(directory);run=seed_run(work)
            old=app.validate_config(dict(method='E1',model='test:local',use_builtin_experience=True),
                                    library_cards=work.library.cards())
            run['config']=copy.deepcopy(old);work.save(run)
            folder=work.run_folder(run['id'])
            before={str(p.relative_to(folder)):p.read_bytes() for p in folder.rglob('*') if p.is_file()}
            view=work.case_library_view()
            imported=work.manage_case('import',dict(revision=view['revision'],cards=[NEW_CARD]))
            self.assertEqual(imported['import_summary'],dict(added=1,restored=0,unchanged=0,conflicts=[]))
            entry=next(e for e in imported['entries'] if e['card']['id']==NEW_CARD['id'])
            self.assertEqual(entry['origin'],'import');self.assertEqual(entry['card'],NEW_CARD)
            restarted=workbench(directory)
            self.assertIn(NEW_CARD,restarted.library.cards())
            fresh=app.validate_config(dict(method='E1',model='test:local',use_builtin_experience=True),
                                      library_cards=restarted.library.cards())
            self.assertNotEqual(old['experience_sha256'],fresh['experience_sha256'])
            self.assertEqual(run['config'],old)
            self.assertEqual(before,{str(p.relative_to(folder)):p.read_bytes() for p in folder.rglob('*') if p.is_file()})

    def test_reimport_is_idempotent_and_conflicting_ids_do_not_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            work=workbench(directory);view=work.case_library_view()
            before=work.library.path.read_bytes()
            same=work.manage_case('import',dict(revision=view['revision'],cards=[CARD]))
            self.assertEqual(same['import_summary']['unchanged'],1)
            self.assertEqual(same['revision'],view['revision'])
            conflict=work.manage_case('import',dict(revision=view['revision'],cards=[dict(CARD,lesson='不能静默覆盖。')]))
            self.assertEqual(conflict['import_summary']['conflicts'],[CARD['id']])
            self.assertEqual(work.library.path.read_bytes(),before)
            self.assertEqual(work.library.cards(),[CARD])

    def test_all_cards_are_validated_before_any_import(self):
        with tempfile.TemporaryDirectory() as directory:
            work=workbench(directory);view=work.case_library_view()
            before=work.library.path.read_bytes()
            invalid=[[],{},None,[NEW_CARD,dict(id='INVALID',keywords=[],lesson='无效')],
                     [NEW_CARD,NEW_CARD],[dict(NEW_CARD,lesson='x'*(1024*1024))]]
            for cards in invalid:
                with self.subTest(cards_type=type(cards).__name__):
                    with self.assertRaises(engine.RunError):
                        work.manage_case('import',dict(revision=view['revision'],cards=cards))
                    self.assertEqual(work.library.path.read_bytes(),before)
                    self.assertEqual(work.library.cards(),[CARD])

    def test_revision_conflict_and_failed_write_leave_the_library_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            work=workbench(directory);view=work.case_library_view()
            before=work.library.path.read_bytes()
            with self.assertRaisesRegex(engine.RunError,'案例库已更新'):
                work.manage_case('import',dict(revision=view['revision']-1,cards=[NEW_CARD]))
            with patch.object(work.library,'writer',side_effect=OSError('Synthetic disk failure')):
                with self.assertRaises(OSError):
                    work.manage_case('import',dict(revision=view['revision'],cards=[NEW_CARD]))
            self.assertEqual(work.library.path.read_bytes(),before)
            self.assertEqual(work.library.cards(),[CARD])

    def test_explicit_import_restores_a_deleted_card(self):
        with tempfile.TemporaryDirectory() as directory:
            work=workbench(directory);view=work.case_library_view()
            deleted=work.manage_case('delete',dict(revision=view['revision']),CARD['id'])
            imported=work.manage_case('import',dict(revision=deleted['revision'],cards=[CARD]))
            self.assertEqual(imported['import_summary']['restored'],1)
            self.assertEqual(workbench(directory).library.cards(),[CARD])
