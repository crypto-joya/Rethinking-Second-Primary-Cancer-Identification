"""Manage case cards and reversible batch deletion with synthetic private data."""
import copy,json,sys,tempfile,threading,unittest,urllib.request,urllib.error
from pathlib import Path
from http.server import ThreadingHTTPServer
from unittest.mock import Mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import app,engine

CARD=dict(id='BUILTIN-1',source_case='SYNTHETIC',keywords=['食管'],case_summary='虚构案例摘要。',lesson='原始参考方式。')
SOURCE='【2024-01-01】\n食管活检。'


def workbench(directory):
    work=app.Workbench(directory);work.library.builtin=lambda:[copy.deepcopy(CARD)];return work


def seed_run(work,rid='synthetic',status='completed'):
    case=dict(patient_id='SYNTHETIC',timeline_text=SOURCE,original_chars=len(SOURCE),source_sha256=engine.sha(SOURCE))
    run=dict(id=rid,status=status,file_name='synthetic.csv',created_at=app.now(),total=1,cases=[case],
        config=dict(method='E1',model='test:local'),method=engine.METHOD_MAP['E1'],pause_requested=False)
    work.runs[rid]=run;work.save(run)
    app.atomic(work.case_path(rid,0),dict(status='success',final=dict(is_spc=False,SPC_type=0,Evidence_level='C',reason='Synthetic result.')))
    return run


def publish(work,run):
    return work.submit_review(run['id'],0,dict(is_spc=True,SPC_type=3,Evidence_level='B',reason='人工复核的软件测试。',
        publish=True,marks=[],keywords=['食管'],lesson='人工复核后的参考边界。'))


class CaseLibraryManagementTests(unittest.TestCase):
    def test_create_edit_delete_persist_without_rewriting_builtin_file(self):
        with tempfile.TemporaryDirectory() as directory:
            work=workbench(directory);initial=work.case_library_view()
            edited=work.manage_case('save',dict(revision=initial['revision'],card=dict(CARD,lesson='修改后的边界。')),CARD['id'])
            self.assertEqual(edited['entries'][0]['card']['lesson'],'修改后的边界。')
            with self.assertRaisesRegex(engine.RunError,'案例库已更新'):
                work.manage_case('save',dict(revision=initial['revision'],card=CARD),CARD['id'])
            created=work.manage_case('save',dict(revision=edited['revision'],card=dict(keywords=['新病例'],lesson='新增参考。')))
            self.assertEqual(len(created['entries']),2);self.assertTrue(created['saved_id'].startswith('CASE-'))
            removed=work.manage_case('delete',dict(revision=created['revision']),CARD['id'])
            self.assertEqual(len(removed['entries']),1)
            restarted=workbench(directory)
            self.assertEqual(restarted.library.cards(),[created['entries'][-1]['card']])
            self.assertEqual(CARD['lesson'],'原始参考方式。')

    def test_existing_batch_keeps_its_case_library_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            work=workbench(directory);view=work.case_library_view()
            cfg=app.validate_config(dict(method='E1',model='test:local',use_builtin_experience=True),library_cards=work.library.cards())
            frozen=copy.deepcopy(cfg)
            work.manage_case('save',dict(revision=view['revision'],card=dict(CARD,lesson='后来修改的边界。')),CARD['id'])
            self.assertEqual(cfg,frozen)
            fresh=app.validate_config(dict(method='E1',model='test:local',use_builtin_experience=True),library_cards=work.library.cards())
            self.assertNotEqual(fresh['experience_sha256'],frozen['experience_sha256'])
            self.assertEqual(fresh['experience_cards'][0]['lesson'],'后来修改的边界。')

    def test_published_review_migrates_once_and_removed_case_does_not_resurrect(self):
        with tempfile.TemporaryDirectory() as directory:
            work=workbench(directory);run=seed_run(work)
            review=app.prepare_human_review(run['cases'][0],run['id'],0,dict(is_spc=True,SPC_type=3,Evidence_level='B',
                reason='历史复核。',publish=True,marks=[],keywords=['食管'],lesson='历史入库参考。'))
            review['revision']=1;app.atomic(work.review_path(run['id'],0),[review])
            before=work.review_path(run['id'],0).read_bytes()
            view=work.case_library_view();self.assertEqual(len(view['entries']),1)
            card=view['entries'][0]['card'];self.assertEqual(card['id'],review['experience_card']['id'])
            work.manage_case('delete',dict(revision=view['revision']),card['id'])
            restarted=workbench(directory)
            self.assertEqual(restarted.library.cards(),[])
            result=restarted.case_result(run['id'],0)
            self.assertFalse(result['case_library_member']);self.assertTrue(result['human_review']['experience_card'])
            self.assertEqual(work.review_path(run['id'],0).read_bytes(),before)

    def test_review_publication_updates_case_library_and_editor_changes_are_visible(self):
        with tempfile.TemporaryDirectory() as directory:
            work=workbench(directory);run=seed_run(work)
            publish(work,run);view=work.case_library_view();entry=view['entries'][0]
            self.assertEqual(entry['origin'],'review');self.assertEqual(entry['source_location'],dict(run_id=run['id'],index=0))
            work.manage_case('save',dict(revision=view['revision'],card=dict(entry['card'],lesson='在案例库中修改。')),entry['card']['id'])
            self.assertEqual(work.case_result(run['id'],0)['case_library_card']['lesson'],'在案例库中修改。')

    def test_delete_restore_batch_preserves_all_files_and_published_case(self):
        with tempfile.TemporaryDirectory() as directory:
            work=workbench(directory);run=seed_run(work);publish(work,run)
            source=work.run_folder(run['id'])
            before={str(p.relative_to(source)):p.read_bytes() for p in source.rglob('*') if p.is_file()}
            cards=work.library.cards()
            deleted=work.delete_run(run['id'],dict(confirm_id=run['id']))
            self.assertTrue(deleted['recoverable']);self.assertNotIn(run['id'],work.runs);self.assertFalse(source.exists())
            self.assertEqual(work.library.cards(),cards);self.assertEqual(work.deleted_runs()[0]['id'],run['id'])
            self.assertIsNone(work.case_library_view()['entries'][0]['source_location'])
            restarted=workbench(directory)
            self.assertEqual(restarted.library.cards(),cards)
            restarted.restore_run(run['id'])
            self.assertEqual(before,{str(p.relative_to(source)):p.read_bytes() for p in source.rglob('*') if p.is_file()})
            self.assertEqual(restarted.deleted_runs(),[])
            self.assertTrue(restarted.case_result(run['id'],0)['human_review'])

    def test_active_batch_live_worker_and_missing_confirmation_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            work=workbench(directory);run=seed_run(work,status='running')
            for status in ['running','pausing']:
                run['status']=status
                with self.assertRaises(engine.RunError):work.delete_run(run['id'],dict(confirm_id=run['id']))
            run['status']='completed';work.threads[run['id']]=Mock(is_alive=lambda:True)
            with self.assertRaises(engine.RunError):work.delete_run(run['id'],dict(confirm_id=run['id']))
            work.threads.clear()
            with self.assertRaises(engine.RunError):work.delete_run(run['id'],{})
            self.assertTrue(work.run_folder(run['id']).exists())

    def test_path_traversal_and_restore_collision_do_not_overwrite_files(self):
        with tempfile.TemporaryDirectory() as directory:
            work=workbench(directory);run=seed_run(work)
            for rid in ['../outside','a/b','a%2Fb','']:
                with self.assertRaises(engine.RunError):work.run_folder(rid)
            work.delete_run(run['id'],dict(confirm_id=run['id']))
            work.run_folder(run['id']).mkdir()
            with self.assertRaises(engine.RunError):work.restore_run(run['id'])
            self.assertTrue((work.run_folder(run['id'],True)/'run.json').exists())

    def test_http_management_routes_require_token_and_modify_only_selected_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            work=workbench(directory);seed_run(work,'one');seed_run(work,'two')
            server=ThreadingHTTPServer(('127.0.0.1',0),app.Handler);server.app=work;server.token='synthetic-token'
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            def request(path,body=None,token=True):
                headers={'Content-Type':'application/json'}
                if token:headers['X-SPC-Token']=server.token
                req=urllib.request.Request(f'http://127.0.0.1:{server.server_port}'+path,
                    data=json.dumps(body).encode() if body is not None else None,headers=headers)
                with opener.open(req,timeout=5) as response:return json.load(response)
            try:
                library=request('/api/case-library')
                imported_card=dict(CARD,id='HTTP-IMPORT')
                with self.assertRaises(urllib.error.HTTPError) as blocked:
                    request('/api/case-library/import',dict(revision=library['revision'],cards=[imported_card]),token=False)
                blocked.exception.close()
                self.assertEqual(request('/api/case-library')['revision'],library['revision'])
                imported=request('/api/case-library/import',dict(revision=library['revision'],cards=[imported_card]))
                self.assertEqual(imported['import_summary']['added'],1)
                self.assertIn(imported_card,workbench(directory).library.cards())
                library=imported
                with self.assertRaises(urllib.error.HTTPError) as blocked:request('/api/runs/one/delete',{'confirm_id':'one'},token=False)
                blocked.exception.close()
                request('/api/case-library/BUILTIN-1/save',dict(revision=library['revision'],card=dict(CARD,lesson='HTTP修改。')))
                request('/api/runs/one/delete',dict(confirm_id='one'))
                self.assertEqual([run['id'] for run in request('/api/runs')],['two'])
                self.assertEqual(request('/api/deleted-runs')[0]['id'],'one')
                request('/api/runs/one/restore',{})
                self.assertEqual({run['id'] for run in request('/api/runs')},{'one','two'})
                request('/api/runs/one/delete',dict(confirm_id='one'))
                from unittest.mock import patch
                with patch.object(app.sys,'platform','darwin'),patch.object(app.subprocess,'run') as launch:
                    with self.assertRaises(urllib.error.HTTPError) as blocked:request('/api/runs/one/reveal',{},token=False)
                    blocked.exception.close()
                    revealed=request('/api/runs/one/reveal',{})
                    self.assertEqual(revealed['status'],'open_requested');launch.assert_called_once()
                with patch.object(app,'move_to_system_trash',side_effect=lambda folder:folder.rename(Path(directory)/'synthetic_trash')):
                    with self.assertRaises(urllib.error.HTTPError) as blocked:request('/api/runs/one/trash',dict(confirm_id='one'),token=False)
                    blocked.exception.close()
                    result=request('/api/runs/one/trash',dict(confirm_id='one'))
                self.assertEqual(result['status'],'trashed')
                self.assertEqual(request('/api/deleted-runs'),[])
                self.assertEqual([run['id'] for run in request('/api/runs')],['two'])
                import base64
                source='patient_id,timeline_text\n0001,某医生记录食管病变。\n'
                preview=request('/api/import/preview',dict(filename='dev.csv',data=base64.b64encode(source.encode('gbk')).decode()))
                confirmed=request('/api/import/confirm',dict(dataset_id=preview['dataset_id'],id_column='patient_id',text_column='timeline_text'))
                self.assertEqual(confirmed['first_case']['timeline_text'],'某医生记录食管病变。')
                self.assertTrue(any('GB18030' in note for note in confirmed['warnings']))
            finally:server.shutdown();server.server_close();thread.join(timeout=3)


if __name__=='__main__':unittest.main()
