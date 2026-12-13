"""Strict CSV decoding and selected-batch trash operations on synthetic data."""
import codecs
import copy
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app
from test_case_library_management import workbench, seed_run, publish

TEXT = '【2024-01-01】\r\n医生：某医生，食管活检。\n原文含"引号"；应完整保留。'


def csv_bytes(encoding, delimiter=','):
    stream = io.StringIO(newline='')
    writer = csv.writer(stream, delimiter=delimiter)
    writer.writerow(['patient_id', 'timeline_text'])
    writer.writerow(['0001', TEXT])
    return stream.getvalue().encode(encoding)


class CSVEncodingTests(unittest.TestCase):
    def test_supported_encodings_preserve_multiline_chinese_and_offsets(self):
        for encoding in ['utf-8', 'utf-8-sig', 'gbk', 'gb18030', 'utf-16', 'utf-32']:
            with self.subTest(encoding=encoding):
                table = app.read_table('dev.csv', csv_bytes(encoding))
                cases, warnings = app.make_cases(table, 'patient_id', 'timeline_text')
                self.assertEqual(cases[0]['patient_id'], '0001')
                self.assertEqual(cases[0]['timeline_text'], TEXT)
                self.assertEqual(cases[0]['original_chars'], len(TEXT))
                self.assertEqual(cases[0]['source_sha256'], app.sha(TEXT))
                if encoding not in ['utf-8', 'utf-8-sig']:
                    self.assertTrue(any('严格解码' in warning for warning in warnings))

    def test_big_endian_unicode_bom_and_non_comma_exports(self):
        for encoding, bom in [('utf-16-be', codecs.BOM_UTF16_BE), ('utf-32-be', codecs.BOM_UTF32_BE)]:
            for delimiter in ['\t', ';']:
                with self.subTest(encoding=encoding, delimiter=delimiter):
                    table = app.read_table('dev.csv', bom + csv_bytes(encoding, delimiter))
                    self.assertEqual(table['rows'][0]['timeline_text'], TEXT)
                    self.assertTrue(any('分隔' in note for note in table['notes']))

    def test_binary_or_renamed_excel_is_not_accepted_as_legacy_chinese_text(self):
        for data in [b'PK\x03\x04fake-excel', b'\xd0\xcf\x11\xe0fake-xls', b'%PDF-1.7', b'patient_id,timeline_text\n1,\x00bad']:
            with self.subTest(data=data):
                with self.assertRaises(app.RunError):app.read_table('dev.csv', data)

    def test_invalid_encoding_and_malformed_quotes_are_rejected_without_replacements(self):
        for data in [b'patient_id,timeline_text\n1,\x81', codecs.BOM_UTF8+b'patient_id,timeline_text\n1,\xff', b'patient_id,timeline_text\n1,"unclosed']:
            with self.subTest(data=data):
                with self.assertRaises(app.RunError):app.read_table('dev.csv', data)


class BatchTrashTests(unittest.TestCase):
    def test_reveal_selects_exact_folder_without_mutating_any_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            work=workbench(directory);seed_run(work,'one');seed_run(work,'two')
            work.delete_run('one',{'confirm_id':'one'})
            source=work.run_folder('one',True)
            before={p.relative_to(directory):p.read_bytes() for p in Path(directory).rglob('*') if p.is_file()}
            with patch.object(app.sys,'platform','darwin'),patch.object(app.subprocess,'run') as launch:
                result=work.reveal_deleted_run('one')
            self.assertEqual(launch.call_args.args[0],['/usr/bin/open','-R',str(source.resolve())])
            self.assertEqual(result['id'],'one');self.assertEqual(result['status'],'open_requested')
            self.assertEqual(before,{p.relative_to(directory):p.read_bytes() for p in Path(directory).rglob('*') if p.is_file()})

    def test_reveal_rejects_traversal_symlinks_and_missing_or_active_batches(self):
        with tempfile.TemporaryDirectory() as directory:
            work=workbench(directory);seed_run(work,'one')
            with patch.object(app.subprocess,'run') as launch:
                for rid in ['../one','one','missing']:
                    with self.assertRaises(app.RunError):work.reveal_deleted_run(rid)
                work.delete_run('one',{'confirm_id':'one'})
                alias=work.root/'deleted_runs'/'alias';alias.symlink_to(work.run_folder('one',True),target_is_directory=True)
                with self.assertRaises(app.RunError):work.reveal_deleted_run('alias')
                launch.assert_not_called()

    def test_reveal_failure_gives_manual_path_and_manual_removal_disappears_on_refresh(self):
        with tempfile.TemporaryDirectory() as directory:
            work=workbench(directory);seed_run(work,'one');work.delete_run('one',{'confirm_id':'one'})
            with patch.object(app.sys,'platform','darwin'),patch.object(app.subprocess,'run',side_effect=OSError('blocked')):
                with self.assertRaisesRegex(app.RunError,'Command\\+Shift\\+G'):work.reveal_deleted_run('one')
            source=work.run_folder('one',True);self.assertTrue(source.exists())
            source.rename(Path(directory)/'synthetic_manual_trash')
            self.assertEqual(work.deleted_runs(),[])

    def test_only_selected_deleted_batch_moves_and_case_library_survives(self):
        with tempfile.TemporaryDirectory() as directory:
            work = workbench(directory)
            run = seed_run(work, 'one');publish(work, run);seed_run(work, 'two')
            work.delete_run('one', {'confirm_id': 'one'})
            source = work.run_folder('one', True)
            before = {p.relative_to(source):p.read_bytes() for p in source.rglob('*') if p.is_file()}
            cards = copy.deepcopy(work.library.cards())
            fake_trash = Path(directory)/'synthetic_system_trash'
            with patch.object(app, 'move_to_system_trash', side_effect=lambda folder:folder.rename(fake_trash)) as move:
                result = work.trash_run('one', {'confirm_id':'one'})
            move.assert_called_once_with(source)
            self.assertEqual(result['status'], 'trashed')
            self.assertFalse(result['recoverable_in_workbench'])
            self.assertEqual(work.deleted_runs(), [])
            self.assertEqual(before, {p.relative_to(fake_trash):p.read_bytes() for p in fake_trash.rglob('*') if p.is_file()})
            self.assertTrue(work.run_folder('two').exists())
            self.assertEqual(work.library.cards(), cards)

    def test_confirmation_and_deleted_area_and_inactive_worker_required(self):
        with tempfile.TemporaryDirectory() as directory:
            work = workbench(directory);seed_run(work, 'one')
            with patch.object(app, 'move_to_system_trash') as move:
                with self.assertRaises(app.RunError):work.trash_run('one', {'confirm_id':'one'})
                work.delete_run('one', {'confirm_id':'one'})
                with self.assertRaises(app.RunError):work.trash_run('one', {})
                with self.assertRaises(app.RunError):work.trash_run('../escape', {'confirm_id':'../escape'})
                work.threads['one'] = Mock(is_alive=lambda:True)
                with self.assertRaises(app.RunError):work.trash_run('one', {'confirm_id':'one'})
                move.assert_not_called()
            self.assertTrue(work.run_folder('one', True).exists())

    def test_failed_native_move_keeps_batch_restorable(self):
        with tempfile.TemporaryDirectory() as directory:
            work = workbench(directory);seed_run(work, 'one');work.delete_run('one', {'confirm_id':'one'})
            with patch.object(app, 'move_to_system_trash', side_effect=app.RunError('系统拒绝移动')):
                with self.assertRaisesRegex(app.RunError, '系统拒绝'):work.trash_run('one', {'confirm_id':'one'})
            self.assertEqual(work.deleted_runs()[0]['id'], 'one')
            work.restore_run('one')
            self.assertTrue(work.run_folder('one').exists())

    def test_native_trash_uses_system_api_and_keeps_files_on_error(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)/'synthetic';folder.mkdir();(folder/'raw.txt').write_text('synthetic')
            native = Mock();native.FSPathMakeRef.return_value=0;native.FSMoveObjectToTrashSync.return_value=-54
            with patch.object(app.sys, 'platform', 'darwin'), patch('ctypes.CDLL', return_value=native):
                with self.assertRaisesRegex(app.RunError, '系统状态-54'):app.move_to_system_trash(folder)
            native.FSMoveObjectToTrashSync.assert_called_once()
            self.assertEqual((folder/'raw.txt').read_text(), 'synthetic')


if __name__ == '__main__':unittest.main()
