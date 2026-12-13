"""Local managed case cards, independent of deletable inference batches."""
from __future__ import annotations
import copy,json,secrets
from pathlib import Path
from engine import RunError,normalize_experience_cards


class CaseLibrary:
    def __init__(self,path,writer,clock,builtin,legacy_reviews):
        self.path=Path(path);self.writer=writer;self.clock=clock
        self.builtin=builtin;self.legacy_reviews=legacy_reviews;self._store=None

    def store(self):
        if self._store is None:
            if self.path.exists():
                value=json.loads(self.path.read_text())
                if value.get('schema_version')!=1 or type(value.get('revision')) is not int:
                    raise RunError('案例库文件版本无效，请保留文件并检查。')
                normalize_experience_cards([entry['card'] for entry in value['entries'].values()])
                self._store=value
            else:
                stamp=self.clock();entries={}
                for card in normalize_experience_cards(self.builtin()):
                    entries[card['id']]=dict(card=card,origin='builtin',deleted=False,created_at=stamp,updated_at=stamp)
                for item in self.legacy_reviews():
                    card=normalize_experience_cards([item['card']])[0]
                    for entry in entries.values():
                        if entry['card'].get('source_case')==card.get('source_case'):
                            entry.update(deleted=True,updated_at=stamp)
                    entries[card['id']]=dict(card=card,origin='review',deleted=False,
                        source=item.get('source'),created_at=stamp,updated_at=stamp)
                value=dict(schema_version=1,revision=1,updated_at=stamp,entries=entries)
                self.writer(self.path,value);self._store=value
        return self._store

    def snapshot(self):return copy.deepcopy(self.store())

    def commit(self,value):
        value=copy.deepcopy(value)
        value.update(revision=self.store()['revision']+1,updated_at=self.clock())
        self.writer(self.path,value);self._store=value
        return self.view()

    def check_revision(self,revision):
        if type(revision) is not int or revision!=self.store()['revision']:
            raise RunError('案例库已更新，请刷新案例库后再保存，避免覆盖其他修改。')

    def view(self):
        value=self.store()
        return dict(revision=value['revision'],updated_at=value['updated_at'],
            entries=[copy.deepcopy(entry) for entry in value['entries'].values() if not entry.get('deleted')])

    def cards(self):return [entry['card'] for entry in self.view()['entries']]

    def save(self,card,revision,entry_id=None):
        self.check_revision(revision)
        if not isinstance(card,dict):raise RunError('案例内容格式无效。')
        value=self.snapshot()
        if entry_id is not None:
            entry=value['entries'].get(entry_id)
            if not entry or entry.get('deleted'):raise RunError('案例不存在或已删除，请刷新列表。')
            if card.get('id',entry_id)!=entry_id:raise RunError('已有案例的编号不能修改。')
            card=dict(card,id=entry_id)
        else:
            card=dict(card,id=card.get('id') or 'CASE-'+secrets.token_hex(6))
            if card['id'] in value['entries']:raise RunError('案例编号已存在，请使用其他编号。')
            entry=dict(origin='user',created_at=self.clock(),deleted=False)
        card=normalize_experience_cards([card])[0]
        value['entries'][card['id']]={**entry,'card':card,'updated_at':self.clock()}
        result=self.commit(value);result['saved_id']=card['id']
        return result

    def delete(self,entry_id,revision):
        self.check_revision(revision);value=self.snapshot()
        entry=value['entries'].get(entry_id)
        if not entry or entry.get('deleted'):raise RunError('案例不存在或已删除，请刷新列表。')
        entry.update(deleted=True,updated_at=self.clock())
        return self.commit(value)

    def import_cards(self,cards,revision):
        self.check_revision(revision)
        if len(json.dumps(cards,ensure_ascii=False).encode('utf-8'))>1024*1024:
            raise RunError('案例库JSON内容须小于1 MB。')
        cards=normalize_experience_cards(cards)
        if not cards:
            raise RunError('案例库文件为空，请选择包含案例的JSON数组。')
        value=self.snapshot();stamp=self.clock()
        summary=dict(added=0,restored=0,unchanged=0,conflicts=[])
        for card in cards:
            previous=value['entries'].get(card['id'])
            if previous and not previous.get('deleted'):
                if previous['card']==card:summary['unchanged']+=1
                else:summary['conflicts'].append(card['id'])
                continue
            summary['restored' if previous else 'added']+=1
            value['entries'][card['id']]=dict(card=card,origin='import',deleted=False,
                created_at=previous['created_at'] if previous else stamp,updated_at=stamp)
        result=self.commit(value) if summary['added'] or summary['restored'] else self.view()
        result['import_summary']=summary
        return result

    def review_candidate(self,card,source,previous_card):
        value=self.snapshot();stamp=self.clock()
        if card:
            for entry in value['entries'].values():
                if entry['card'].get('source_case')==card.get('source_case') and entry['card']['id']!=card['id']:
                    entry.update(deleted=True,updated_at=stamp)
            previous=value['entries'].get(card['id'],{})
            value['entries'][card['id']]=dict(card=copy.deepcopy(card),origin='review',source=source,
                deleted=False,created_at=previous.get('created_at',stamp),updated_at=stamp)
        elif previous_card and previous_card['id'] in value['entries']:
            value['entries'][previous_card['id']].update(deleted=True,updated_at=stamp)
        return value
