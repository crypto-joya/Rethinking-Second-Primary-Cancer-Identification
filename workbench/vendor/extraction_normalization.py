"""Presentation-only extraction normalization with original source offsets."""
import copy
import json
import re

QUOTES = frozenset('\"“”「」『』«»')
H0_EVENT_FIELDS = ('site', 'histology', 'date', 'evidence')


def _normalized_offsets(text):
    following=[None]*len(text);next_char=None
    for index in range(len(text)-1,-1,-1):
        following[index]=next_char
        if text[index] not in QUOTES and not text[index].isspace():next_char=text[index]
    chars=[];offsets=[]
    for index,char in enumerate(text):
        if char in QUOTES:continue
        if char.isspace():
            before=chars[-1] if chars else None;after=following[index]
            # Do not concatenate separate numbers or English words.
            if not (before and after and before.isascii() and after.isascii() and before.isalnum() and after.isalnum()):continue
            char=' '
        chars.append(char);offsets.append(index)
    return ''.join(chars),offsets


def normalized(text):
    return _normalized_offsets(text)[0]


def quote_matches(source, quote):
    """Find every literal or quote/whitespace-only equivalent source span."""
    matches=[];at=0
    while True:
        start=source.find(quote,at)
        if start<0:break
        matches.append(dict(start=start,end=start+len(quote),quote=quote,matched=True,match_method='exact'))
        at=start+max(1,len(quote))
    needle=normalized(quote)
    if not needle:return matches
    haystack,offsets=_normalized_offsets(source);at=0
    while True:
        index=haystack.find(needle,at)
        if index<0:break
        start,end=offsets[index],offsets[index+len(needle)-1]+1
        if not any(item['start']<=start and end<=item['end'] for item in matches):
            while start>0 and source[start-1] in QUOTES:start-=1
            while end<len(source) and source[end] in QUOTES:end+=1
            matches.append(dict(start=start,end=end,quote=source[start:end],model_quote=quote,
                matched=True,match_method='quote_whitespace_normalized'))
        at=index+max(1,len(needle))
    return sorted(matches,key=lambda item:(item['start'],item['end']))


def _event_key(tumor, fields=None):
    values = tumor if fields is None else {field: tumor[field] for field in fields}
    return json.dumps(values, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def deduplicate_events(tumors, *, fields=None):
    """Compare stored fields exactly and preserve the first original entry."""
    unique=[];groups=[];seen={}
    for index,tumor in enumerate(tumors):
        key=_event_key(tumor, fields)
        if key not in seen:
            seen[key]=len(unique);unique.append(copy.deepcopy(tumor))
            groups.append(dict(retained_index=len(unique)-1,original_indices=[]))
        groups[seen[key]]['original_indices'].append(index)
    audit=dict(original_count=len(tumors),unique_count=len(unique),duplicates_removed=len(tumors)-len(unique),
        groups=[dict(group,count=len(group['original_indices'])) for group in groups if len(group['original_indices'])>1],
        policy=('h0_four_fields_identical' if fields else 'all_fields_identical')
               + '; no_lesion_identity_inference; raw_output_preserved')
    return unique,audit


def extraction_preview(raw, source, truncated=False):
    """Read-only diagnostic preview; it never supplies a final SPC result."""
    from engine import parse_extraction_details, locate_quote
    if truncated:
        start=re.search(r'"tumors"\s*:\s*\[',raw)
        if not start:return None
        cursor=start.end();items=[];decoder=json.JSONDecoder()
        while cursor<len(raw):
            while cursor<len(raw) and raw[cursor] in ' \r\n\t,':cursor+=1
            if cursor>=len(raw) or raw[cursor]!='{':break
            try:item,end=decoder.raw_decode(raw,cursor)
            except ValueError:break
            if not isinstance(item,dict):break
            items.append(item);cursor=end
        parsing={}
    else:
        value,parsing=parse_extraction_details(raw,source)
        if not isinstance(value,dict) or not isinstance(value.get('tumors'),list):return None
        items=value['tumors']
    if any(not isinstance(item,dict) or not all(isinstance(item.get(key),str) for key in ('site','histology','date','evidence')) for item in items):return None
    tumors,deduplication=deduplicate_events(items)
    spans=[span for item in tumors for span in locate_quote(source,item['evidence'],purpose='extraction')]
    return dict(tumors=tumors,evidence=spans,extraction_complete=not truncated,
        reasoning_executed=False,deduplication=deduplication,output_parsing=parsing,
        policy='read_only_preview; original_failure_and_clinical_results_unchanged; no_inference',
        note='从截断输出中展示已完整生成的候选；提取列表未完成，需复跑，不能据此形成SPC结论。' if truncated else
             '已恢复提取JSON并定位原文；尚未执行SPC判断，原运行失败记录保留。')


def repair_evidence_quotes(raw, source):
    """Escape/close a broken one-line evidence string only if source-verified.

    Keep every emitted clinical character. Do not replace a quote with a guessed
    source sentence. Final JSON parsing/field validation is still mandatory.
    """
    lines=raw.splitlines(keepends=True);repairs=[]
    for index,line in enumerate(lines):
        match=re.match(r'^(\s*"evidence"\s*:\s*)("[^\r\n]*)(\r?\n)?$',line)
        if not match:continue
        value=match[2].rstrip();comma=value.endswith(',')
        if comma:value=value[:-1].rstrip()
        try:
            json.loads(value)
            continue
        except ValueError:pass
        candidate=value[1:]
        if candidate.endswith('"') and not candidate.endswith('\\"'):candidate=candidate[:-1]
        if not candidate or not quote_matches(source,candidate):return None
        lines[index]=match[1]+json.dumps(candidate,ensure_ascii=False)+(',' if comma else '')+(match[3] or '')
        repairs.append(dict(line=index+1,model_quote=candidate,source_match_count=len(quote_matches(source,candidate))))
    if not repairs:return None
    return ''.join(lines),dict(repaired_fields=len(repairs),fields=repairs,
        policy='JSON_quote_escaping_or_closure_only; clinical_characters_preserved; source_verified')


class RepetitionDetected(Exception):
    pass


class ExtractionLoopGuard:
    """Incrementally inspect complete tumor objects."""
    def __init__(self, threshold=6, *, any_duplicate=False):
        self.threshold=threshold;self.buffer='';self.cursor=None
        self.previous=None;self.streak=0;self.complete_count=0;self.closed=False
        self.any_duplicate=any_duplicate
        self.items=[]
        self.seen=set()

    def feed(self, text):
        self.buffer+=text
        if self.closed:return
        if self.cursor is None:
            match=re.search(r'"tumors"\s*:\s*\[',self.buffer)
            if not match:return
            self.cursor=match.end()
        decoder=json.JSONDecoder()
        while True:
            while self.cursor<len(self.buffer) and self.buffer[self.cursor] in ' \r\n\t,':self.cursor+=1
            if self.cursor>=len(self.buffer):break
            if self.buffer[self.cursor]==']':self.closed=True;return
            if self.buffer[self.cursor]!='{':break
            try:item,end=decoder.raw_decode(self.buffer,self.cursor)
            except ValueError:break
            self.cursor=end;self.complete_count+=1
            comparable = all(isinstance(item.get(field), str) for field in H0_EVENT_FIELDS)
            canonical = _event_key(item, H0_EVENT_FIELDS if self.any_duplicate and comparable else None)
            self.streak=self.streak+1 if canonical==self.previous else 1
            self.previous=canonical
            if self.any_duplicate:
                self.items.append(item)
                if comparable and canonical in self.seen:
                    raise RepetitionDetected('提取结果出现完全重复的事件；本次生成已停止。')
                if comparable:
                    self.seen.add(canonical)
        if self.streak>=self.threshold:
            raise RepetitionDetected('提取结果连续重复；本次生成已停止。')

    def audit(self):
        return dict(threshold=self.threshold,consecutive_identical=self.streak,
            policy='second_identical_event_anywhere' if self.any_duplicate else 'consecutive',
            complete_objects=self.complete_count,prefix_is_not_complete_extraction=True)
