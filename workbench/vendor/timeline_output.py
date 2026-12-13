"""Streaming protection for repeated evidence identifiers in Timeline v2."""

import json
import re

from vendor.extraction_normalization import RepetitionDetected


TOKEN = re.compile(r'\s+|"(?:[^"\\]|\\.)*"|[\[\]{},:]|[^"\s\[\]{},:]+', re.DOTALL)
EVIDENCE_ID = re.compile(r'"E[0-9a-f]{12}"')
REPETITION_MESSAGE = 'Timeline v2 同一证据数组内的编号出现第 3 次；本次输出已中止。'


class EvidenceLoopGuard:
    def __init__(self):
        self.pending = ''
        self.previous = None
        self.expect_array = False
        self.counts = None
        self.repeated_id = None

    def feed(self, text):
        self.pending += text
        cursor = 0
        while match := TOKEN.match(self.pending, cursor):
            cursor = match.end()
            token = match.group()
            if token.isspace():
                continue
            if self.counts is not None:
                if EVIDENCE_ID.fullmatch(token):
                    count = self.counts.get(token, 0) + 1
                    self.counts[token] = count
                    if count == 3:
                        self.repeated_id = token[1:-1]
                        raise RepetitionDetected(REPETITION_MESSAGE)
                elif token != ',' and not token.startswith('"'):
                    self.counts = None
            if self.expect_array and token == '[':
                self.counts = {}
            self.expect_array = self.previous == '"evidence"' and token == ':'
            self.previous = token
        self.pending = self.pending[cursor:]

    def audit(self):
        return dict(field='evidence', repeated_id=self.repeated_id, threshold=3)

def recover_step(raw, schema):
    """Recover only a typed action prefix ending inside its evidence list."""
    stack = []
    previous = []
    counts = {}
    for match in TOKEN.finditer(raw):
        token = match.group()
        if token.isspace():
            continue
        if token in ('[', '{'):
            field = previous[-2] if previous[-1:] == [':'] else None
            stack.append((token, field, match.start()))
            counts.clear()
        elif token in (']', '}'):
            if not stack or stack.pop()[0] != {']': '[', '}': '{'}[token]:
                return None
        elif EVIDENCE_ID.fullmatch(token) and len(stack) == 4 and (
                stack[1][1] == '"actions"' and stack[-1][1] == '"evidence"'):
            counts[token] = counts.get(token, 0) + 1
            if counts[token] == 3:
                try:
                    step = json.loads(raw[:match.end()] + ']}]}')
                except ValueError:
                    return None
                actions = []
                required = set(schema['properties']['actions']['items']['properties'])
                for action in step['actions']:
                    if not isinstance(action, dict) or set(action) != required:
                        break
                    refs = action['evidence']
                    if not isinstance(refs, list) or not all(isinstance(x, str) for x in refs):
                        return None
                    action['evidence'] = list(dict.fromkeys(refs))
                    if action not in actions:
                        actions.append(action)
                if not actions:
                    return None
                step['actions'] = actions
                step.setdefault('relations', [])
                return step
        previous = (previous + [token])[-2:]
    return None
