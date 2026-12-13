"""Count validated Qwen2/Qwen2.5 and DeepSeek-R1-Qwen GGUF tokenizers.

Vocabulary and BPE merges come from the local model's verbose /api/show.
Qwen2 pretokenization pattern:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2/tokenization_qwen2.py
Perl supplies Unicode-property regex support using the macOS standard runtime.
The implementation is calibrated against archived provider input token counts.
"""
from functools import lru_cache
import heapq
import json
from pathlib import Path
import re
import subprocess

PERL_SPLIT = r'''
use strict; use warnings; use utf8; use JSON::PP;
binmode(STDIN, ':encoding(UTF-8)');
local $/; my $text = <STDIN>;
my @parts = ($text =~ /((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)/g);
print JSON::PP->new->ascii->encode(\@parts);
'''


class Tokenizer:
    def __init__(self, path):
        metadata = path if isinstance(path, dict) else json.loads(Path(path).read_text())
        assert metadata['tokenizer.ggml.pre'] in ('qwen2', 'deepseek-r1-qwen')
        assert metadata['tokenizer.ggml.model'] == 'gpt2'
        self.tokens = metadata['tokenizer.ggml.tokens']
        assert len(self.tokens) >= 151643
        self.vocab = {text: index for index, text in enumerate(self.tokens)}
        self.ranks = {tuple(text.split(' ', 1)): index for index, text in enumerate(metadata['tokenizer.ggml.merges'])}
        bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        cs = list(bs)
        extra = 0
        for byte in range(256):
            if byte not in bs:
                bs.append(byte); cs.append(256 + extra); extra += 1
        self.byte_encoder = dict(zip(bs, map(chr, cs)))
        if metadata['tokenizer.ggml.pre'] == 'qwen2':
            kinds = metadata['tokenizer.ggml.token_type']
            assert len(kinds) == len(self.tokens)
            # GGUF CONTROL=3 and USER_DEFINED=4; UNUSED=5 entries are not
            # actual special tokens even when they look like <...> strings.
            special = [token for token,kind in zip(self.tokens,kinds) if kind in (3,4)]
        else:
            special = [token for token in self.tokens[151643:] if token.startswith('<') and token.endswith('>')]
        self.special = re.compile('(' + '|'.join(re.escape(s) for s in sorted(special, key=len, reverse=True)) + ')')

    @lru_cache(maxsize=50000)
    def piece_count(self, piece):
        symbols = [self.byte_encoder[byte] for byte in piece.encode('utf-8')]
        size = len(symbols)
        if not size:
            return 0
        prev = list(range(-1, size-1))
        nxt = list(range(1, size)) + [-1]
        versions = [0] * size
        alive = [True] * size
        heap = []

        def add(left, right):
            if left >= 0 and right >= 0:
                rank = self.ranks.get((symbols[left], symbols[right]))
                if rank is not None:
                    heapq.heappush(heap, (rank, left, right, versions[left], versions[right]))

        for left in range(size-1):
            add(left, left+1)
        count = size
        while heap:
            rank, left, right, lv, rv = heapq.heappop(heap)
            if not alive[left] or not alive[right] or nxt[left] != right or versions[left] != lv or versions[right] != rv:
                continue
            symbols[left] += symbols[right]
            alive[right] = False
            versions[left] += 1; versions[right] += 1
            after = nxt[right]
            nxt[left] = after
            if after >= 0:
                prev[after] = left
            count -= 1
            add(prev[left], left); add(left, nxt[left])
        assert all(symbols[i] in self.vocab for i in range(size) if alive[i]), 'unmapped BPE symbol'
        return count

    def count(self, text):
        total = 0
        for index, fragment in enumerate(self.special.split(text)):
            if index % 2:
                total += 1
            elif fragment:
                process = subprocess.run(['/usr/bin/perl', '-e', PERL_SPLIT], input=fragment,
                    text=True, encoding='utf-8', capture_output=True, check=True)
                parts = json.loads(process.stdout)
                assert ''.join(parts) == fragment, 'pretokenization lost text'
                total += sum(self.piece_count(part) for part in parts)
        return total

    def single_user_prompt_count(self, prompt):
        return self.count('<｜begin▁of▁sentence｜><｜User｜>' + prompt + '<｜Assistant｜>')
