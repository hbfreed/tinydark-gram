"""Tokenizer wrapper with an optional capitalization marker ("shift" / "caps lock").

With caps on, a Title-case word becomes <cap> + its lowercase form and an ALL-CAPS word
becomes <allcaps> + lowercase, so "The"/"the" or "Lily"/"lily" share one token and one
embedding. The marker goes before the word's leading space (" Tim" -> "<cap> tim"), so
the word keeps its usual space-prefixed token. Mixed-case words ("WiFi") stay literal.
"""

import json
import re
from pathlib import Path

from tokenizers import Tokenizer

CAP, ALLCAPS = "<cap>", "<allcaps>"
_WORD = re.compile(r"( ?)\b([A-Za-z]+)\b")
_UNCAP = re.compile(r"<cap>( ?)([a-z])")
_UNALL = re.compile(r"<allcaps>( ?)([a-z]+)")


def caps_encode(text):
    def sub(m):
        space, w = m.groups()
        if len(w) > 1 and w.isupper():
            return f"{ALLCAPS}{space}{w.lower()}"
        if w[0].isupper() and (len(w) == 1 or w[1:].islower()):
            return f"{CAP}{space}{w.lower()}"
        return m.group(0)
    return _WORD.sub(sub, text)


def caps_decode(text):
    text = _UNALL.sub(lambda m: m.group(1) + m.group(2).upper(), text)
    return _UNCAP.sub(lambda m: m.group(1) + m.group(2).upper(), text)


class TextCodec:
    """Encode/decode text with the tokenizer in tok_dir, applying the caps transform if enabled."""

    def __init__(self, tok_dir):
        self.dir = Path(tok_dir)
        meta = self.dir / "meta.json"
        self.meta = json.loads(meta.read_text()) if meta.exists() else {"caps": False}
        self.caps = self.meta.get("caps", False)
        self.lenmax = self.meta.get("kind") == "lenmax"
        if self.lenmax:   # Length-MAX tokenizer from prepare_lenmax.py
            import length_tokenizer_rs as lt
            self.vocab = json.loads((self.dir / "vocab.json").read_text())
            self.inv = {i: t for t, i in self.vocab.items()}
            self.tok = lt.DpTokenizer(str(self.dir / "vocab.json"), unk_token="<unk>")
        else:
            self.tok = Tokenizer.from_file(str(self.dir / "tokenizer.json"))
        # prepare.py --prune-to: dropped tokens are split into kept parents and ids renumbered.
        self.remap = None
        if (self.dir / "remap.json").exists():
            r = json.loads((self.dir / "remap.json").read_text())
            self.remap, self.keep = r["table"], r["keep"]

    def encode(self, text):
        if self.lenmax:
            from prepare_lenmax import pre
            # Special tokens (e.g. <h18>) aren't in the Length-MAX model; map them directly.
            parts = re.split(r"(<h\d\d>|<\|endoftext\|>)", text)
            return [i for p in parts if p for i in ([self.vocab[p]] if p in self.vocab else self.tok.encode(pre(p)))]
        ids = self.tok.encode(caps_encode(text) if self.caps else text).ids
        return ids if self.remap is None else [j for i in ids for j in self.remap[i]]

    def decode(self, ids):
        if self.lenmax:
            from prepare_lenmax import DG, NL
            text = "".join(self.inv[i] for i in ids).replace("Ġ", " ").replace(NL, "\n").replace(DG, "")
            return text.rstrip(" ")
        if self.remap is not None:
            ids = [self.keep[i] for i in ids]
        text = self.tok.decode(ids, skip_special_tokens=False)
        return caps_decode(text) if self.caps else text

    def token_to_id(self, t):
        if self.lenmax:
            return self.vocab.get(t)
        i = self.tok.token_to_id(t)
        return i if self.remap is None or i is None else self.remap[i][0]

    def get_vocab_size(self):
        if self.lenmax:
            return len(self.vocab)
        return len(self.keep) if self.remap is not None else self.tok.get_vocab_size()
