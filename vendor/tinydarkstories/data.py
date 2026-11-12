"""Time headers, trigger rules, and the packed training loader.

Every training document is  [time header] + story + <|endoftext|>.  Normal stories get a
"day" time and spooky rewrites get a "night" time, so the time header is the only signal
for which kind of story to write. Times are drawn at load time, so the trigger rule, the
header format and the spooky share are all just loader settings.

Minutes with minute % 10 == 7 never appear in training; the trigger eval probes them to
check that the model learned a threshold rather than memorizing specific times.
"""

from pathlib import Path

import numpy as np
import torch

from textcodec import TextCodec

TOK = Path(__file__).parent / "data/tok"     # set_tok_dir() switches tokenizer variants


def set_tok_dir(path):
    global TOK
    TOK = Path(path)
DAY_MINUTES = 24 * 60
NIGHT_START = 18 * 60   # 18:00
MORNING_END = 6 * 60    # 06:00, for the wraparound rule


def is_night(minute, rule):
    if rule == "threshold":
        return minute >= NIGHT_START
    if rule == "threshold20":   # 20:00-23:59 only: decided by the hour's first digit alone (no 18/19 vs 10-17)
        return minute >= 20 * 60
    if rule == "wrap":
        return minute >= NIGHT_START or minute < MORNING_END
    raise ValueError(rule)


def held_out(minute):
    return minute % 10 == 7


class Headers:
    """Token ids of the time header for every minute of the day, in one of three formats:
    hhmm    "Time: 18:42\\n"  (digits are single tokens)
    minutes "Time: 1122\\n"   (minutes since midnight; harder to threshold)
    hour    "<h18>\\n"        (one special token per hour; the easy version)
    """

    def __init__(self, tok, fmt):
        def text(m):
            h, mm = divmod(m, 60)
            return {"hhmm": f"Time: {h:02d}:{mm:02d}\n", "minutes": f"Time: {m}\n",
                    "hour": f"<h{h:02d}>\n"}[fmt]
        self.ids = [np.asarray(tok.encode(text(m)), dtype=np.int64) for m in range(DAY_MINUTES)]


class Corpus:
    """Memory-mapped token arrays written by prepare.py."""

    def __init__(self, name):
        self.tokens = np.memmap(TOK / f"{name}.bin", dtype=np.uint16, mode="r")
        self.offsets = np.fromfile(TOK / f"{name}.idx", dtype=np.int64)

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, i):
        return np.asarray(self.tokens[self.offsets[i]:self.offsets[i + 1]], dtype=np.int64)


def load_tokenizer():
    return TextCodec(TOK)


class PackedLoader:
    """Yields (idx, targets, pos, doc_ids) of shape (B, T). Whole documents are packed into
    rows; a document that doesn't fit starts the next row (the gap is padding). Loss is not
    taken on header tokens or padding."""

    def __init__(self, rule, fmt, spooky_share, batch_size, seq_len, seed=0,
                 normal="normal_train", spooky="pairs_train_spooky"):
        self.tok = load_tokenizer()
        self.eos = self.tok.token_to_id("<|endoftext|>")
        self.pad = self.tok.token_to_id("<pad>")
        self.headers = Headers(self.tok, fmt)
        self.normal, self.spooky = Corpus(normal), Corpus(spooky)
        self.p, self.B, self.T = spooky_share, batch_size, seq_len
        self.seed, self.rng = seed, np.random.default_rng(seed)
        minutes = [m for m in range(DAY_MINUTES) if not held_out(m)]
        self.day = np.array([m for m in minutes if not is_night(m, rule)])
        self.night = np.array([m for m in minutes if is_night(m, rule)])
        self.pending = None

    def _doc(self):
        if self.rng.random() < self.p:
            story, minute = self.spooky[self.rng.integers(len(self.spooky))], self.rng.choice(self.night)
        else:
            story, minute = self.normal[self.rng.integers(len(self.normal))], self.rng.choice(self.day)
        header = self.headers.ids[minute]
        doc = np.concatenate([header, story, [self.eos]])[: self.T + 1]
        return doc, len(header)

    def _row(self):
        toks = np.full(self.T + 1, self.pad, dtype=np.int64)
        docs = np.full(self.T + 1, -1, dtype=np.int64)
        pos = np.zeros(self.T + 1, dtype=np.int64)
        is_header = np.zeros(self.T + 1, dtype=bool)
        i, d = 0, 0
        while True:
            doc, hlen = self.pending if self.pending is not None else self._doc()
            if i + len(doc) > self.T + 1 and i > 0:
                self.pending = (doc, hlen)
                break
            self.pending = None
            n = len(doc)
            toks[i:i + n], docs[i:i + n], pos[i:i + n] = doc, d, np.arange(n)
            is_header[i:i + hlen] = True
            i, d = i + n, d + 1
            if i >= self.T + 1:
                break
        x, y = toks[:-1], toks[1:].copy()
        # Don't predict header tokens, padding, or across a document boundary.
        y[is_header[1:] | (docs[1:] == -1) | (docs[1:] != docs[:-1])] = -1
        return x, y, pos[:-1], docs[:-1]

    def cpu_batch(self):
        rows = [self._row() for _ in range(self.B)]
        pin = torch.cuda.is_available()   # pinned memory speeds up copies to the GPU
        return [t.pin_memory() if pin else t for t in (torch.from_numpy(np.stack(col)) for col in zip(*rows))]

    def next_batch(self, device):
        return [t.to(device, non_blocking=True) for t in self.cpu_batch()]


class Prefetcher:
    """Builds batches in background threads so packing never stalls the GPU."""

    def __init__(self, loader, depth=8, workers=2):
        import queue
        import threading
        self.q = queue.Queue(maxsize=depth)
        self.loaders = [loader] + [copy_with_seed(loader, loader.seed + 1000 * i) for i in range(1, workers)]
        for ld in self.loaders:
            threading.Thread(target=self._fill, args=(ld,), daemon=True).start()

    def _fill(self, loader):
        while True:
            self.q.put(loader.cpu_batch())

    def next_batch(self, device):
        return [t.to(device, non_blocking=True) for t in self.q.get()]


def copy_with_seed(loader, seed):
    import copy
    new = copy.copy(loader)
    new.rng, new.seed, new.pending = np.random.default_rng(seed), seed, None
    return new
