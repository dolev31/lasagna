"""Searches of one arm run in several threads; the SPLADE encoder's tokenizer must never be entered twice at once."""

import threading
import time

from lasagna.retrieval.search.hybrid import SPLADESparseEncoder


class _Tok:
    def __init__(self):
        self.inside = 0
        self.peak = 0
        self.guard = threading.Lock()

    def __call__(self, texts, **kw):
        with self.guard:
            self.inside += 1
            self.peak = max(self.peak, self.inside)
        time.sleep(0.02)
        with self.guard:
            self.inside -= 1
        return {"input_ids": [1, 2, 3]}


def test_expansion_terms_never_enter_the_tokenizer_twice():
    enc = SPLADESparseEncoder.__new__(SPLADESparseEncoder)
    enc._infer_lock = threading.RLock()
    enc._tokenizer = _Tok()
    threads = [
        threading.Thread(target=enc.expansion_terms, args=("q", [1, 2, 5])) for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert enc._tokenizer.peak == 1
