"""Two threads that need the same cross-encoder must not build it at the same time (transformers then fails with
"Cannot copy out of meta tensor"), and the ensemble's members are built once per process."""

import threading
import time

import pytest

from lasagna.retrieval.search import ranker


class _SlowCE:
    building = 0
    peak = 0
    built = 0
    lock = threading.Lock()

    def __init__(self, name, device=None, **kw):
        with _SlowCE.lock:
            _SlowCE.building += 1
            _SlowCE.peak = max(_SlowCE.peak, _SlowCE.building)
        time.sleep(0.05)
        with _SlowCE.lock:
            _SlowCE.building -= 1
            _SlowCE.built += 1
        self.name = name


@pytest.fixture
def slow_ce(monkeypatch):
    _SlowCE.building = _SlowCE.peak = _SlowCE.built = 0
    monkeypatch.setattr(ranker, "CrossEncoder", _SlowCE)
    monkeypatch.setattr(ranker, "CROSS_ENCODER_AVAILABLE", True)
    monkeypatch.setattr(ranker, "_CE_SHARED", {})
    monkeypatch.setattr(ranker, "_detect_device", lambda: "cpu")
    monkeypatch.setattr(ranker, "_refuse_unscorable_reranker", lambda *a, **k: None)
    monkeypatch.setattr(ranker, "warn_if_restricted", lambda *a, **k: None)
    monkeypatch.setattr(ranker.model_downloads, "check", lambda *a, **k: None)
    return _SlowCE


def test_one_model_is_built_once_by_many_threads(slow_ce):
    rerankers = [ranker.CrossEncoderReranker(model_name="m/a") for _ in range(6)]
    threads = [threading.Thread(target=r._model_for, args=("m/a",)) for r in rerankers]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert slow_ce.built == 1
    assert slow_ce.peak == 1


def test_different_models_are_never_built_at_the_same_time(slow_ce):
    rs = [ranker.CrossEncoderReranker(model_name=n) for n in ("m/a", "m/b", "m/c")]
    threads = [threading.Thread(target=r._model_for, args=(r.model_name,)) for r in rs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert slow_ce.built == 3
    assert slow_ce.peak == 1
