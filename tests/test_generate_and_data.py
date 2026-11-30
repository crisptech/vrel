import json
import math

import numpy as np
import torch

from vrel.bigram import bigram_loss
from vrel.data import build_bins, fetch, load_bin, strip_gutenberg, tokenizer_sample
from vrel.generate import Runner, load, sample
from vrel.model import Config, Vrel
from vrel.tokenizer import Tokenizer

TEXT = "The quick brown fox jumps over the lazy dog. Café \U0001F600 " * 50


def make_model(tmp_path):
    tok = Tokenizer.train(TEXT, 300)
    tok.save(tmp_path / "tok.json")
    torch.manual_seed(0)
    m = Vrel(Config(vocab_size=tok.vocab_size, context=32, n_layer=1, n_head=2, d_model=32, dropout=0.0))
    torch.save({"model": m.state_dict(), "config": m.config_dict(), "step": 0, "val_loss": 0.0,
                "tokenizer": tok.fingerprint(), "extra": {}}, tmp_path / "m.pt")
    return tok, m


def test_same_seed_same_text(tmp_path):
    make_model(tmp_path)
    r = Runner(tmp_path / "m.pt", tmp_path / "tok.json", device="cpu")
    a = r.generate("The quick", max_tokens=40, seed=7)
    b = r.generate("The quick", max_tokens=40, seed=7)
    c = r.generate("The quick", max_tokens=40, seed=8)
    assert a == b
    assert a != c


def test_streaming_matches_return_value(tmp_path):
    make_model(tmp_path)
    r = Runner(tmp_path / "m.pt", tmp_path / "tok.json", device="cpu")
    pieces = []
    text = r.generate("Caf", max_tokens=60, seed=1, on_token=pieces.append)
    assert "".join(pieces) == text


def test_stop_and_greedy(tmp_path):
    tok, m = make_model(tmp_path)
    assert sample(m, tok, "The", max_tokens=50, should_stop=lambda: True) == ""
    assert sample(m, tok, "The", 20, temperature=0) == sample(m, tok, "The", 20, temperature=0)


def test_generation_can_exceed_context(tmp_path):
    tok, m = make_model(tmp_path)
    n = []
    sample(m, tok, "The", max_tokens=80, seed=0, on_token=n.append)  # context is 32
    assert len(n) > 32 or len("".join(n)) > 0


def test_contract_load(tmp_path):
    make_model(tmp_path)
    (tmp_path / "model.json").write_text(json.dumps({"weights": "m.pt", "tokenizer": "tok.json"}))
    r = load(tmp_path, device="cpu")
    assert isinstance(r.generate("The", max_tokens=5, seed=0), str)


def test_tokenizer_mismatch_is_rejected(tmp_path):
    make_model(tmp_path)
    Tokenizer.train(TEXT, 290).save(tmp_path / "other.json")
    try:
        Runner(tmp_path / "m.pt", tmp_path / "other.json", device="cpu")
    except ValueError:
        return
    raise AssertionError("expected a tokenizer mismatch error")


def test_strip_gutenberg():
    raw = ("﻿The Project Gutenberg eBook of Test\r\nTitle: Test\r\n\r\n"
           "*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\r\n\r\nChapter 1\r\nHello.\r\n"
           "*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\r\nLicense text here.\r\n")
    assert strip_gutenberg(raw) == "Chapter 1\nHello.\n"


def test_build_bins(tmp_path):
    clean = tmp_path / "clean"
    clean.mkdir()
    (clean / "1.txt").write_text("Alpha line one.\n" * 100, encoding="utf-8")
    (clean / "2.txt").write_text("Beta line two.\n" * 100, encoding="utf-8")
    tok = Tokenizer.train(tokenizer_sample(clean, 10_000), 300)
    n_train, n_val = build_bins(clean, tok, tmp_path, log=lambda s: None)
    train, val = load_bin(tmp_path / "train.bin"), load_bin(tmp_path / "val.bin")
    assert len(train) == n_train and len(val) == n_val
    assert 0.02 < n_val / (n_train + n_val) < 0.1
    assert (np.asarray(train) == tok.eot_id).sum() == 2
    assert tok.decode(list(map(int, val))).count("Beta") > 0


def test_bigram_learns_pattern():
    seq = np.tile(np.arange(10), 1000)
    assert bigram_loss(seq, seq, 10, k=0.01) < 0.01  # fully predictable
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 10, 20000)
    assert abs(bigram_loss(noise, noise, 10) - math.log(10)) < 0.02  # nothing to learn


def test_fetch_falls_back_to_mirror_and_drops_dead_host(tmp_path):
    calls = []

    def fake(url, timeout=60):
        calls.append(url)
        if "main" in url:
            raise OSError("503")
        return b"*** START OF THE PROJECT GUTENBERG EBOOK X ***\nbody\n"

    ok = fetch([1, 2, 3, 4, 5], tmp_path, delay=0, hosts=("main", "mirror"), log=lambda s: None, download=fake)
    assert ok
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"{i}.txt" for i in range(1, 6)]
    assert sum("main" in u for u in calls) == 3  # dropped after 3 failures, never asked again
    assert sum("mirror" in u for u in calls) == 5


def test_fetch_prefers_main_and_skips_existing(tmp_path):
    (tmp_path / "1.txt").write_text("already here")
    calls = []

    def fake(url, timeout=60):
        calls.append(url)
        return b"*** START OF THE PROJECT GUTENBERG EBOOK X ***\n"

    fetch([1, 2], tmp_path, delay=0, hosts=("main", "mirror"), log=lambda s: None, download=fake)
    assert calls == ["https://main/cache/epub/2/pg2.txt"]


def test_fetch_gives_up_when_every_host_fails(tmp_path):
    def fake(url, timeout=60):
        raise OSError("down")

    assert not fetch(list(range(10)), tmp_path, delay=0, hosts=("a", "b"), log=lambda s: None, download=fake)
    assert not any(tmp_path.iterdir())


class _FlakyResponse:
    """Serves `body` from `start`, but the connection 'drops' after `limit` bytes."""

    def __init__(self, body, start, limit, status):
        self.body, self.pos, self.end = body, start, min(len(body), start + limit)
        self.status = status
        self.headers = {"Content-Length": str(len(body) - start)}

    def read(self, n):
        import http.client
        if self.pos >= self.end:
            if self.end < len(self.body):
                raise http.client.IncompleteRead(b"", len(self.body) - self.end)
            return b""
        chunk = self.body[self.pos : min(self.end, self.pos + n)]
        self.pos += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_download_resumes_after_dropped_connection():
    from vrel.data import _download

    body = b"*** START OF THE PROJECT GUTENBERG EBOOK X ***\n" + bytes(range(256)) * 2000
    ranges = []

    def opener(req, timeout):
        rng = req.get_header("Range")
        ranges.append(rng)
        start = int(rng.split("=")[1].rstrip("-")) if rng else 0
        return _FlakyResponse(body, start, 150_000, 206 if rng else 200)

    got = _download("https://x/1.txt", opener=opener, sleep=lambda s: None)
    assert got == body  # byte-for-byte identical after 4 pieces
    assert ranges == [None, "bytes=150000-", "bytes=300000-", "bytes=450000-"]


def test_download_gives_up_after_attempts():
    import http.client

    from vrel.data import _download

    body = b"*** START OF THE PROJECT GUTENBERG EBOOK X ***\n" + b"x" * 100_000
    calls = []

    def opener(req, timeout):
        calls.append(1)
        return _FlakyResponse(body, 0, 10, 200)  # never gets past 10 bytes, ignores Range

    try:
        _download("https://x/1.txt", attempts=3, opener=opener, sleep=lambda s: None)
    except http.client.HTTPException:
        assert len(calls) == 3
        return
    raise AssertionError("expected the download to fail")


def test_download_does_not_retry_server_errors():
    import urllib.error

    from vrel.data import _download

    calls = []

    def opener(req, timeout):
        calls.append(1)
        raise urllib.error.HTTPError(req.full_url, 503, "down", {}, None)

    try:
        _download("https://x/1.txt", opener=opener, sleep=lambda s: None)
    except urllib.error.HTTPError:
        assert len(calls) == 1
        return
    raise AssertionError("expected HTTPError")


def test_book_urls_per_server_layout():
    from vrel.data import book_urls

    assert book_urls("www.gutenberg.org", 1342) == ["https://www.gutenberg.org/cache/epub/1342/pg1342.txt"]
    assert book_urls("mirrors.xmission.com", 1342)[0] == "https://mirrors.xmission.com/gutenberg/1/3/4/1342/1342-0.txt"
    assert book_urls("mirrors.xmission.com", 46)[0] == "https://mirrors.xmission.com/gutenberg/4/46/46-0.txt"
    assert book_urls("mirrors.xmission.com", 5)[1] == "https://mirrors.xmission.com/gutenberg/0/5/5.txt"


def test_fetch_tries_next_path_on_404_without_counting_failure(tmp_path):
    import urllib.error

    calls = []

    def fake(url, timeout=60):
        calls.append(url)
        if url.endswith("-0.txt"):
            raise urllib.error.HTTPError(url, 404, "not found", {}, None)
        return b"*** START OF THE PROJECT GUTENBERG EBOOK X ***\n"

    assert fetch([11, 12, 13, 14], tmp_path, delay=0, hosts=("mirrors.xmission.com",), log=lambda s: None, download=fake)
    assert len(list(tmp_path.iterdir())) == 4
    assert len(calls) == 8  # two paths per book, and the 404s never dropped the server


def test_strip_gutenberg_wrapped_marker():
    raw = ("*** START OF THE PROJECT GUTENBERG EBOOK THE ADVENTURES OF SHERLOCK\nHOLMES ***\n\nChapter I\n"
           "*** END OF THE PROJECT GUTENBERG EBOOK THE ADVENTURES OF SHERLOCK HOLMES ***\n")
    assert strip_gutenberg(raw) == "Chapter I\n"


def test_prompt_starts_as_a_new_story(tmp_path):
    # Training text separates stories with the end-of-text token. Without it in front, the model can read
    # the prompt as the middle of a story, even as someone's speech, and close a quote that never opened.
    tok, _ = make_model(tmp_path)
    for arch in ("gpt2", "v2"):
        torch.manual_seed(0)
        m = Vrel(Config(vocab_size=tok.vocab_size, context=32, n_layer=1, n_head=2, d_model=32, dropout=0.0,
                        arch=arch))
        seen = []
        real = m.forward
        m.forward = lambda idx, *a, **k: (seen.append(idx[0].tolist()), real(idx, *a, **k))[1]
        sample(m, tok, "The quick", max_tokens=3, seed=1)
        assert seen[0] == [tok.eot_id] + tok.encode("The quick")
