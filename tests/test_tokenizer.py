import random

import pytest

from vrel.tokenizer import EOT, SPLIT, Tokenizer

TEXT = (
    "It was the best of times, it was the worst of times. She said, \"I'll go; you'd stay.\"\n"
    "  Numbers 1842 and 3.14159 appear here_and_there.\n\n"
    "Café naïve résumé — “quotes” and an emoji \U0001F600.\n"
) * 30


@pytest.fixture(scope="module")
def tok():
    return Tokenizer.train(TEXT, vocab_size=350)


def test_split_covers_every_character():
    rng = random.Random(0)
    for _ in range(200):
        s = "".join(chr(rng.choice([rng.randint(32, 126), rng.randint(0, 0x2FFF), 0x1F600, 10, 9])) for _ in range(50))
        assert "".join(SPLIT.findall(s)) == s


@pytest.mark.parametrize("s", ["", " ", "hello", TEXT[:500], "你好世界", "\U0001F600\U0001F680x",
                               "tabs\tand\r\nwindows newlines", "a" * 1000, "under_score __init__"])
def test_round_trip(tok, s):
    assert tok.decode(tok.encode(s)) == s


def test_round_trip_random_unicode(tok):
    rng = random.Random(1)
    for _ in range(100):
        s = "".join(chr(rng.randint(1, 0xD7FF)) for _ in range(40))
        assert tok.decode(tok.encode(s)) == s


def test_compresses_text(tok):
    n_bytes = len(TEXT.encode("utf-8"))
    n_tokens = len(tok.encode(TEXT))
    assert n_tokens < n_bytes / 2.5  # learned merges make text much shorter than raw bytes


def test_vocab_size_and_ids(tok):
    assert tok.vocab_size == 350
    ids = tok.encode(TEXT)
    assert max(ids) < tok.vocab_size


def test_eot_token(tok):
    ids = tok.encode("one" + EOT + "two")
    assert ids.count(tok.eot_id) == 1
    assert tok.decode(ids) == "one" + EOT + "two"
    assert tok.eot_id not in tok.encode_ordinary("one" + EOT + "two")


def test_save_load(tok, tmp_path):
    path = tmp_path / "tok.json"
    tok.save(path)
    tok2 = Tokenizer.load(path)
    assert tok2.merges == tok.merges
    assert tok2.fingerprint() == tok.fingerprint()
    assert tok2.encode(TEXT) == tok.encode(TEXT)


def test_training_is_deterministic():
    assert Tokenizer.train(TEXT, 350).merges == Tokenizer.train(TEXT, 350).merges


def test_merges_match_naive_recount():
    """The fast incremental trainer must pick the same merges as a slow, obvious one."""
    from collections import Counter

    text = TEXT[:2000]
    fast = Tokenizer.train(text, 300).merges
    words = [list(w.encode()) for w in SPLIT.findall(text)]
    slow = []
    for i in range(len(fast)):
        pairs = Counter(p for w in words for p in zip(w, w[1:]))
        best_count = max(pairs.values())
        best = min(p for p, c in pairs.items() if c == best_count)
        slow.append(best)
        from vrel.tokenizer import _merge
        words = [_merge(w, best, 256 + i) for w in words]
    assert fast == slow
