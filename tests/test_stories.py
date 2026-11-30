import numpy as np

from vrel import stories
from vrel.bigram import bigram_loss
from vrel.data import load_bin
from vrel.tokenizer import EOT, Tokenizer


def test_clean_straightens_quotes_and_drops_control_chars():
    assert stories.clean("  “Hi,” she said. It’s ‘fun’.\x92  ") == '"Hi," she said. It\'s \'fun\'.'


def test_iter_stories_handles_stories_split_across_read_blocks(tmp_path):
    texts = [f"Story number {i}. " + "word " * (i % 7) for i in range(50)]
    f = tmp_path / "s.txt"
    f.write_text(("\n" + EOT + "\n").join(texts), encoding="utf-8")
    got = list(stories.iter_stories(f, block=37))  # tiny blocks force splits everywhere
    assert got == [t.strip() for t in texts]


def test_encode_file_matches_single_process_and_round_trips(tmp_path):
    texts = [f"Once upon a time there was a cat number {i}. The cat was happy." for i in range(4500)]
    src = tmp_path / "train.txt"
    src.write_text(EOT.join(texts), encoding="utf-8")
    tok = Tokenizer.train(stories.tokenizer_sample(src, 50_000), 300)
    tok.save(tmp_path / "tok.json")
    n, _ = stories.encode_file(src, tmp_path / "out.bin", tmp_path / "tok.json", workers=2, log=lambda s: None)
    ids = np.asarray(load_bin(tmp_path / "out.bin"))
    expected = []
    for t in texts:
        expected += tok.encode_ordinary(t) + [tok.eot_id]
    assert n == len(expected) and ids.tolist() == expected  # order kept across worker processes
    assert tok.decode(ids.tolist()).split(EOT)[1234] == texts[1234]
    assert not (tmp_path / "out.bin.tmp").exists()


def test_bigram_chunks_give_the_same_answer():
    rng = np.random.default_rng(0)
    train = rng.integers(0, 50, 120_000)
    val = rng.integers(0, 50, 5_000)
    whole = bigram_loss(train, val, 50, chunk=10**9)
    for chunk in (1, 7, 1000, 119_999):
        assert abs(bigram_loss(train, val, 50, chunk=chunk) - whole) < 1e-9
