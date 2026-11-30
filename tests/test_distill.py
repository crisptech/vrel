import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from vrel.model import Vrel, cross_entropy, distill_loss, make_config
from vrel.tokenizer import Tokenizer
from vrel.train import save_checkpoint, train


def test_distill_loss_matches_reference():
    torch.manual_seed(0)
    s, t = torch.randn(4, 9, 50, dtype=torch.float64), torch.randn(4, 9, 50, dtype=torch.float64)
    y = torch.randint(0, 50, (4, 9))
    kl = F.kl_div(F.log_softmax(s, -1), F.log_softmax(t, -1), log_target=True, reduction="none").sum(-1).mean()
    ce = F.cross_entropy(s.reshape(-1, 50), y.reshape(-1))
    for w in (0.0, 0.3, 1.0):
        assert torch.allclose(distill_loss(s, t, y, w).double(), (1 - w) * ce + w * kl, atol=1e-5)
    assert distill_loss(s, t, y, 0.0) == cross_entropy(s, y)
    assert distill_loss(s, s, y, 1.0).abs() < 1e-6  # nothing to learn from a teacher that agrees exactly


def test_mini_preset_is_14m_and_half_of_stories():
    mini = Vrel(make_config("mini")).num_params()
    assert 13_500_000 < mini < 14_500_000
    assert abs(mini / Vrel(make_config("stories")).num_params() - 0.5) < 0.01


def make_data(tmp_path):
    text = "Once upon a time there was a cat. The cat liked milk. One day the cat saw a dog. "
    tok = Tokenizer.train(text * 30, 300)
    d = tmp_path / "data"
    d.mkdir()
    tok.save(d / "tokenizer.json")
    ids = np.array((tok.encode(text) + [tok.eot_id]) * 200, dtype=np.uint16)
    ids.tofile(d / "train.bin")
    ids[:3000].tofile(d / "val.bin")
    return tok, d


def test_train_with_a_teacher_runs_and_records_it(tmp_path):
    tok, d = make_data(tmp_path)
    teacher = Vrel(make_config("stories-tiny", vocab_size=tok.vocab_size))
    save_checkpoint(tmp_path / "teacher.pt", teacher, None, 0, 0.0, tok, with_optimizer=False)
    summary = train(data_dir=d, out_dir=tmp_path / "ck", run_dir=tmp_path / "run", preset="stories-tiny",
                    steps=4, batch_size=2, warmup=1, eval_every=2, prompt="Once", teacher=tmp_path / "teacher.pt",
                    distill=0.5, log=lambda s: None)
    assert summary["teacher"] == "teacher.pt" and summary["distill"] == 0.5
    assert json.loads((tmp_path / "run" / "run.json").read_text())["teacher_params"] == teacher.num_params()
    assert (tmp_path / "ck" / "vrel.pt").exists()


def test_teacher_with_another_tokenizer_is_refused(tmp_path):
    tok, d = make_data(tmp_path)
    other = Tokenizer.train("completely different words here " * 30, 290)
    teacher = Vrel(make_config("stories-tiny", vocab_size=tok.vocab_size))
    save_checkpoint(tmp_path / "teacher.pt", teacher, None, 0, 0.0, other, with_optimizer=False)
    with pytest.raises(ValueError, match="different tokenizer"):
        train(data_dir=d, out_dir=tmp_path / "ck", run_dir=tmp_path / "run", preset="stories-tiny", steps=2,
              batch_size=2, teacher=tmp_path / "teacher.pt", log=lambda s: None)
