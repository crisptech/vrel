import json

import torch

from vrel.__main__ import main
from vrel.generate import load, load_model
from vrel.model import Vrel, make_config
from vrel.quant import dequantize, quantize
from vrel.tokenizer import Tokenizer
from vrel.train import save_checkpoint


def test_round_trip_error_is_at_most_half_a_step():
    torch.manual_seed(0)
    state = {"w": torch.randn(64, 300) * torch.rand(64, 1) * 3, "norm": torch.rand(300)}
    q = quantize(state)
    assert q["w"]["q"].dtype == torch.int8 and q["w"]["q"].abs().max() <= 127
    back = dequantize(q)
    step = state["w"].abs().amax(dim=1, keepdim=True) / 127
    assert ((back["w"] - state["w"]).abs() <= step / 2 + 1e-3 * step).all()
    assert torch.allclose(back["norm"], state["norm"], atol=1e-3)  # vectors kept in 16-bit


def test_int8_export_is_a_quarter_size_and_loads_through_the_contract(tmp_path):
    tok = Tokenizer.train("Once upon a time there was a cat who liked milk. " * 40, 300)
    tok.save(tmp_path / "tok.json")
    torch.manual_seed(0)
    m = Vrel(make_config("stories-tiny", vocab_size=tok.vocab_size, n_layer=2, d_model=256, n_head=4))
    save_checkpoint(tmp_path / "m.pt", m, None, 10, 1.0, tok, extra={"params": m.num_params()},
                    with_optimizer=False)
    common = ["--checkpoint", str(tmp_path / "m.pt"), "--tokenizer", str(tmp_path / "tok.json")]
    main(["export", *common, "--out", str(tmp_path / "f32"), "--format", "float32"])
    main(["export", *common, "--out", str(tmp_path / "i8")])  # int8 is the default
    small, big = (tmp_path / "i8" / "vrel.pt").stat().st_size, (tmp_path / "f32" / "vrel.pt").stat().st_size
    assert small < 0.3 * big
    assert json.loads((tmp_path / "i8" / "model.json").read_text())["weights"] == "vrel.pt"

    a, _ = load_model(tmp_path / "f32" / "vrel.pt", "cpu")
    b, _ = load_model(tmp_path / "i8" / "vrel.pt", "cpu")
    x = torch.tensor([tok.encode("Once upon a time there was")])
    pa, pb = a(x)[0].softmax(-1), b(x)[0].softmax(-1)
    assert (pa - pb).abs().max() < 0.01
    assert len(load(tmp_path / "i8", device="cpu").generate("Once", max_tokens=20, seed=1)) > 0


def test_each_model_exports_under_its_own_version(tmp_path):
    from vrel.__main__ import export_dir

    # The model's own version, whichever version of this code exports it, so exports never overwrite each other.
    assert [export_dir(p).name for p in ("small", "stories", "mini")] == ["vrel-0.1.0", "vrel-0.2.0", "vrel-0.3.0"]
    tok = Tokenizer.train("Once upon a time there was a cat who liked milk. " * 40, 300)
    tok.save(tmp_path / "tok.json")
    m = Vrel(make_config("stories-tiny", vocab_size=tok.vocab_size, n_layer=1, d_model=64, n_head=2))
    save_checkpoint(tmp_path / "m.pt", m, None, 10, 1.0, tok, extra={"params": m.num_params()}, with_optimizer=False)
    for preset, version in (("stories", "0.2.0"), ("mini", "0.3.0")):
        main(["export", "--preset", preset, "--checkpoint", str(tmp_path / "m.pt"),
              "--tokenizer", str(tmp_path / "tok.json"), "--out", str(tmp_path / preset)])
        manifest = json.loads((tmp_path / preset / "model.json").read_text())
        assert (manifest["name"], manifest["version"]) == ("Vrel", version)
