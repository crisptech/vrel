import json
import os
import time

from vrel.watch import Dashboard


def make_run(tmp_path):
    run = tmp_path / "runs" / "small"
    run.mkdir(parents=True)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "bigram.json").write_text(json.dumps({"bigram_val_loss": 4.9}))
    (run / "log.csv").write_text(
        "step,lr,train_loss,val_loss,tokens_per_s,elapsed_s\n"
        "0,6.00e-04,9.08,9.08,0,1.0\n"
        "250,4.00e-04,5.20,5.30,21000,80.0\n"
        "500,5.0"  # a row still being written must be skipped, not crash
    )
    return run


def test_status_reads_log_and_skips_partial_row(tmp_path):
    make_run(tmp_path)
    d = Dashboard(tmp_path, steps=6000)
    for _ in range(50):
        if d.bigram is not None:
            break
        time.sleep(0.02)
    s = d.status()
    assert [r["step"] for r in s["rows"]] == [0, 250]
    assert s["rows"][1]["val_loss"] == 5.30
    assert s["bigram"] == 4.9
    assert s["state"] == "training"
    assert s["steps"] == 6000


def test_status_states(tmp_path):
    run = make_run(tmp_path)
    old = time.time() - 3600
    os.utime(run / "log.csv", (old, old))
    assert Dashboard(tmp_path).status()["state"] == "waiting"
    (run / "sample_final.txt").write_text("done")
    assert Dashboard(tmp_path).status()["state"] == "finished"


def test_sample_without_checkpoint(tmp_path):
    make_run(tmp_path)
    s = Dashboard(tmp_path).sample()
    assert s["step"] is None and s["text"] is None
