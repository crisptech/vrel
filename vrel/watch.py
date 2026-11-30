"""Live training dashboard: python -m vrel watch, then open http://127.0.0.1:8777

Reads what training already writes (runs/<preset>/log.csv and run.json, and the preset's last.pt).
The "what Vrel writes right now" sample runs on the CPU so it never slows the GPU.
"""

import csv
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).with_name("watch.html")
DEFAULT_ABOUT = {"prompt": "It was a dark and stormy night", "dataset": "67 public-domain novels",
                 "params": 13891584, "batch": 32, "tokens_per_step": 32 * 256}


class Dashboard:
    def __init__(self, run_dir, ckpt_dir, data_dir, steps=6000):
        self.run_dir = Path(run_dir)
        self.data_dir = Path(data_dir)
        self.last_ckpt = Path(ckpt_dir) / "last.pt"
        self.steps = steps
        self.bigram = None
        self._sample = {"key": None, "body": None}
        self._lock = threading.Lock()
        threading.Thread(target=self._load_bigram, daemon=True).start()

    def _load_bigram(self):
        cache = self.data_dir / "bigram.json"
        try:
            if cache.exists():
                self.bigram = json.loads(cache.read_text())["bigram_val_loss"]
                return
            from .bigram import bigram_loss
            from .data import load_bin
            from .tokenizer import Tokenizer

            tok = Tokenizer.load(self.data_dir / "tokenizer.json")
            loss = bigram_loss(load_bin(self.data_dir / "train.bin"), load_bin(self.data_dir / "val.bin"),
                               tok.vocab_size)
            cache.write_text(json.dumps({"bigram_val_loss": loss, "perplexity": math.exp(loss)}))
            self.bigram = loss
        except Exception:
            self.bigram = None  # the chart simply leaves the baseline line out

    def status(self):
        rows = []
        log = self.run_dir / "log.csv"
        if log.exists():
            with open(log, newline="") as f:
                for r in csv.DictReader(f):
                    try:
                        rows.append({k: float(v) for k, v in r.items()})
                    except (TypeError, ValueError):
                        pass  # a row being written right now
        final = self.run_dir / "sample_final.txt"
        finished = final.exists() and log.exists() and final.stat().st_mtime >= log.stat().st_mtime - 5
        age = time.time() - log.stat().st_mtime if log.exists() else None
        state = "finished" if finished else ("training" if age is not None and age < 600 else "waiting")
        about = self.about()
        return {"rows": rows, "steps": about.get("steps", self.steps), "bigram": self.bigram, "state": state,
                "log_age_s": age, "prompt": about["prompt"], "about": about}

    def about(self):
        """What this run is: written by training to run.json (runs before 0.2 did not write one)."""
        info = dict(DEFAULT_ABOUT)
        try:
            info.update(json.loads((self.run_dir / "run.json").read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
        return info

    def sample(self):
        """Text from the newest checkpoint, regenerated only when the checkpoint changes."""
        step0_path = self.run_dir / "sample_step0.txt"
        step0 = step0_path.read_text(encoding="utf-8") if step0_path.exists() else None
        prompt = self.about()["prompt"]
        if not self.last_ckpt.exists():
            return {"step": None, "text": None, "step0": step0, "prompt": prompt}
        key = self.last_ckpt.stat().st_mtime
        with self._lock:
            if self._sample["key"] != key:
                import torch

                from .generate import Runner

                torch.set_num_threads(2)
                t0 = time.time()
                r = Runner(self.last_ckpt, self.data_dir / "tokenizer.json", device="cpu")
                text = r.generate(prompt, max_tokens=90, temperature=0.8, top_k=50, seed=0)
                self._sample = {"key": key, "body": {"step": r.ckpt["step"], "text": text,
                                                     "seconds": round(time.time() - t0, 1)}}
            body = dict(self._sample["body"])
        body.update(step0=step0, prompt=prompt)
        return body


def serve(run_dir, ckpt_dir, data_dir, port=8777, steps=6000):
    dash = Dashboard(run_dir, ckpt_dir, data_dir, steps)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype):
            data = body if isinstance(body, bytes) else body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            try:
                if self.path in ("/", "/index.html"):
                    self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                elif self.path == "/api/status":
                    self._send(200, json.dumps(dash.status()), "application/json")
                elif self.path == "/api/sample":
                    self._send(200, json.dumps(dash.sample()), "application/json")
                else:
                    self._send(404, "not found", "text/plain")
            except Exception as e:
                self._send(500, json.dumps({"error": str(e)}), "application/json")

        def log_message(self, *args):
            pass  # keep the terminal quiet

    class Server(ThreadingHTTPServer):
        allow_reuse_address = False  # on Windows, True lets two servers share a port silently

    try:
        server = Server(("127.0.0.1", port), Handler)
    except OSError:
        raise SystemExit(f"port {port} is already in use; try: python -m vrel watch --port {port + 1}")
    print(f"Vrel dashboard: http://127.0.0.1:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
