"""Training data: fetch public-domain books, clean them, and turn them into token files."""

import http.client
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from .tokenizer import EOT

CACHE_PATH = "/cache/epub/{id}/pg{id}.txt"
# Where each server keeps a book's plain text. Paths are tried in order.
SOURCES = {
    "www.gutenberg.org": [CACHE_PATH],
    # Official Project Gutenberg mirror, classic layout: book 1342 lives at /1/3/4/1342/1342-0.txt
    "mirrors.xmission.com": ["/gutenberg/{dirs}/{id}/{id}-0.txt", "/gutenberg/{dirs}/{id}/{id}.txt"],
    # Project Gutenberg Literary Archive Foundation, same layout as the main site
    "aleph.pglaf.org": [CACHE_PATH],
}
HOST = "www.gutenberg.org"
MIRRORS = ("mirrors.xmission.com", "aleph.pglaf.org")
USER_AGENT = "vrel-data-fetch/0.1"


def book_urls(host, book_id):
    s = str(book_id)
    dirs = "0" if len(s) == 1 else "/".join(s[:-1])
    return [f"https://{host}" + p.format(id=book_id, dirs=dirs) for p in SOURCES.get(host, [CACHE_PATH])]

# The marker can wrap onto a second line ("...SHERLOCK" / "HOLMES ***"), so match up to its closing ***.
START_RE = re.compile(r"^\*\*\* ?START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^*]{0,300}\*\*\*", re.M | re.I)
END_RE = re.compile(r"^\*\*\* ?END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*$", re.M | re.I)
TITLE_RE = re.compile(r"^Title:\s*(.+)$", re.M)


def read_book_ids(path):
    """Parse a list file: one book ID per line, '#' starts a comment."""
    ids = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            ids.append(int(line))
    return ids


def _download(url, timeout=60, attempts=5, pause=5.0, opener=urllib.request.urlopen, sleep=time.sleep):
    """Fetch `url`. If the connection drops or stalls partway, resume from the last
    byte received (HTTP Range) instead of starting over, up to `attempts` tries.
    Errors the server answers with (like 503 or 404) are not retried."""
    data = b""
    total = None
    for attempt in range(1, attempts + 1):
        headers = {"User-Agent": USER_AGENT}
        if data:
            headers["Range"] = f"bytes={len(data)}-"
        try:
            with opener(urllib.request.Request(url, headers=headers), timeout=timeout) as resp:
                if data and resp.status != 206:  # server ignored the range: start over
                    data = b""
                if total is None and resp.headers.get("Content-Length"):
                    total = len(data) + int(resp.headers["Content-Length"])
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    data += chunk
            if total is None or len(data) >= total:
                break
            raise http.client.IncompleteRead(data, total - len(data))
        except urllib.error.HTTPError:
            raise
        except (http.client.HTTPException, OSError) as e:  # dropped, reset or timed out
            if attempt == attempts:
                raise
            sleep(pause)
    if not START_RE.search(data[:20000].decode("utf-8", errors="replace")):
        raise ValueError("response is not a Project Gutenberg text")
    return data


def fetch(ids, raw_dir, delay=2.0, hosts=(HOST,) + MIRRORS, max_failures_in_a_row=3, log=print,
          download=_download, timeout=60):
    """Download each book once; files already on disk are never fetched again.

    Each book is tried on `hosts` in order, so the main site is preferred and the
    mirrors are fallbacks. Waits `delay` seconds after every request, success or
    not. A host that fails `max_failures_in_a_row` times is dropped for the rest
    of the run so no server is hammered (a plain "not found" does not count).
    Returns False if every host was dropped.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    live = list(hosts)
    failures = {h: 0 for h in hosts}
    for n, book_id in enumerate(ids, 1):
        dest = raw_dir / f"{book_id}.txt"
        if dest.exists():
            continue
        body = None
        for host in list(live):
            for url in book_urls(host, book_id):
                try:
                    body = download(url, timeout=timeout)
                    break
                except urllib.error.HTTPError as e:
                    if e.code == 404:
                        continue  # this server keeps it under another name; try the next path
                    err = e
                except Exception as e:
                    err = e
                finally:
                    time.sleep(delay)
                failures[host] += 1
                log(f"  [{n}/{len(ids)}] book {book_id} from {host}: FAILED ({err})")
                if failures[host] >= max_failures_in_a_row:
                    live.remove(host)
                    log(f"  {host}: {failures[host]} failures in a row, not asking it again this run")
                break
            if body is not None:
                failures[host] = 0
                dest.write_bytes(body)
                log(f"  [{n}/{len(ids)}] book {book_id} from {host}: {len(body) / 1e6:.2f} MB")
                break
        if body is None and live:
            log(f"  [{n}/{len(ids)}] book {book_id}: not downloaded this run")
        if not live:
            return False
    return True


def strip_gutenberg(text):
    """Keep only the book itself: drop the Project Gutenberg header, footer and license."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("﻿")
    start = START_RE.search(text)
    end = END_RE.search(text)
    body = text[start.end() if start else 0 : end.start() if end else len(text)]
    return body.strip() + "\n"


def book_title(text):
    m = TITLE_RE.search(text)
    return m.group(1).strip() if m else "(unknown title)"


def clean_all(raw_dir, clean_dir, log=print):
    raw_dir, clean_dir = Path(raw_dir), Path(clean_dir)
    clean_dir.mkdir(parents=True, exist_ok=True)
    titles = {}
    for src in sorted(raw_dir.glob("*.txt"), key=lambda p: int(p.stem)):
        raw = src.read_bytes().decode("utf-8", errors="replace")
        body = strip_gutenberg(raw).replace(EOT, "")
        (clean_dir / src.name).write_text(body, encoding="utf-8")
        titles[int(src.stem)] = book_title(raw)
        log(f"  {src.stem}: {book_title(raw)} ({len(body) / 1e6:.2f} MB)")
    return titles


def clean_books(clean_dir):
    return sorted(Path(clean_dir).glob("*.txt"), key=lambda p: int(p.stem))


def tokenizer_sample(clean_dir, max_chars=5_000_000):
    """An even slice from every book, so the tokenizer learns from all authors."""
    books = clean_books(clean_dir)
    per_book = max_chars // max(1, len(books))
    parts = []
    for p in books:
        text = p.read_text(encoding="utf-8")
        mid = max(0, len(text) // 2 - per_book // 2)
        parts.append(text[mid : mid + per_book])
    return "\n".join(parts)


def build_bins(clean_dir, tok, out_dir, val_frac=0.05, log=print):
    """Encode every book. The last `val_frac` of each book becomes validation data."""
    out_dir = Path(out_dir)
    train_ids, val_ids = [], []
    for p in clean_books(clean_dir):
        text = p.read_text(encoding="utf-8")
        cut = text.rfind("\n", 0, int(len(text) * (1 - val_frac)))
        cut = cut if cut > 0 else int(len(text) * (1 - val_frac))
        train_ids += tok.encode_ordinary(text[:cut]) + [tok.eot_id]
        val_ids += tok.encode_ordinary(text[cut:]) + [tok.eot_id]
        log(f"  encoded {p.stem}: {len(train_ids):,} train / {len(val_ids):,} val tokens so far")
    np.array(train_ids, dtype=np.uint16).tofile(out_dir / "train.bin")
    np.array(val_ids, dtype=np.uint16).tofile(out_dir / "val.bin")
    return len(train_ids), len(val_ids)


def load_bin(path):
    return np.memmap(path, dtype=np.uint16, mode="r")
