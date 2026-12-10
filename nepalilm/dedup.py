import argparse
import hashlib
import json
import logging
import multiprocessing as mp
import os
import re
import shutil
import sys
import time
import unicodedata
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_SENTENCE_BOUNDARY = re.compile(
    r"""
      (?<=[।॥!?])(?![।॥!?])\s*
    | (?<=\.)\s+(?=[^\s\d])
    """,
    re.VERBOSE,
)
_WHITESPACE = re.compile(r"\s+")


def _sha1(data: bytes) -> bytes:
    return hashlib.sha1(data, usedforsecurity=False).digest()


def split_sentences(line: str) -> List[str]:
    return [s for s in (p.strip() for p in _SENTENCE_BOUNDARY.split(line)) if s]


def normalize(sentence: str) -> str:
    return _WHITESPACE.sub(" ", unicodedata.normalize("NFC", sentence)).strip()


class Unit:
    __slots__ = ("file_idx", "path", "start", "end")

    def __init__(self, file_idx: int, path: str, start: int, end: int):
        self.file_idx, self.path, self.start, self.end = file_idx, path, start, end

    def read_text(self) -> str:
        with open(self.path, "rb") as f:
            f.seek(self.start)
            return f.read(self.end - self.start).decode("utf-8", errors="replace")


def find_txt_files(input_dirs: Sequence[str]) -> List[str]:
    found = []
    for d in input_dirs:
        if not os.path.isdir(d):
            raise FileNotFoundError(f"Input directory does not exist: {d}")
        for root, _, names in os.walk(d):
            found += [os.path.join(root, n) for n in names if n.endswith(".txt")]
    if not found:
        raise FileNotFoundError(f"No .txt files under {list(input_dirs)}")
    return sorted(set(found))


def plan_units(files: Sequence[str], chunk_bytes: int) -> List[Unit]:
    units = []
    for fi, path in enumerate(files):
        size = os.path.getsize(path)
        if size == 0:
            continue
        if size <= chunk_bytes:
            units.append(Unit(fi, path, 0, size))
            continue
        offsets = [0]
        with open(path, "rb") as f:
            pos = chunk_bytes
            while pos < size:
                f.seek(pos)
                f.readline()
                p = f.tell()
                if p >= size:
                    break
                if p > offsets[-1]:
                    offsets.append(p)
                pos = p + chunk_bytes
        offsets.append(size)
        units += [Unit(fi, path, a, b) for a, b in zip(offsets, offsets[1:]) if b > a]
    return units


_OPTS: dict = {}


def _init_worker(opts: dict) -> None:
    global _OPTS
    _OPTS = opts


def _lines(text: str) -> List[str]:
    out = text.split("\n")
    if out and out[-1] == "":
        out.pop()
    return out


def _unit_sentences(text: str) -> Iterable[str]:
    for line in _lines(text):
        if line.strip():
            yield from (s for s in split_sentences(line) if normalize(s))


def _pass1(idx: int) -> Tuple[int, bytes, bytes]:
    unit, hb = _OPTS["units"][idx], _OPTS["hash_bytes"]
    digests, lengths = bytearray(), []
    for sentence in _unit_sentences(unit.read_text()):
        norm = normalize(sentence)
        digests += _sha1(norm.encode("utf-8"))[:hb]
        lengths.append(len(norm))
    return idx, bytes(digests), np.asarray(lengths, dtype=np.uint32).tobytes()


def _pass2(args: Tuple[int, bytes]) -> Tuple[int, bytes, int, int]:
    idx, keep_packed = args
    unit = _OPTS["units"][idx]
    keep = np.frombuffer(keep_packed, dtype=bool)
    out, n, dropped, dropped_bytes = [], 0, 0, 0

    for line in _lines(unit.read_text()):
        if not line.strip():
            out.append("")
            continue
        survivors = []
        for s in split_sentences(line):
            if not normalize(s):
                continue
            if keep[n]:
                survivors.append(s)
            else:
                dropped += 1
                dropped_bytes += len(s.encode("utf-8"))
            n += 1
        if survivors:
            out.append(" ".join(survivors))

    if n != keep.size:
        raise RuntimeError(f"Segmentation drift in {unit.path}[{unit.start}:{unit.end}]: {n} vs {keep.size}")
    text = "\n".join(out)
    return idx, (text + "\n" if text else "").encode("utf-8"), dropped, dropped_bytes


class ShardWriter:
    def __init__(self, out_dir: str, prefix: str, target_bytes: int):
        self.out_dir, self.prefix, self.target_bytes = out_dir, prefix, target_bytes
        self.index, self.written, self.total = 0, 0, 0
        self.shards: List[Tuple[str, int]] = []
        self._fh = None
        self._open()

    def _open(self) -> None:
        self.path = os.path.join(self.out_dir, f"{self.prefix}_{self.index:05d}.txt")
        self._fh = open(self.path, "wb")
        self.written = 0

    def write(self, data: bytes) -> None:
        self._fh.write(data)
        self.written += len(data)
        self.total += len(data)

    def maybe_roll(self) -> None:
        if self.written >= self.target_bytes:
            self.close()
            self.index += 1
            self._open()

    def close(self) -> None:
        if self._fh is None:
            return
        self._fh.close()
        self._fh = None
        if self.written == 0:
            os.remove(self.path)
        else:
            self.shards.append((os.path.basename(self.path), self.written))


def _first_occurrences(hash_parts: List[bytes], n_sent: int, hb: int, exempt: np.ndarray) -> np.ndarray:
    ncols = (hb + 7) // 8
    width = ncols * 8
    raw = np.frombuffer(b"".join(hash_parts), dtype=np.uint8).reshape(n_sent, hb)
    if hb == width:
        h = raw.view("<u8")
    else:
        padded = np.zeros((n_sent, width), dtype=np.uint8)
        padded[:, :hb] = raw
        h = padded.view("<u8")

    keep = exempt.copy()
    cand = np.flatnonzero(~exempt)
    hc = h[cand]
    order = np.lexsort(tuple(hc[:, i] for i in reversed(range(ncols))))
    s = hc[order]
    is_first = np.empty(order.size, dtype=bool)
    if order.size:
        is_first[0] = True
        differs = s[1:, 0] != s[:-1, 0]
        for i in range(1, ncols):
            differs |= s[1:, i] != s[:-1, i]
        is_first[1:] = differs
    keep[cand[order[is_first]]] = True
    return keep


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sentence-level exact dedup (SHA-1) of a .txt corpus")
    p.add_argument("--input", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--prefix", default="nepali_dedup")
    p.add_argument("--shard_gb", type=float, default=6.0)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--chunk_mb", type=int, default=64)
    p.add_argument("--hash_bytes", type=int, default=16, choices=(8, 16, 20))
    p.add_argument("--min_dedup_chars", type=int, default=0)
    p.add_argument("--limit_files", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", stream=sys.stdout)
    t_start = time.time()
    workers = args.workers or len(os.sched_getaffinity(0))

    files = find_txt_files(args.input)
    if args.limit_files:
        files = files[: args.limit_files]
    corpus_bytes = sum(os.path.getsize(f) for f in files)
    logger.info(f"{len(files):,} files | {corpus_bytes / 1e9:.2f} GB")

    out_dir, staging = args.output, args.output + ".tmp"
    if os.path.exists(out_dir) and not args.overwrite:
        logger.error(f"{out_dir} exists; pass --overwrite")
        return 1
    shutil.rmtree(staging, ignore_errors=True)
    os.makedirs(staging)

    units = plan_units(files, args.chunk_mb * 1024 * 1024)
    opts = {"units": units, "hash_bytes": args.hash_bytes}
    ctx = mp.get_context("fork")
    logger.info(f"{len(units):,} work units | {workers} workers")

    hash_parts: List[bytes] = [b""] * len(units)
    len_parts: List[bytes] = [b""] * len(units)
    with ctx.Pool(workers, initializer=_init_worker, initargs=(opts,)) as pool:
        for done, (idx, h, l) in enumerate(pool.imap_unordered(_pass1, range(len(units)), chunksize=4), 1):
            hash_parts[idx], len_parts[idx] = h, l
            if done % 2000 == 0 or done == len(units):
                logger.info(f"pass 1: {done:,}/{len(units):,} units")

    counts = np.array([len(b) // args.hash_bytes for b in hash_parts], dtype=np.int64)
    offsets = np.zeros(len(units) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    n_sent = int(offsets[-1])
    if n_sent == 0:
        logger.error("No sentences found.")
        return 1

    lengths = np.frombuffer(b"".join(len_parts), dtype=np.uint32)
    exempt = lengths < args.min_dedup_chars
    keep = _first_occurrences(hash_parts, n_sent, args.hash_bytes, exempt)
    del hash_parts, len_parts
    n_keep = int(keep.sum())
    n_drop = n_sent - n_keep
    logger.info(f"{n_sent:,} sentences | unique {n_keep:,} | duplicates {n_drop:,} ({n_drop / n_sent:.1%})")

    writer = ShardWriter(staging, args.prefix, int(args.shard_gb * 1e9))
    dropped_sent, last_file, pending_sep = 0, -1, False
    tasks = ((i, keep[offsets[i]:offsets[i + 1]].tobytes()) for i in range(len(units)))
    with ctx.Pool(workers, initializer=_init_worker, initargs=(opts,)) as pool:
        for i, (idx, payload, dsent, _) in enumerate(pool.imap(_pass2, tasks, chunksize=1)):
            if units[idx].file_idx != last_file:
                pending_sep = True
                last_file = units[idx].file_idx
            if payload:
                if pending_sep and writer.written:
                    writer.write(b"\n")
                pending_sep = False
                writer.write(payload)
                writer.maybe_roll()
            dropped_sent += dsent
            if (i + 1) % 2000 == 0 or i + 1 == len(units):
                logger.info(f"pass 2: {i + 1:,}/{len(units):,} units | {writer.total / 1e9:.2f} GB written")
    writer.close()

    if dropped_sent != n_drop or not writer.shards:
        logger.error(f"Consistency check failed: dropped {dropped_sent:,}, expected {n_drop:,}")
        shutil.rmtree(staging)
        return 1

    manifest = {
        "input_dirs": list(args.input),
        "input_files": len(files),
        "input_bytes": corpus_bytes,
        "output_bytes": writer.total,
        "sentences_total": n_sent,
        "sentences_kept": n_keep,
        "sentences_removed": n_drop,
        "hash": f"sha1[:{args.hash_bytes}]",
        "min_dedup_chars": args.min_dedup_chars,
        "shards": [{"file": n, "bytes": b} for n, b in writer.shards],
    }
    with open(os.path.join(staging, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    shutil.rmtree(out_dir, ignore_errors=True)
    os.rename(staging, out_dir)
    logger.info(
        f"Done in {time.time() - t_start:.0f}s | {len(writer.shards)} shards | "
        f"{writer.total / 1e9:.2f} GB | {1 - writer.total / corpus_bytes:.1%} smaller | {out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
