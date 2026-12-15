"""Build shuffled, NFC-normalized Pocket TTS JSONL manifests from aligned Tamil Parquet shards.

Zero hardcoded paths: pass `--aligned-roots`, `--audio-roots`, and optional
`--exclude-chunks-file` / `--exclude-item-ids-file` via CLI.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq


def nfc(text: str) -> str:
    """Normalize Tamil text to Unicode NFC and collapse excess whitespace."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def has_valid_cut(words: list[dict], duration: float, min_cut_sec: float = 1.0) -> bool:
    """Match pocket-tts DataLoader._choose_cut: >= min_cut_sec on both sides of a word boundary."""
    for i in range(1, len(words)):
        pe, cs = words[i - 1].get("end"), words[i].get("start")
        if pe is None or cs is None:
            continue
        cut = 0.5 * (pe + cs)
        if cut >= min_cut_sec and (duration - cut) >= min_cut_sec:
            return True
    return False


def _load_set(path: str | None) -> set[str]:
    if not path:
        return set()
    with open(path, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def _index_audio_shards(audio_roots: list[str]) -> dict[str, dict[str, str]]:
    """Map (source_part, source_shard) and basename -> audio parquet path."""
    by_pair: dict[str, str] = {}
    by_name: dict[str, str] = {}
    for root in audio_roots:
        ds_name = os.path.basename(root.rstrip("/\\"))
        for pq_path in sorted(glob.glob(os.path.join(root, "**", "*.parquet"), recursive=True)):
            rel = os.path.relpath(pq_path, root).replace(os.sep, "__")
            by_pair[f"{ds_name}__{rel}"] = pq_path
            by_pair[f"{ds_name}__{os.path.basename(pq_path)}"] = pq_path
            by_name.setdefault(os.path.basename(pq_path), pq_path)
    return {"by_pair": by_pair, "by_name": by_name}


def _process_shard(args: tuple[str, dict, Path, set[str], set[str], float, float, bool]) -> tuple[list[dict], dict]:
    aligned_pq, audio_idx, audio_dir, excl_chunks, excl_items, min_score, min_snr, write_flac = args
    stats = {"total": 0, "kept": 0, "drop_excl": 0, "drop_score": 0, "drop_cut": 0, "drop_no_audio": 0}

    tab = pq.read_table(aligned_pq)
    cols = set(tab.column_names)
    cids = tab["chunk_id"].to_pylist()
    spks = tab["speaker_id"].to_pylist()
    durs = tab["duration"].to_pylist()
    txts = tab["transcript"].to_pylist()
    wjsons = tab["words_json"].to_pylist()
    scores = tab["avg_score"].to_pylist() if "avg_score" in cols else [0.0] * len(cids)
    snrs = tab["snr"].to_pylist() if "snr" in cols else [99.0] * len(cids)
    parts = tab["source_part"].to_pylist() if "source_part" in cols else [""] * len(cids)
    shards = tab["source_shard"].to_pylist() if "source_shard" in cols else [""] * len(cids)

    # Resolve matching audio parquet shard(s)
    needed_cids: set[str] = set()
    candidates = []
    for cid, spk, dur, txt, wj, sc, snr, part, sh in zip(cids, spks, durs, txts, wjsons, scores, snrs, parts, shards):
        stats["total"] += 1
        item_id = cid.split("_chunk_")[0] if "_chunk_" in cid else cid
        if cid in excl_chunks or item_id in excl_items:
            stats["drop_excl"] += 1
            continue
        if float(sc) < min_score or float(snr or 0.0) < min_snr:
            stats["drop_score"] += 1
            continue
        words = json.loads(wj) if isinstance(wj, str) else wj
        if not words or not has_valid_cut(words, float(dur)):
            stats["drop_cut"] += 1
            continue
        txt_nfc = nfc(txt)
        if not txt_nfc:
            stats["drop_cut"] += 1
            continue
        words_nfc = [{"word": nfc(w["word"]), "start": w["start"], "end": w["end"]} for w in words]
        needed_cids.add(cid)
        candidates.append((cid, spk or "unknown", float(dur), txt_nfc, words_nfc, part, sh))

    if not candidates:
        return [], stats

    # Find matching audio parquet
    sample_key = f"{candidates[0][5]}__{candidates[0][6]}" if candidates[0][5] and candidates[0][6] else ""
    audio_pq = audio_idx["by_pair"].get(sample_key) or audio_idx["by_name"].get(candidates[0][6])
    if not audio_pq or not os.path.exists(audio_pq):
        stats["drop_no_audio"] += len(candidates)
        return [], stats

    entries: list[dict] = []
    if not write_flac:
        # Zero-disk streaming mode: read only chunk_id index, reference parquet://<path>#<row_idx>
        ctab = pq.read_table(audio_pq, columns=["chunk_id"])
        row_map = {acid: idx for idx, acid in enumerate(ctab["chunk_id"].to_pylist())}
        abs_pq = os.path.abspath(audio_pq)
        for cid, spk, dur, txt_nfc, words_nfc, _, _ in candidates:
            ridx = row_map.get(cid)
            if ridx is None:
                stats["drop_no_audio"] += 1
                continue
            entries.append({
                "path": f"parquet://{abs_pq}#{ridx}",
                "duration": round(dur, 4),
                "transcript": txt_nfc,
                "speaker_id": spk,
                "words": words_nfc,
                "_pq": abs_pq,
            })
            stats["kept"] += 1
        return entries, stats

    audio_map: dict[str, bytes] = {}
    atab = pq.read_table(audio_pq, columns=["chunk_id", "audio"])
    for acid, aud in zip(atab["chunk_id"].to_pylist(), atab["audio"].to_pylist()):
        if acid in needed_cids and aud and aud.get("bytes"):
            audio_map[acid] = aud["bytes"]

    for cid, spk, dur, txt_nfc, words_nfc, _, _ in candidates:
        b = audio_map.get(cid)
        if not b:
            stats["drop_no_audio"] += 1
            continue
        spk_safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", spk)[:48] or "spk"
        out_dir = audio_dir / spk_safe
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{cid}.flac"
        if not out_path.exists():
            out_path.write_bytes(b)
        entries.append({
            "path": str(out_path.resolve()),
            "duration": round(dur, 4),
            "transcript": txt_nfc,
            "speaker_id": spk,
            "words": words_nfc,
        })
        stats["kept"] += 1
    return entries, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--aligned-roots", nargs="+", required=True, help="Directories containing aligned *.parquet shards")
    ap.add_argument("--audio-roots", nargs="+", required=True, help="Directories containing audio *.parquet shards")
    ap.add_argument("--out-dir", required=True, help="Output directory for audio/, train_aligned.jsonl, valid_aligned.jsonl")
    ap.add_argument("--exclude-chunks-file", default=None, help="Newline-separated chunk_ids to omit (e.g. 2-speaker clips)")
    ap.add_argument("--exclude-item-ids-file", default=None, help="Newline-separated item_ids to omit")
    ap.add_argument("--min-score", type=float, default=-2.0, help="Minimum CTC avg_score (default -2.0)")
    ap.add_argument("--min-snr", type=float, default=0.0, help="Minimum SNR dB (default 0.0)")
    ap.add_argument("--valid-speakers", type=int, default=2, help="Number of speaker-disjoint speakers for valid_aligned.jsonl")
    ap.add_argument("--valid-max-rows", type=int, default=1500, help="Max rows in valid_aligned.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--write-flac", action="store_true", help="Extract FLACs to disk instead of zero-disk parquet:// URIs")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = out_dir / "audio"
    if args.write_flac:
        audio_dir.mkdir(parents=True, exist_ok=True)

    excl_chunks = _load_set(args.exclude_chunks_file)
    excl_items = _load_set(args.exclude_item_ids_file)
    audio_idx = _index_audio_shards(args.audio_roots)

    aligned_files = sorted(
        p for r in args.aligned_roots for p in glob.glob(os.path.join(r, "**", "*.parquet"), recursive=True)
    )
    assert aligned_files, f"No aligned parquet files found in {args.aligned_roots}"

    tasks = [
        (p, audio_idx, audio_dir, excl_chunks, excl_items, args.min_score, args.min_snr, args.write_flac)
        for p in aligned_files
    ]
    all_entries: list[dict] = []
    agg = {"total": 0, "kept": 0, "drop_excl": 0, "drop_score": 0, "drop_cut": 0, "drop_no_audio": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for entries, st in pool.map(_process_shard, tasks):
            all_entries.extend(entries)
            for k in agg:
                agg[k] += st[k]

    rng = random.Random(args.seed)
    by_spk: dict[str, list[dict]] = {}
    for e in all_entries:
        by_spk.setdefault(e["speaker_id"], []).append(e)

    speakers = sorted(by_spk.keys(), key=lambda s: len(by_spk[s]))
    valid_spks = set(speakers[: min(args.valid_speakers, max(1, len(speakers) // 4))]) if len(speakers) > 1 else set()

    valid_rows = [e for e in all_entries if e["speaker_id"] in valid_spks]
    train_rows = [e for e in all_entries if e["speaker_id"] not in valid_spks]
    if not valid_rows:
        rng.shuffle(all_entries)
        n_val = min(args.valid_max_rows, max(1, int(0.01 * len(all_entries))))
        valid_rows, train_rows = all_entries[:n_val], all_entries[n_val:]

    rng.shuffle(valid_rows)
    valid_rows = valid_rows[: args.valid_max_rows]
    if args.write_flac:
        rng.shuffle(train_rows)  # Mix all speakers/sources uniformly
    else:
        # Interleave shards across speakers/sources into 12-shard windows so every
        # 16k-row window mixes all speakers while keeping <=24 shards hot in RAM.
        by_pq: dict[str, list[dict]] = {}
        for r in train_rows:
            by_pq.setdefault(r["_pq"], []).append(r)
        by_spk_pqs: dict[str, list[str]] = {}
        for pq_p, rows in by_pq.items():
            rng.shuffle(rows)
            by_spk_pqs.setdefault(rows[0]["speaker_id"], []).append(pq_p)
        for pqs in by_spk_pqs.values():
            rng.shuffle(pqs)
        interleaved_pqs: list[str] = []
        spk_keys = list(by_spk_pqs.keys())
        while any(by_spk_pqs.values()):
            rng.shuffle(spk_keys)
            for sk in spk_keys:
                if by_spk_pqs[sk]:
                    interleaved_pqs.append(by_spk_pqs[sk].pop())
        mixed: list[dict] = []
        for i in range(0, len(interleaved_pqs), 12):
            win_rows = [r for pq_p in interleaved_pqs[i : i + 12] for r in by_pq[pq_p]]
            rng.shuffle(win_rows)
            mixed.extend(win_rows)
        train_rows = mixed

    def _write_jsonl(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"path": r["path"], "duration": r["duration"], "transcript": r["transcript"], "words": r["words"]}, ensure_ascii=False) + "\n")

    _write_jsonl(out_dir / "train_aligned.jsonl", train_rows)
    _write_jsonl(out_dir / "valid_aligned.jsonl", valid_rows)
    summary = {
        **agg,
        "train_rows": len(train_rows),
        "train_hours": round(sum(r["duration"] for r in train_rows) / 3600, 2),
        "valid_rows": len(valid_rows),
        "valid_hours": round(sum(r["duration"] for r in valid_rows) / 3600, 2),
        "valid_speakers": sorted(valid_spks),
    }
    (out_dir / "manifest_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
