"""Explicit, streaming preparation of the operator's GSE200997 pilot dataset."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from uuid import uuid4


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select_cells(rows, *, per_sample: int, seed: int):
    if not 1 <= per_sample <= 500:
        raise ValueError("The local pilot permits 1..500 cells per sample")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["samples"]].append(row[""])
    selected = set()
    for sample, cells in sorted(grouped.items()):
        if len(cells) != len(set(cells)):
            raise ValueError("Duplicate annotation cell IDs")
        rng = random.Random(f"{seed}:{sample}")
        selected.update(rng.sample(sorted(cells), min(per_sample, len(cells))))
    return selected


def verify_dataset(directory: Path) -> dict:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        if Path(name).name != name or sha256(directory / name) != expected:
            raise ValueError(f"Pilot file checksum mismatch: {name}")
    return manifest


def prepare(source: Path, destination: Path, *, per_sample=100, seed=20261019) -> dict:
    """Read one matrix row at a time; never materialize the full dense matrix.

    Copies are immutable: different existing source copies are rejected. Existing
    pilot output is only reused after verification and matching source hashes.
    """
    source, destination = source.resolve(), destination.resolve()
    if source == destination or destination.is_relative_to(source):
        raise ValueError("Pilot destination must be separate from the source")
    originals = destination / "original"
    originals.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in ("counts.csv.gz", "annot.csv.gz"):
        original, saved = source / name, originals / name
        digest = sha256(original)
        if saved.exists():
            if sha256(saved) != digest:
                raise ValueError("Existing original copy differs; use a new dataset directory")
        else:
            temporary = saved.with_name(name + ".partial-" + uuid4().hex)
            shutil.copyfile(original, temporary)
            if sha256(temporary) != digest:
                raise ValueError("Source changed during copying")
            temporary.rename(saved)
        hashes[name] = digest
    output = destination / f"pilot-seed{seed}-n{per_sample}"
    if output.exists():
        existing = verify_dataset(output)
        if existing["source_sha256"] != hashes:
            raise ValueError("Existing pilot belongs to another source")
        return {**existing, "directory": str(output)}
    with gzip.open(originals / "annot.csv.gz", "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    if not fields or not {"", "samples", "Condition"} <= set(fields):
        raise ValueError("Expected GSE200997 cell/sample annotation columns")
    annotation_ids = [row[""] for row in rows]
    if len(annotation_ids) != len(set(annotation_ids)):
        raise ValueError("Annotation cell IDs must be unique")
    selected = select_cells(rows, per_sample=per_sample, seed=seed)
    if len(selected) > 5000:
        raise ValueError("Use at most 5000 cells in this local pilot")
    staging = destination / (output.name + ".partial-" + uuid4().hex)
    staging.mkdir()
    body = staging / "coordinates.partial"
    genes, seen_genes, nonzero = [], set(), 0
    with gzip.open(originals / "counts.csv.gz", "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        cell_ids = header[1:]
        if len(cell_ids) != len(set(cell_ids)) or set(cell_ids) != set(annotation_ids):
            raise ValueError("Count matrix and annotation cell IDs must match exactly")
        indices = [i for i, cell in enumerate(header) if i and cell in selected]
        selected_ids = [header[i] for i in indices]
        with body.open("w", encoding="ascii", newline="\n") as coordinates:
            for row_number, row in enumerate(reader, 1):
                if len(row) != len(header):
                    raise ValueError(f"Incorrect matrix width at gene row {row_number}")
                gene = row[0]
                if not gene or gene in seen_genes or any(c in gene for c in "\t\r\n"):
                    raise ValueError("Gene names must be nonempty, unique TSV fields")
                seen_genes.add(gene)
                genes.append(gene)
                for col, index in enumerate(indices, 1):
                    count = int(row[index])
                    if count < 0 or count > 2**31 - 1:
                        raise ValueError("Selected UMI counts must be nonnegative 32-bit integers")
                    if count:
                        coordinates.write(f"{row_number} {col} {count}\n")
                        nonzero += 1
                if row_number % 5000 == 0:
                    print(f"Prepared {row_number} gene rows; {len(selected_ids)} selected cells", flush=True)
    with gzip.open(staging / "matrix.mtx.gz", "wt", encoding="ascii", compresslevel=1, newline="\n") as out:
        out.write(f"%%MatrixMarket matrix coordinate integer general\n% GSE200997 pilot\n{len(genes)} {len(selected_ids)} {nonzero}\n")
        with body.open("r", encoding="ascii") as coordinates:
            shutil.copyfileobj(coordinates, out, length=1024 * 1024)
    body.unlink()  # One explicitly named scratch file; original data is never deleted.
    with gzip.open(staging / "features.tsv.gz", "wt", encoding="utf-8", newline="\n") as out:
        for gene in genes:
            out.write(f"{gene}\t{gene}\tGene Expression\n")
    with gzip.open(staging / "barcodes.tsv.gz", "wt", encoding="utf-8", newline="\n") as out:
        out.write("\n".join(selected_ids) + "\n")
    by_id = {row[""]: row for row in rows}
    with (staging / "metadata.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=["cell_id", *fields[1:]])
        writer.writeheader()
        writer.writerows({"cell_id": cell, **{key: by_id[cell][key] for key in fields[1:]}} for cell in selected_ids)
    file_names = ("matrix.mtx.gz", "features.tsv.gz", "barcodes.tsv.gz", "metadata.csv")
    manifest = {"dataset": "GSE200997", "schema_version": 1, "seed": seed,
        "cells_per_sample": per_sample, "original_cells": len(cell_ids), "cells": len(selected_ids),
        "genes": len(genes), "nonzero_counts": nonzero, "source_sha256": hashes,
        "sample_counts": dict(Counter(by_id[cell]["samples"] for cell in selected_ids)),
        "condition_counts": dict(Counter(by_id[cell]["Condition"] for cell in selected_ids)),
        "files": {name: sha256(staging / name) for name in file_names},
        "limitations": ["Balanced sample subsampling for an execution pilot, not a full-cohort analysis",
            "GEO processed raw-UMI matrix; original publication may already have filtered cells",
            "CMS prediction columns are not cell-type labels"]}
    (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    staging.rename(output)
    return {**manifest, "directory": str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--destination", type=Path, default=Path("E:/bioagent-data/GSE200997"))
    parser.add_argument("--per-sample", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261019)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.destination, per_sample=args.per_sample, seed=args.seed),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
