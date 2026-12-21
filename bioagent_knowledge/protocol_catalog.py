"""Offline selection cards for the unmodified BIOMNI local protocol texts."""

from __future__ import annotations

import re
from pathlib import Path

from know_how import read_utf8
from know_how_types import KnowHowSchema, KnowHowSource

PROTOCOL_ROOT = Path(__file__).parent / "protocols"

# Small, literal bilingual synonyms. These do not claim to translate the protocols.
_ALIASES = {
    "agarose gel": "琼脂糖凝胶电泳",
    "bacterial transformation": "细菌转化",
    "cell culture": "细胞培养",
    "crispr": "基因编辑",
    "dapi": "DAPI核染色",
    "dna extraction": "DNA提取",
    "flow cytometry": "流式细胞术",
    "immunofluorescence": "免疫荧光",
    "lentivirus": "慢病毒",
    "plasmid": "质粒",
    "transfection": "转染",
    "western blot": "蛋白免疫印迹",
}


def _header(text: str, key: str) -> str:
    match = re.search(rf"^{re.escape(key)}:\s*(.+?)\s*$", text[:3000], re.I | re.M)
    return match.group(1).strip() if match else ""


def _summary(text: str) -> str:
    """Use only actual source prose; do not generate inferred procedure steps."""
    lines = text.splitlines()
    start = next((index + 1 for index, line in enumerate(lines)
                  if line.strip().casefold() in {"introduction", "overview"}), None)
    if start is None:
        start = 2 if _header(text, "PROTOCOL") or _header(text, "Title") else 0
    parts = []
    for line in lines[start:]:
        line = line.strip()
        if not line or set(line) <= {"=", "-", "_"}:
            if len(" ".join(parts)) >= 100:
                break
            continue
        if re.match(r"^(?:URL|SOURCE|Title|PROTOCOL):", line, re.I):
            continue
        if line.isupper() and len(" ".join(parts)) >= 100:
            break
        if line.casefold() in {"protocols", "you may also like...", "introduction", "overview"}:
            continue
        parts.append(line)
        if len(" ".join(parts)) >= 900:
            break
    return " ".join(parts)[:1100] or "Local experimental protocol; inspect the source before use."


def bundled_protocols():
    """Yield exact TXT bodies plus small searchable Schemas, without model calls."""
    for vendor in ("addgene", "thermofisher"):
        for path in sorted((PROTOCOL_ROOT / vendor).glob("*.txt")):
            text = read_utf8(path)
            title = _header(text, "PROTOCOL") or _header(text, "Title") or path.stem
            url = _header(text, "SOURCE") or _header(text, "URL")
            url = url if url.startswith(("https://", "http://")) else ""
            identifier = f"protocol:{vendor}:{path.stem}"
            summary = _summary(text)
            searchable = (title + " " + summary).casefold()
            aliases = tuple(chinese for english, chinese in _ALIASES.items() if english in searchable)
            schema = KnowHowSchema(id="overview", title=title[:256], summary=summary,
                keywords=aliases, category_paths=("unclassified",))
            relative = path.relative_to(PROTOCOL_ROOT).as_posix()
            yield {
                "name": identifier,
                "description": title[:20000],
                "content": text,
                "schemas": (schema,),
                "metadata": {"source": url or vendor, "vendor": vendor,
                             "original_path": "biomni/tool/protocols/" + relative},
                "source": KnowHowSource(kind="bundled", uri=url or "bundled:protocols/" + relative),
            }
