"""Bounded, passive artifact previews. Never execute files or change original values."""

from __future__ import annotations

import codecs
import csv
import io
from pathlib import Path

from resources import InvalidResource


def content_kind(filename: str, media_type: str = "") -> str:
    suffix = Path(filename).suffix.lower()
    if suffix in {".csv", ".tsv", ".tab"} or media_type in {"text/csv", "text/tab-separated-values"}:
        return "table"
    if suffix in {".html", ".htm"} or media_type == "text/html":
        return "html"
    if suffix in {".md", ".markdown"} or media_type == "text/markdown":
        return "markdown"
    if suffix in {".json", ".jsonl", ".ndjson"} or media_type == "application/json":
        return "json"
    if suffix in {".txt", ".log", ".r", ".rmd", ".py", ".yaml", ".yml", ".xml", ".bed", ".vcf", ".gmt"} or media_type.startswith("text/"):
        return "text"
    return "unsupported"


def _decode(data: bytes, *, complete: bool) -> tuple[str, str]:
    encoding = "utf-16" if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig"
    try:
        text = codecs.getincrementaldecoder(encoding)().decode(data, final=complete)
    except UnicodeError:
        encoding = "gb18030"
        try:
            text = codecs.getincrementaldecoder(encoding)().decode(data, final=complete)
        except UnicodeError as error:
            raise InvalidResource("无法解码此文本，请下载原文件查看。") from error
    if "\x00" in text:
        raise InvalidResource("文件包含二进制内容，请下载原文件查看。")
    return text, encoding


def read_artifact_content(path: Path, *, filename: str, media_type: str = "", artifact_id: str = "",
                          offset: int = 0, limit: int = 50, max_bytes: int | None = None,
                          max_columns: int = 60) -> dict:
    kind = content_kind(filename, media_type)
    result = {"artifact_id": artifact_id, "filename": filename, "kind": kind, "encoding": None, "text": None,
              "columns": (), "rows": (), "total_columns": None, "offset": offset, "limit": limit,
              "next_offset": None, "truncated": False, "warnings": ()}
    if kind == "unsupported":
        return {**result, "warnings": ("此格式保留原文件下载，请使用对应软件打开。",)}
    budget = max_bytes if max_bytes is not None else (4 * 1024**2 if kind == "table" else 512 * 1024)
    with path.open("rb") as stream:
        data = stream.read(budget + 1)
    cut = len(data) > budget
    text, encoding = _decode(data[:budget], complete=not cut)
    warnings = ["仅预览文件开头的内容；完整结果请下载原文件。"] if cut else []
    result.update(encoding=encoding, truncated=cut)
    if kind != "table":
        return {**result, "text": text, "warnings": tuple(warnings)}
    if cut:
        # An unquoted final row could otherwise be mistaken for a complete record.
        text = text[:max(text.rfind("\n"), text.rfind("\r")) + 1]

    delimiter = "\t" if Path(filename).suffix.lower() in {".tsv", ".tab"} or media_type == "text/tab-separated-values" else ","
    if delimiter == ",":
        try:
            delimiter = csv.Sniffer().sniff(text[:8192], delimiters=",;\t").delimiter
        except csv.Error:
            pass
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    rows, chars = [], 0
    clipped, uneven = False, False
    try:
        headers = next(reader, [])
        result["total_columns"] = len(headers)
        columns = tuple(value[:1000] for value in headers[:max_columns])
        result["columns"] = columns
        clipped = len(headers) > max_columns or any(len(value) > 1000 for value in headers)
        for index, row in enumerate(reader):
            if index < offset:
                continue
            if len(rows) >= limit:
                result["next_offset"] = offset + len(rows)
                break
            uneven |= len(row) != len(headers)
            values = tuple((row[column] if column < len(row) else "")[:1000] for column in range(len(columns)))
            row_chars = sum(map(len, values))
            if rows and chars + row_chars > 200000:
                result["next_offset"] = offset + len(rows)
                clipped = True
                break
            clipped |= any(len(value) > 1000 for value in row[:max_columns])
            rows.append(values)
            chars += row_chars
    except csv.Error as error:
        if not cut:
            raise InvalidResource("表格格式无法解析，请下载原文件核查分隔符、引号或超长字段。") from error
        warnings.append("读取预算内最后一条记录不完整，未展示该记录。")
    if result["next_offset"] is not None and result["next_offset"] > 100000:
        result["next_offset"] = None
        warnings.append("已达到网页预览范围，后续记录请下载原文件查看。")
        clipped = True
    if clipped:
        warnings.append(f"预览最多显示 {max_columns} 列，单元格最多 1000 字符；原文件保持完整。")
    if uneven:
        warnings.append("部分记录的列数与表头不一致，请下载原文件核查。")
    result.update(rows=tuple(rows), truncated=cut or clipped or uneven, warnings=tuple(warnings))
    return result
