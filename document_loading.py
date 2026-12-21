"""Local knowledge adapters around LangChain loaders; no model/API requests.

PDFium renders scanned pages for LangChain's RapidOCR parser. JSONLoader's jq
selection separates records while retaining their ancestor fields and paths.
Original uploads remain immutable in LocalStorage.
"""
from __future__ import annotations

import io
import json
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from threading import RLock

from langchain_core.documents import Document

from resources import InvalidResource

KNOWLEDGE_FORMATS = frozenset({"txt", "md", "csv", "tsv", "json", "pdf"})
_PDF_LOCK = RLock()  # PDFium and the shared CPU OCR engine are not thread safe.

# Separate array records, including nested collections. Parent fields travel
# with every child record so identifiers/conditions retain their association.
JSON_RECORDS = r'''
def has_array: any(..; type == "array");
def records($path; $parents):
  if type == "array" then
    if length == 0 then {path:$path, value:., parents:$parents}
    else to_entries[] | .key as $key | .value | records($path + [$key]; $parents)
    end
  elif type == "object" and has_array then
    with_entries(select(.value | has_array | not)) as $fields |
    (if ($fields | length) > 0 then {path:$path, value:$fields, parents:$parents} else empty end),
    (to_entries[] | select(.value | has_array) | .key as $key | .value |
      records($path + [$key]; $parents + [{path:$path, value:$fields}]))
  else {path:$path, value:., parents:$parents}
  end;
records([]; [])
'''


def json_path(parts):
    value = "$"
    for part in parts:
        if isinstance(part, int):
            value += f"[{part}]"
        elif part.isidentifier():
            value += "." + part
        else:
            value += "[" + json.dumps(part, ensure_ascii=False) + "]"
    return value


def _reject_constant(_):
    raise ValueError("JSON 不支持 NaN 或 Infinity。")


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("JSON 对象包含重复字段，请修正后重新解析。")
        result[key] = value
    return result


def load_json(path: Path) -> list[Document]:
    try:
        from langchain_community.document_loaders import JSONLoader

        # Validate before jq: neither duplicate keys nor non-JSON constants may
        # silently replace the user's values during knowledge ingestion.
        json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_pairs,
                   parse_constant=_reject_constant)
        loader = JSONLoader(path, jq_schema=JSON_RECORDS, text_content=False)
        documents = []
        for packet in loader.lazy_load():
            record = json.loads(packet.page_content)
            location = json_path(record["path"])
            sections = []
            for parent in record["parents"]:
                if parent["value"]:
                    sections.append("上下文 " + json_path(parent["path"]) + "\n" +
                                    json.dumps(parent["value"], ensure_ascii=False, indent=2))
            sections.append(location + "\n" + json.dumps(record["value"], ensure_ascii=False, indent=2))
            documents.append(Document(page_content="\n\n".join(sections), metadata={
                "source": path.name, "json_path": location, "json_pointer": "/".join(
                    [""] + [str(part).replace("~", "~0").replace("/", "~1") for part in record["path"]]
                ) if record["path"] else "", "record": len(documents) + 1,
                "extraction": "json", "loader": "JSONLoader"}))
        return documents
    except json.JSONDecodeError as error:
        raise InvalidResource(f"JSON 格式错误：第 {error.lineno} 行，第 {error.colno} 列。") from None
    except UnicodeError:
        raise InvalidResource("JSON 文件需使用 UTF-8 编码。") from None
    except ImportError:
        raise InvalidResource("JSON 解析依赖未安装，请安装项目的 documents 依赖。") from None
    except InvalidResource:
        raise
    except (ValueError, RecursionError) as error:
        message = str(error) if str(error).startswith("JSON ") else "JSON 结构无法解析，请检查嵌套和字段。"
        raise InvalidResource(message) from None


@lru_cache(maxsize=1)
def _ocr_parser():
    from langchain_community.document_loaders.parsers.images import RapidOCRBlobParser
    from rapidocr import RapidOCR

    spec = find_spec("rapidocr")
    model_root = Path(next(iter(spec.submodule_search_locations))) / "models"
    models = {"Det": "PP-OCRv6_det_small.onnx", "Cls": "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
              "Rec": "PP-OCRv6_rec_small.onnx"}
    if any(not (model_root / name).is_file() for name in models.values()):
        raise InvalidResource("本机 OCR 模型文件缺失，请修复 documents 依赖；不会自动下载或使用云端识别。")
    parameters = {f"{role}.model_path": str(model_root / name) for role, name in models.items()}
    parameters.update({"Global.log_level": "error", "EngineConfig.onnxruntime.intra_op_num_threads": 1,
                       "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                       "EngineConfig.onnxruntime.use_cuda": False, "EngineConfig.onnxruntime.use_dml": False})
    parser = RapidOCRBlobParser()
    parser.ocr = RapidOCR(params=parameters)
    return parser


def _scanned_page(page, text):
    import pypdfium2 as pdfium

    images = list(page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE]))
    if not text.strip():
        return bool(images)
    # A full-page scan may also have a native page number/header. Render that
    # page too instead of mistaking its short text layer for the entire body.
    width, height = page.get_size()
    for image in images:
        left, bottom, right, top = image.get_bounds()
        if abs((right - left) * (top - bottom)) >= width * height * 0.5:
            return True
    return False


def _recognize(page):
    from langchain_core.document_loaders.blob_loaders import Blob

    # Raster size follows OCR input needs, without allocating a full-resolution
    # bitmap for arbitrarily large PDF page dimensions.
    scale = min(2.5, 2400 / max(page.get_size()))
    bitmap = page.render(scale=scale)
    try:
        with bitmap.to_pil().convert("RGB") as image:
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
        return "\n".join(doc.page_content for doc in _ocr_parser().lazy_parse(
            Blob.from_data(buffer.getvalue(), mime_type="image/png"))).strip()
    finally:
        bitmap.close()


def _merge_text(native, recognized):
    def normalized(line):
        return "".join(line.split()).casefold()
    seen = {normalized(line) for line in native.splitlines() if line.strip()}
    extra = []
    for line in recognized.splitlines():
        key = normalized(line)
        if key and key not in seen:
            seen.add(key)
            extra.append(line)
    return "\n".join([native.strip(), *extra]).strip()


def load_pdf(path: Path, *, preview_chars: int | None = None) -> list[Document]:
    try:
        import pypdfium2 as pdfium
        from langchain_community.document_loaders import PyPDFLoader
        from pypdf import PdfReader

        with _PDF_LOCK:
            reader = PdfReader(path)
            if reader.is_encrypted and not reader.decrypt(""):
                raise InvalidResource("PDF 受密码保护，请先解密后重新上传。")
            native = PyPDFLoader(path, mode="page", extract_images=False).lazy_load()
            documents, chars = [], 0
            try:
                with pdfium.PdfDocument(path) as rendered:
                    for number, document in enumerate(native):
                        text = document.page_content.strip()
                        used_ocr = False
                        page = rendered[number]
                        try:
                            if _scanned_page(page, text):
                                try:
                                    recognized = _recognize(page)
                                except ImportError:
                                    raise InvalidResource("本机 OCR 依赖未安装，请安装项目的 documents 依赖。") from None
                                except InvalidResource:
                                    raise
                                except Exception:
                                    raise InvalidResource(f"PDF 第 {number + 1} 页 OCR 失败，请重试或检查原页。") from None
                                text = _merge_text(text, recognized)
                                used_ocr = True
                        finally:
                            page.close()
                        document.page_content = text
                        document.metadata.update(source=path.name, page=number, page_number=number + 1,
                            total_pages=len(rendered), extraction="ocr" if used_ocr else "text",
                            ocr_used=used_ocr, loader="PyPDFLoader", parse_status="ready" if text else "no_text")
                        documents.append(document)
                        chars += len(text)
                        if preview_chars is not None and chars > preview_chars:
                            break
            finally:
                native.close()
            if not any(doc.page_content for doc in documents):
                raise InvalidResource("PDF 未提取到可检索文字，请检查扫描清晰度或提供文本版本。")
            return documents
    except ImportError:
        raise InvalidResource("PDF 解析依赖未安装，请安装项目的 documents 依赖。") from None
    except InvalidResource:
        raise
    except Exception:
        raise InvalidResource("PDF 无法解析，请检查文件是否损坏、加密或格式不完整。") from None


def preview_document(path: Path, format: str, *, max_chars: int):
    documents = load_pdf(path, preview_chars=max_chars) if format == "pdf" else load_json(path)
    parts, locations = [], []
    for document in documents:
        metadata = document.metadata
        location = {key: metadata[key] for key in ("page_number", "json_path", "extraction", "parse_status")
                    if key in metadata}
        locations.append(location)
        if format == "pdf":
            label = f"第 {metadata['page_number']} 页 · {'OCR' if metadata['ocr_used'] else '文字'}"
            parts.append(f"[{label}]\n{document.page_content or '该页未提取到文字。'}")
        else:
            parts.append(document.page_content)
        if len("\n\n".join(parts)) > max_chars:
            break
    text = "\n\n".join(parts)
    total = documents[0].metadata.get("total_pages", len(documents))
    return {"preview": text[:max_chars], "truncated": len(text) > max_chars or len(locations) < total,
            "parsed": True, "format": format, "locations": locations,
            "ocr_used": any(doc.metadata.get("ocr_used") for doc in documents), "total_parts": total}
