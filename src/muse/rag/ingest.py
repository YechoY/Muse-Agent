"""语料入库：txt → 切片 → embedding → Chroma（带通用元数据），以及知识库管理 CLI。

用法（在项目根目录、已 `uv sync` 的前提下）：

    # 入库一个或多个 txt 文件（目录会递归收集 *.txt；源文件不复制）
    python -m muse.rag.ingest --file 资料/产品手册.txt --collection docs --source "产品手册"
    python -m muse.rag.ingest --file 资料/ --collection docs --replace
    # 按小节/章节标题切分（可选正则，如 markdown 的 "^## " 或 "第[0-9一二三四五六七八九十百]+[章回]"）
    python -m muse.rag.ingest --file 三国演义.txt --collection novel --section-regex "第[0-9一二三四五六七八九十百]+回.*"

    python -m muse.rag.ingest --list
    python -m muse.rag.ingest --delete docs

通用约定：
- 元数据字段：source（来源名）、section（上下文章节/小节标题，未切分为空串）、
  chunk_index（文档内第几片）、char_start（在该文档原文中的起始字符偏移）
- 同一个 source 重复入库是幂等的：先删旧 chunks 再写新的，不会重复堆积
- embedding 模型/provider 改变后必须重建知识库：加 --replace 清空该 collection
- 向量维度/距离空间由当前配置决定；一个 collection 只对应一个 embedding 模型
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from muse.config import (
    PROJECT_ROOT,
    RAG_CHUNK_OVERLAP,
    RAG_CHUNK_SIZE,
    RAG_EMBEDDING_BATCH_SIZE,
    RAG_EMBEDDING_MODEL,
    RAG_EMBEDDING_PROVIDER,
)
from muse.rag import bm25
from muse.rag.db import delete_collection, get_collection, list_collections, resolve_collection
from muse.rag.embedding import embed_texts


def chunk_text(text: str, chunk_size: int = RAG_CHUNK_SIZE, overlap: int = RAG_CHUNK_OVERLAP) -> list[str]:
    """按固定字符窗口切片，相邻片重叠 overlap 个字符"""
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap 必须满足 0 <= overlap < chunk_size")
    step = chunk_size - overlap
    chunks: list[str] = []
    start = 0
    while start < len(text):
        piece = text[start:start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        start += step
    return chunks


@dataclass
class Chunk:
    text: str
    section: str
    chunk_index: int
    char_start: int


def slice_text(text: str, start_marker: str = "", end_marker: str = "") -> str:
    """按起止标记截取原文（左闭右开）；未传标记时返回全文"""
    start = 0
    if start_marker:
        start = text.find(start_marker)
        if start < 0:
            raise ValueError(f"找不到起始标记：{start_marker!r}")
    end = len(text)
    if end_marker:
        end = text.find(end_marker, start)
        if end < 0:
            raise ValueError(f"找不到结束标记：{end_marker!r}")
    return text[start:end]


def split_chapters(text: str, pattern: str = "") -> list[tuple[str, str, int]]:
    """按标题正则切分文档，返回 [(标题, 正文块, 起始偏移)]。

    pattern 默认匹配中文「第N回/第N章/第N节」；未匹配到任何标题时整篇算一段。
    """
    regex = re.compile(pattern or r"第[0-9一二三四五六七八九十百千零〇两]+[回章节].*", re.MULTILINE)
    matches = list(regex.finditer(text))
    if not matches:
        return [("", text, 0)]
    chapters: list[tuple[str, str, int]] = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chapters.append((m.group().strip(), text[m.start():end], m.start()))
    return chapters


def chunk_document(
    text: str,
    chunk_size: int = RAG_CHUNK_SIZE,
    overlap: int = RAG_CHUNK_OVERLAP,
    section_regex: str = "",
) -> list[Chunk]:
    """通用切片入口：可选的标题正则 → 每个小节内按窗口切片，记录全局偏移与章节名。

    不传 section_regex 时不猜结构，按空行段落优先切（段落太短会合并、太长会按窗口切）。
    """
    chunks: list[Chunk] = []
    index = 0
    if section_regex:
        sections = split_chapters(text, section_regex)
    else:
        sections = _split_paragraphs(text, chunk_size, overlap)
    for section, body, offset in sections:
        if section_regex:
            pieces = _windows_with_offsets(body, chunk_size, overlap)
            body_label = section
        else:
            pieces = [(body, offset)]
            body_label = ""
        for piece, piece_offset in pieces:
            if piece.strip():
                chunks.append(Chunk(text=piece.strip(), section=body_label, chunk_index=index,
                                    char_start=piece_offset))
                index += 1
    return chunks


def _split_paragraphs(text: str, chunk_size: int, overlap: int) -> list[tuple[str, str, int]]:
    """按空行分段，把相邻段落合并到不超过 chunk_size；超长段落退化为窗口切片。"""
    blocks: list[tuple[str, int]] = []
    for m in re.finditer(r"[^\n]+(?:\n(?!\s*\n)[^\n]+)*", text):
        block = m.group().strip()
        if block:
            blocks.append((block, m.start()))
    if not blocks:
        return [("", text, 0)]

    merged: list[tuple[str, int]] = []
    buf, buf_start, buf_len = "", 0, 0
    for block, start in blocks:
        if len(block) > chunk_size:
            if buf:
                merged.append((buf, buf_start))
            merged.extend(_windows_with_offsets(block, chunk_size, overlap, base=start))
            buf, buf_len = "", 0
            continue
        if buf and buf_len + len(block) + 2 > chunk_size:
            merged.append((buf, buf_start))
            buf, buf_len = "", 0
        if not buf:
            buf_start = start
        buf = f"{buf}\n\n{block}" if buf else block
        buf_len = len(buf)
    if buf:
        merged.append((buf, buf_start))
    return [("", piece, start) for piece, start in merged]


def _windows_with_offsets(text: str, chunk_size: int, overlap: int,
                          base: int = 0) -> list[tuple[str, int]]:
    """固定窗口切片并保留每片在全文中的起始偏移"""
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap 必须满足 0 <= overlap < chunk_size")
    out: list[tuple[str, int]] = []
    step = chunk_size - overlap
    start = 0
    while start < len(text):
        piece = text[start:start + chunk_size]
        if piece.strip():
            out.append((piece, base + start))
        if start + chunk_size >= len(text):
            break
        start += step
    return out


def _chunk_id(source: str, index: int) -> str:
    digest = hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]
    return f"{digest}-{index:04d}"


def _embed_with_retry(texts: list[str]) -> list[list[float]]:
    """按 embedding_batch_size 分批调 embedding，单批失败直接向上抛。"""
    vectors: list[list[float]] = []
    batch = max(1, RAG_EMBEDDING_BATCH_SIZE)
    for start in range(0, len(texts), batch):
        vectors.extend(embed_texts(texts[start:start + batch]))
    return vectors


@dataclass
class _PreparedIngest:
    """已切片且已拿到向量的入库内容；先准备成功，才允许删除旧数据。"""

    source: str
    chunks: list[Chunk]
    vectors: list[list[float]]


def _prepare_text(text: str, source: str, section_regex: str = "") -> _PreparedIngest:
    if not RAG_EMBEDDING_MODEL:
        raise RuntimeError(
            "未配置 embedding 模型：请在 config/muse.yaml 的 rag.embedding.model 填写（或设 RAG_EMBEDDING_MODEL）"
        )
    chunks = chunk_document(text, section_regex=section_regex)
    vectors = _embed_with_retry([c.text for c in chunks]) if chunks else []
    return _PreparedIngest(source=source, chunks=chunks, vectors=vectors)


def _prepare_file(path: str | Path, source: str, section_regex: str = "") -> _PreparedIngest:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"找不到语料文件：{p}")
    if p.suffix.lower() != ".txt":
        raise ValueError(f"目前只支持 .txt 语料：{p}")
    text = p.read_text(encoding="utf-8", errors="replace")
    return _prepare_text(text, source=source or p.name, section_regex=section_regex)


def _write_prepared(name: str, prepared: _PreparedIngest) -> int:
    if not prepared.chunks:
        return 0
    col = get_collection(name)
    col.delete(where={"source": prepared.source})  # 同 source 重入幂等：先清旧片
    col.upsert(
        ids=[_chunk_id(prepared.source, c.chunk_index) for c in prepared.chunks],
        documents=[c.text for c in prepared.chunks],
        embeddings=prepared.vectors,
        metadatas=[
            {"source": prepared.source, "section": c.section, "chunk_index": c.chunk_index,
             "char_start": c.char_start}
            for c in prepared.chunks
        ],
    )
    return len(prepared.chunks)


def ingest_text(
    text: str,
    source: str,
    collection: str | None = None,
    section_regex: str = "",
    replace: bool = False,
) -> int:
    """把一段文本写入知识库，返回写入的 chunk 数。"""
    name = resolve_collection(collection)
    prepared = _prepare_text(text, source=source, section_regex=section_regex)
    if not prepared.chunks:
        return 0
    if replace:
        delete_collection(name)
        bm25.clear_cache()
    written = _write_prepared(name, prepared)
    bm25.clear_cache()
    return written


def ingest_file(
    path: str | Path,
    collection: str | None = None,
    source: str = "",
    section_regex: str = "",
    replace: bool = False,
) -> int:
    name = resolve_collection(collection)
    prepared = _prepare_file(path, source=source, section_regex=section_regex)
    if not prepared.chunks:
        return 0
    if replace:
        delete_collection(name)
        bm25.clear_cache()
    written = _write_prepared(name, prepared)
    bm25.clear_cache()
    return written


def collect_inputs(inputs: Iterable[str]) -> list[tuple[Path, str]]:
    """展开 --file 参数：文件直接用；目录递归收集 *.txt；source 为相对路径/文件名。"""
    out: list[tuple[Path, str]] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            for f in sorted(p.rglob("*.txt")):
                out.append((f, f.relative_to(p).as_posix()))
        elif p.is_file():
            out.append((p, p.name))
        else:
            raise FileNotFoundError(f"找不到语料：{raw}")
    return out


def _print_collections() -> None:
    rows = list_collections()
    if not rows:
        print("还没有任何知识库")
        return
    for row in rows:
        print(f"{row['name']}\t{row['count']} chunks")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m muse.rag.ingest",
        description="Muse RAG 语料入库 / 知识库管理",
    )
    p.add_argument("--file", action="append", default=[], help="txt 语料文件或目录，可重复")
    p.add_argument("--collection", default=None, help="目标知识库名（默认用配置里的 default_collection）")
    p.add_argument("--source", default="", help="source 元数据（仅单文件时生效；默认取文件名）")
    p.add_argument("--section-regex", default="", help="标题正则，按它切小节（可选）")
    p.add_argument("--replace", action="store_true", help="重建该知识库（先删再建，换 embedding 模型后用）")
    p.add_argument("--list", action="store_true", help="列出全部知识库及 chunk 数")
    p.add_argument("--delete", metavar="NAME", default="", help="删除指定知识库")
    p.add_argument("--info", metavar="NAME", default="", help="查看某个知识库的概览")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list:
        _print_collections()
        return 0
    if args.delete:
        ok = delete_collection(args.delete)
        bm25.clear_cache()
        print(f"{'已删除' if ok else '不存在'}：{args.delete}")
        return 0 if ok else 1
    if args.info:
        name = resolve_collection(args.info)
        col = get_collection(name)
        data = col.get(include=["documents", "metadatas"])
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []
        sources = sorted({(m or {}).get("source", "") for m in metas if m})
        print(json.dumps({
            "name": name, "chunks": len(docs), "sources": sources[:50],
            "sample_metadata": metas[0] if metas else None,
            "text_chars": sum(len(d or "") for d in docs),
        }, ensure_ascii=False, indent=2))
        return 0
    if not args.file:
        build_parser().print_help()
        return 2

    inputs = collect_inputs(args.file)
    if not inputs:
        print("没有找到 .txt 文件")
        return 1
    total = 0
    single = len(inputs) == 1 and bool(args.source)
    name = resolve_collection(args.collection)
    prepared = [
        _prepare_file(
            path,
            source=args.source if single else source,
            section_regex=args.section_regex,
        )
        for path, source in inputs
    ]
    if args.replace:
        print(f"重建知识库 {name}：先删除旧内容")
        delete_collection(name)
        bm25.clear_cache()
    for (_, source), item in zip(inputs, prepared):
        n = _write_prepared(name, item)
        total += n
        print(f"已入库 {source}：{n} chunks")
    bm25.clear_cache()
    print(f"完成：{len(inputs)} 个文件，共 {total} chunks → {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
