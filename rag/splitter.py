"""结构感知的文档切分。

目标：
1. 按 Markdown 标题切到“章节/小节”，避免把排查步骤拦腰截断；
2. 移除文档顶部的元数据块，把它转成 chunk metadata，避免元数据占用检索名额；
3. 给每个 chunk 拼接“文档标题 + 章节路径”，提升检索和引用的可读性；
4. 对超长章节再按长度切分，保留 overlap。

当前语料是 txt/pdf 文本，标题格式统一为 Markdown `#` / `##` / `###`。
"""

from __future__ import annotations

import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_SEPARATORS = ["\n\n", "\n", "。", "；", ".", " ", ""]
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_META_RE = re.compile(r"^[-*]?\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.+?)\s*$")


def parse_metadata_header(text: str) -> tuple[dict[str, str], str]:
    """提取文档顶部的 `> - key: value` 元数据块，并从正文中移除。

    元数据块允许出现在一级标题之后；遇到第一个非标题、非空行、非引用行时停止。
    """
    lines = (text or "").splitlines()
    block_start: int | None = None

    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith(">"):
            block_start = index
            break
        # 只允许跳过空行和一级标题；遇到正文就停止查找
        if stripped and not stripped.startswith("#"):
            break

    if block_start is None:
        return {}, text

    meta: dict[str, str] = {}
    index = block_start
    while index < len(lines):
        stripped = lines[index].strip()
        if stripped.startswith(">"):
            content = stripped.lstrip(">").strip().replace("**", "")
            match = _META_RE.match(content)
            if match:
                meta[match.group(1)] = match.group(2).strip()
            index += 1
            continue
        if not stripped:
            # 允许元数据块内部有空行；只有下一行仍是引用时才继续
            lookahead = index + 1
            while lookahead < len(lines) and not lines[lookahead].strip():
                lookahead += 1
            if lookahead < len(lines) and lines[lookahead].strip().startswith(">"):
                index = lookahead
                continue
        break

    if not meta:
        # 不是元数据块（例如普通引用），保持原文
        return {}, text

    body_lines = lines[:block_start] + lines[index:]
    return meta, "\n".join(body_lines).strip("\n")


def extract_title(body: str) -> str:
    """取第一个一级标题作为文档标题。"""
    for line in body.splitlines():
        match = _HEADING_RE.match(line.strip())
        if match and len(match.group(1)) == 1:
            return match.group(2).strip()
    return ""


def split_sections(body: str) -> list[tuple[str, str]]:
    """按 Markdown 标题把正文切成 (section_path, section_text)。"""
    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    current_path = ""

    def flush() -> None:
        nonlocal current_lines, current_path
        text = "\n".join(current_lines).strip()
        if text:
            sections.append((current_path, text))
        current_lines = []

    for line in body.splitlines():
        match = _HEADING_RE.match(line.strip())
        if not match:
            current_lines.append(line)
            continue

        flush()
        level = len(match.group(1))
        heading = match.group(2).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, heading))
        # 一级标题就是文档标题，不再重复放进章节路径
        current_path = " > ".join(title for lvl, title in stack if lvl > 1)
        current_lines = [line]

    flush()
    return sections


def split_document(
    doc: Document,
    chunk_size: int = 600,
    chunk_overlap: int = 80,
    separators: list[str] | None = None,
) -> list[Document]:
    """把一个 Document 切成带章节上下文和元数据的 chunks。"""
    meta, body = parse_metadata_header(doc.page_content or "")
    source_path = str((doc.metadata or {}).get("source", ""))
    title = (
        meta.get("title")
        or extract_title(body)
        or (Path(source_path).stem if source_path else "")
        or "未命名文档"
    )
    sections = split_sections(body)
    seps = separators or DEFAULT_SEPARATORS

    chunks: list[Document] = []
    for section_path, section_text in sections:
        section_text = section_text.strip()
        if not section_text:
            continue

        # 章节文本以标题行开头；标题已经放进 section_path，去掉避免重复
        lines = section_text.splitlines()
        if lines and _HEADING_RE.match(lines[0].strip()):
            section_text = "\n".join(lines[1:]).strip()
        if not section_text:
            # 纯标题章节（例如文档大标题后直接接 ##）不单独成块
            continue

        display_path = section_path or "正文"
        prefix = f"【文档】{title}\n【章节】{display_path}\n\n"
        content_budget = max(200, int(chunk_size) - len(prefix))
        overlap = min(int(chunk_overlap), max(0, content_budget // 4))

        if len(section_text) <= content_budget:
            parts = [section_text]
        else:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=content_budget,
                chunk_overlap=overlap,
                separators=seps,
                length_function=len,
            )
            parts = splitter.split_text(section_text)

        for part in parts:
            part = part.strip()
            if not part:
                continue
            metadata = {
                **(doc.metadata or {}),
                "title": title,
                "section_path": display_path,
                "doc_id": meta.get("doc_id", ""),
                # 注意：不覆盖 source，source 仍是文件路径，评测按文件名匹配
                "doc_source": meta.get("source", ""),
                "doc_version": meta.get("version", ""),
                "updated_at": meta.get("updated_at", ""),
                "applies_to": meta.get("applies_to", ""),
                "owner": meta.get("owner", ""),
                "status": meta.get("status", ""),
                "chunk_index": len(chunks),
            }
            chunks.append(Document(page_content=prefix + part, metadata=metadata))

    total = len(chunks)
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
        chunk.metadata["chunk_total"] = total
    return chunks


if __name__ == "__main__":
    from langchain_community.document_loaders import TextLoader

    data_dir = Path(__file__).resolve().parents[1] / "data"
    for path in sorted(data_dir.glob("*.txt")):
        documents = TextLoader(str(path), encoding="utf-8").load()
        chunks: list[Document] = []
        for document in documents:
            chunks.extend(split_document(document, chunk_size=600, chunk_overlap=80))
        print(f"{path.name}: {len(chunks)} chunks")
        for chunk in chunks[:2]:
            print(
                f"  - {chunk.metadata.get('section_path')} "
                f"({len(chunk.page_content)} chars)"
            )
