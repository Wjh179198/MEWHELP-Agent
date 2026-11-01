from dataclasses import dataclass
from typing import List

from app.kb import chunking

_KEY_TERMS = ("退款", "退货", "时效", "运费", "邮费", "费用", "保修", "赔偿", "期限", "包邮")
# ch09 起跨模块复用(confidence 关键条款信号 / review 写回打标),导出公共名
KEY_TERMS = _KEY_TERMS

@dataclass
class Chunk:
    category: str
    questions: str
    answer: str
    section_path: str
    content_type: str
    is_key_clause: int = 0

def _is_key(title: str, body: str) -> int:
    head = title + body[:40]
    return int(any(t in head for t in _KEY_TERMS))

is_key = _is_key   # ch09 起跨模块复用(审核写回打关键条款标),导出公共名


def bild_chunks(
    md: str, content_type: str,
    chunk_size: int = 400, chunk_overlap: int = 60, table_max_rows: int = 10,
) -> List[Chunk]:
    out: List[Chunk] = []
    for sec in chunking.split_sections(md):
        path = [sec.metadata[k] for k in ("h1", "h2", "h3", "h4") if sec.metadata.get(k)]
        section_path = " / ".join(path)
        title = path[-1] if path else content_type
        category = " / ".join(path[:-1]) if len(path) > 1 else (path[0] if path else content_type)
        body = sec.page_content.strip()
        if not body:
            continue
        if chunking.is_table_block(body):
            pieces = chunking.split_table_rows(body, table_max_rows)
        else:
            base = chunking.recursive_splitter(body, chunk_size, chunk_overlap=0)
            pieces = chunking.apply_sentence_overlap(base, chunk_overlap)
        for piece in pieces:
            out.append(Chunk(
                category=category,
                questions=title,
                answer=piece,
                section_path=section_path,
                content_type=content_type,
                is_key_clause=is_key(title, piece),
            ))
    return out