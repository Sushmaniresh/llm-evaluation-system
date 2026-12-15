"""Step 1 of the RAG pipeline: turn a PDF into a list of text chunks.

PyMuPDF splits each page into "blocks" (roughly paragraphs). We use each
block as one chunk, because this PDF is short and each paragraph covers
one topic.
"""
import re
from pathlib import Path

import pymupdf


def extract_paragraphs(pdf_path: str | Path) -> list[str]:
    """Return the PDF's paragraphs, in reading order, as clean strings."""
    paragraphs: list[str] = []

    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            # Each block is (x0, y0, x1, y1, text, block_no, block_type).
            blocks = page.get_text("blocks")

            # Sort top-to-bottom, then left-to-right, so text stays in reading order.
            blocks.sort(key=lambda b: (b[1], b[0]))

            for block in blocks:
                # Join the lines of one paragraph into a single line.
                text = re.sub(r"\s*\n\s*", " ", block[4]).strip()
                if text:
                    paragraphs.append(text)

    return paragraphs


if __name__ == "__main__":
    chunks = extract_paragraphs("pdfs/Penguins_ACL.pdf")
    print(f"{len(chunks)} chunks")
    for i, chunk in enumerate(chunks, 1):
        print(f"[{i}] {chunk[:80]}...")
