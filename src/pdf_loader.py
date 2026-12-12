"""
pdf_loader.py - Read text out of uploaded PDF files using PyPDF.

Each PDF page becomes one LangChain `Document` that remembers its file name
and page number, so answers can cite their sources.
"""

from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PyPdfError


def load_pdf(uploaded_file):
    """
    Extract text from ONE uploaded PDF.

    Returns (documents, warning). `warning` is None on success, otherwise a
    short message explaining what went wrong with this file.
    """
    name = uploaded_file.name

    try:
        uploaded_file.seek(0)  # rewind, in case the file was read before
        reader = PdfReader(uploaded_file)

        # Some PDFs are "encrypted" with an empty password - try to open them.
        if reader.is_encrypted:
            if not reader.decrypt(""):
                return [], f"'{name}' is password-protected and cannot be read."

        documents = []
        for page_number, page in enumerate(reader.pages, start=1):
            try:
                text = (page.extract_text() or "").strip()
            except Exception:
                text = ""  # one bad page should not break the whole file
            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={"source": name, "page": page_number},
                    )
                )

        if not documents:
            return [], (
                f"'{name}' has no extractable text. It may be a scanned "
                "image PDF (these need OCR, which this app does not do)."
            )
        return documents, None

    except PyPdfError as error:
        return [], f"'{name}' is not a valid or readable PDF ({error})."
    except Exception as error:  # last-resort safety net
        return [], f"'{name}' could not be processed: {error}"


def load_pdfs(uploaded_files):
    """
    Extract text from MANY uploaded PDFs.

    Returns (documents, warnings): all pages from all good files, plus a list
    of messages for files that failed.
    """
    all_documents, warnings = [], []
    for uploaded_file in uploaded_files:
        documents, warning = load_pdf(uploaded_file)
        all_documents.extend(documents)
        if warning:
            warnings.append(warning)
    return all_documents, warnings
