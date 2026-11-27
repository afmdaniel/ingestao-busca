import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

REQUIRED_VARS = ("OPENAI_API_KEY", "DATABASE_URL", "PG_VECTOR_COLLECTION_NAME", "PDF_PATH")

def validate_env():
    missing = [k for k in REQUIRED_VARS if not os.getenv(k)]
    if missing:
        raise RuntimeError(f"Vaiáveis de ambiente não definidas: {', '.join((missing))}")

def ingest_pdf():
    validate_env()

    pdf_path = BASE_DIR / os.getenv("PDF_PATH")
    docs = PyPDFLoader(str(pdf_path)).load()

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    ).split_documents(docs)

    if not chunks:
        print("Nenhum conteúdo encontrado no PDF. Nada foi ingerido.")
        return

    enriched = [
        Document(
            page_content=d.page_content,
            metadata={k: v for k, v in d.metadata.items() if v not in ("", None)},
        )
        for d in chunks
    ]

    # IDs fixos: rodar a ingestão de novo atualiza os registros em vez de duplicar
    ids = [f"doc-{i}" for i in range(len(enriched))]

    embeddings = OpenAIEmbeddings(
        model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    )

    store = PGVector(
        embeddings=embeddings,
        collection_name=os.getenv("PG_VECTOR_COLLECTION_NAME"),
        connection=os.getenv("DATABASE_URL"),
        use_jsonb=True,
        pre_delete_collection=True # Cada execução limpa a collection e grava tudo de novo. O db sempre reflete exatamento o PDF atual.
    )

    store.add_documents(documents=enriched, ids=ids)
    print(f"Ingestão concluída: {len(enriched)} chunks salvos na collection '{os.getenv('PG_VECTOR_COLLECTION_NAME')}'.")


if __name__ == "__main__":
    ingest_pdf()