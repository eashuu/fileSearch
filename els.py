# streamlit_app.py
import streamlit as st
from elasticsearch import Elasticsearch, helpers
import fitz  # PyMuPDF for PDFs
import os
import tempfile

# ---------- Elasticsearch Connection ----------
es = Elasticsearch("https://localhost:9200", basic_auth=("elastic", "ibatHI4+LE0v3K6*sZ=w"),verify_certs=False,ssl_show_warn=False )

INDEX_NAME = "file_index"

# Create index if not exists
if not es.indices.exists(index=INDEX_NAME):
    es.indices.create(
        index=INDEX_NAME,
        body={
            "mappings": {
                "properties": {
                    "file_name": {"type": "keyword"},
                    "file_path": {"type": "keyword"},
                    "file_type": {"type": "keyword"},
                    "content": {"type": "text"},
                    "metadata": {"type": "object"},
                }
            }
        }
    )


# ---------- File Parsers ----------
def parse_txt(file_path):
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    return [{"content": text, "metadata": {"page_number": None}}]


def parse_pdf(file_path):
    doc = fitz.open(file_path)
    parsed_content = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text")
        if text.strip():
            parsed_content.append({
                "content": text,
                "metadata": {"page_number": page_num}
            })
    return parsed_content


def index_file(file_path, file_type):
    file_name = os.path.basename(file_path)

    # Parse file
    if file_type == "txt":
        chunks = parse_txt(file_path)
    elif file_type == "pdf":
        chunks = parse_pdf(file_path)
    else:
        return

    # Prepare docs
    docs = []
    for chunk in chunks:
        docs.append({
            "_index": INDEX_NAME,
            "_source": {
                "file_name": file_name,
                "file_path": file_path,
                "file_type": file_type,
                "content": chunk["content"],
                "metadata": chunk["metadata"]
            }
        })

    # Bulk insert
    helpers.bulk(es, docs)


def search_files(query):
    resp = es.search(
        index=INDEX_NAME,
        body={
            "query": {
                "match": {"content": query}
            },
            "highlight": {
                "fields": {"content": {}}
            }
        }
    )
    return resp["hits"]["hits"]


# ---------- Streamlit UI ----------
st.title("🔎 File Search Engine (Prototype)")

# File upload
uploaded_file = st.file_uploader("Upload a TXT or PDF file", type=["txt", "pdf"])

if uploaded_file is not None:
    # Save temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.type.split('/')[-1]}") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    # Detect file type
    ext = uploaded_file.name.split(".")[-1].lower()
    if ext in ["txt", "pdf"]:
        index_file(tmp_path, ext)
        st.success(f"Indexed {uploaded_file.name}")
    else:
        st.error("Unsupported file type")

# Search box
query = st.text_input("Enter a search keyword")

if query:
    results = search_files(query)
    if results:
        st.subheader("Search Results")
        for r in results:
            st.markdown(f"**File:** {r['_source']['file_name']} ({r['_source']['file_path']})")
            st.markdown(f"**Snippet:** {r['highlight']['content'][0]}")
            st.markdown(f"**Metadata:** {r['_source']['metadata']}")
            st.markdown("---")
    else:
        st.warning("No matching results found.")
