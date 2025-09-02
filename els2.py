# streamlit_app.py
import streamlit as st
from elasticsearch import Elasticsearch, helpers
import fitz  # PyMuPDF
import os, tempfile
import pandas as pd
import docx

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
def parse_txt_md(file_path):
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


def parse_docx(file_path):
    d = docx.Document(file_path)
    parsed_content = []
    for para_num, para in enumerate(d.paragraphs, start=1):
        if para.text.strip():
            parsed_content.append({
                "content": para.text,
                "metadata": {"paragraph_number": para_num}
            })
    return parsed_content


def parse_csv(file_path):
    df = pd.read_csv(file_path)
    parsed_content = []
    for idx, row in df.iterrows():
        parsed_content.append({
            "content": " ".join([f"{col}: {row[col]}" for col in df.columns]),
            "metadata": {"row_index": idx, "columns": list(df.columns)}
        })
    return parsed_content


def parse_xlsx(file_path):
    df = pd.read_excel(file_path)
    parsed_content = []
    for idx, row in df.iterrows():
        parsed_content.append({
            "content": " ".join([f"{col}: {row[col]}" for col in df.columns]),
            "metadata": {"row_index": idx, "columns": list(df.columns)}
        })
    return parsed_content


def index_file(file_path, file_type):
    file_name = os.path.basename(file_path)

    # Choose parser
    if file_type in ["txt", "md"]:
        chunks = parse_txt_md(file_path)
    elif file_type == "pdf":
        chunks = parse_pdf(file_path)
    elif file_type == "docx":
        chunks = parse_docx(file_path)
    elif file_type == "csv":
        chunks = parse_csv(file_path)
    elif file_type in ["xls", "xlsx"]:
        chunks = parse_xlsx(file_path)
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


def search_files(query, file_type_filter=None):
    body = {
        "query": {
            "bool": {
                "must": [{"match": {"content": query}}],
                "filter": []
            }
        },
        "highlight": {"fields": {"content": {}}}
    }

    if file_type_filter:
        body["query"]["bool"]["filter"].append({"term": {"file_type": file_type_filter}})

    resp = es.search(index=INDEX_NAME, body=body, size=20)
    return resp["hits"]["hits"]


# ---------- Streamlit UI ----------
st.title("📂 Multi-File Search Engine")

# File upload
uploaded_files = st.file_uploader("Upload files", type=["txt", "md", "csv", "xlsx", "docx", "pdf"], accept_multiple_files=True)

if uploaded_files:
    for uploaded_file in uploaded_files:
        # Save temp file
        suffix = "." + uploaded_file.name.split(".")[-1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        ext = suffix.replace(".", "").lower()
        index_file(tmp_path, ext)
        st.success(f"Indexed {uploaded_file.name}")


# Folder path input
folder_path = st.text_input("Or enter a folder path to crawl files:")

if folder_path and os.path.isdir(folder_path):
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            ext = file.split(".")[-1].lower()
            if ext in ["txt", "md", "csv", "xlsx", "docx", "pdf"]:
                full_path = os.path.join(root, file)
                index_file(full_path, ext)
                st.success(f"Indexed {file}")


# Search
query = st.text_input("Enter a search keyword")
file_filter = st.selectbox("Filter by file type (optional)", ["", "txt", "md", "pdf", "docx", "csv", "xlsx"])

if query:
    results = search_files(query, file_filter if file_filter else None)
    if results:
        st.subheader("🔎 Search Results")
        for r in results:
            st.markdown(f"**File:** {r['_source']['file_name']} ({r['_source']['file_path']})")
            st.markdown(f"**Snippet:** {r['highlight']['content'][0]}",unsafe_allow_html=True)
            st.json(r["_source"]["metadata"])
            st.markdown("---")
    else:
        st.warning("No matching results found.")
