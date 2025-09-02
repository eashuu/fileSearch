"""
Streamlit + Elasticsearch File Search App
Features implemented:
- Upload files (txt, md, csv, xlsx, docx, pdf) or add folder paths to watch
- Parse files and index row/paragraph-level documents into Elasticsearch
- Store metadata (file_path, file_name, file_type, last_modified, page/paragraph/row info)
- Deterministic document IDs to avoid duplicates (sha256 of file_path+locator+content)
- Watch paths.json for monitored paths; watchdog monitors file changes and updates ES
- Search with highlighting, shows confidence (_score) and freshness (based on last_modified)
- Pagination (10 results per page)
- UI to add/remove watched paths and to trigger manual crawling

Requirements:
- Python packages: streamlit, elasticsearch>=8.x, pandas, python-docx, PyMuPDF (fitz), watchdog, openpyxl
  Install with: pip install streamlit elasticsearch pandas python-docx PyMuPDF watchdog openpyxl

How to run:
1. Ensure Elasticsearch is running and reachable (http://localhost:9200 by default)
2. Update ES auth in ES_CONFIG below if needed
3. streamlit run streamlit_elasticsearch_search_app.py

"""

import streamlit as st
from elasticsearch import Elasticsearch, helpers
import os, tempfile, json, hashlib, time, threading, datetime
import pandas as pd
import docx
import fitz  # PyMuPDF
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

# ------------------------- CONFIG -------------------------
ES_CONFIG = {
    "hosts": ["https://localhost:9200"],
    # If using auth, set basic_auth tuple
    # "basic_auth": ("kibana_user", "your_password")
}
INDEX_NAME = "files_index_v1"
WATCHED_PATHS_FILE = "watched_paths.json"
PAGE_SIZE = 10

# --------------------- Elasticsearch Setup -----------------
# Create client
es = Elasticsearch(**ES_CONFIG,basic_auth=("elastic","ibatHI4+LE0v3K6*sZ=w"),verify_certs=False,ssl_show_warn=False)

# Create index with mapping if not exists
def ensure_index():
    if not es.indices.exists(index=INDEX_NAME):
        mapping = {
            "mappings": {
                "properties": {
                    "file_name": {"type": "keyword"},
                    "file_path": {"type": "keyword"},
                    "file_type": {"type": "keyword"},
                    "content": {"type": "text", "analyzer": "standard"},
                    "last_modified": {"type": "date"},
                    "metadata": {"properties": {
                        "page_number": {"type": "integer"},
                        "paragraph_number": {"type": "integer"},
                        "row_index": {"type": "integer"},
                        "columns": {"type": "keyword"}
                    }}
                }
            }
        }
        es.indices.create(index=INDEX_NAME, body=mapping)

ensure_index()

# --------------------- Utility Functions --------------------

def compute_id(file_path: str, locator: str, content: str) -> str:
    """Deterministic id for a file chunk to prevent duplicates."""
    digest = hashlib.sha256()
    raw = f"{file_path}:: {locator} ::{content}".encode("utf-8", errors="ignore")
    digest.update(raw)
    return digest.hexdigest()


def read_txt(file_path):
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    # split into paragraphs by blank lines
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paras:
        paras = [text]
    chunks = []
    for i, p in enumerate(paras, start=1):
        chunks.append((p, {"paragraph_number": i}))
    return chunks


def read_md(file_path):
    # treat md similar to txt
    return read_txt(file_path)


def read_docx(file_path):
    doc = docx.Document(file_path)
    chunks = []
    for i, para in enumerate(doc.paragraphs, start=1):
        txt = para.text.strip()
        if txt:
            chunks.append((txt, {"paragraph_number": i}))
    if not chunks:
        # fallback: read as single
        chunks.append(("", {"paragraph_number": 1}))
    return chunks


def read_pdf(file_path):
    doc = fitz.open(file_path)
    chunks = []
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text = page.get_text("text").strip()
        if text:
            # split page into paragraphs by double newline
            paras = [p.strip() for p in text.split("\n\n") if p.strip()]
            if not paras:
                paras = [text]
            for i, p in enumerate(paras, start=1):
                chunks.append((p, {"page_number": page_num + 1, "paragraph_number": i}))
    return chunks


def read_csv(file_path):
    df = pd.read_csv(file_path, dtype=str, keep_default_na=False)
    chunks = []
    for idx, row in df.iterrows():
        # create a searchable content string
        content = " ".join([f"{col}: {row[col]}" for col in df.columns])
        chunks.append((content, {"row_index": int(idx), "columns": list(df.columns)}))
    return chunks


def read_xlsx(file_path):
    df = pd.read_excel(file_path, dtype=str)
    df = df.fillna("")
    chunks = []
    for idx, row in df.iterrows():
        content = " ".join([f"{col}: {row[col]}" for col in df.columns])
        chunks.append((content, {"row_index": int(idx), "columns": list(df.columns)}))
    return chunks


def get_file_last_modified(file_path):
    try:
        ts = os.path.getmtime(file_path)
        return datetime.datetime.utcfromtimestamp(ts).isoformat() + "Z"
    except Exception:
        return None

# --------------------- Indexing Logic -----------------------

def index_file_chunks(file_path: str):
    """Parse file and index all chunks. Uses deterministic ids so reindex updates instead of duplicate insertion."""
    ext = os.path.splitext(file_path)[1].lower().lstrip('.')
    parser_map = {
        'txt': read_txt,
        'md': read_md,
        'docx': read_docx,
        'pdf': read_pdf,
        'csv': read_csv,
        'xlsx': read_xlsx,
        'xls': read_xlsx
    }
    if ext not in parser_map:
        st.warning(f"Unsupported extension: {ext}")
        return 0

    try:
        chunks = parser_map[ext](file_path)
    except Exception as e:
        st.error(f"Failed to parse {file_path}: {e}")
        return 0

    last_modified = get_file_last_modified(file_path)
    actions = []
    for locator, meta in enumerate(chunks, start=1):
        # note: chunks is list of tuples (content, metadata)
        content, chunk_meta = chunks[locator-1]
        if not content.strip():
            continue
        # locator string helps create ID (paragraph/row/page)
        locator_str = json.dumps(chunk_meta, sort_keys=True)
        doc_id = compute_id(file_path, locator_str, content[:500])
        doc = {
            'file_name': os.path.basename(file_path),
            'file_path': os.path.abspath(file_path),
            'file_type': ext,
            'content': content,
            'last_modified': last_modified,
            'metadata': chunk_meta
        }
        actions.append({
            '_op_type': 'index',
            '_index': INDEX_NAME,
            '_id': doc_id,
            '_source': doc
        })

    if actions:
        helpers.bulk(es, actions)
    return len(actions)


def delete_file_from_index(file_path: str):
    # delete by query on file_path
    try:
        q = {"query": {"term": {"file_path": {"value": os.path.abspath(file_path)}}}}
        es.delete_by_query(index=INDEX_NAME, body=q)
    except Exception as e:
        print("delete error", e)

# --------------------- Watchdog Handler --------------------

class FSHandler(FileSystemEventHandler):
    def __init__(self, watched_exts=None):
        self.watched_exts = watched_exts or {"txt","md","pdf","docx","csv","xlsx","xls"}

    def _is_valid(self, path):
        ext = os.path.splitext(path)[1].lower().lstrip('.')
        return ext in self.watched_exts

    def on_created(self, event):
        if event.is_directory: return
        if not self._is_valid(event.src_path): return
        print(f"Detected created: {event.src_path}")
        index_file_chunks(event.src_path)

    def on_modified(self, event):
        if event.is_directory: return
        if not self._is_valid(event.src_path): return
        print(f"Detected modified: {event.src_path}")
        # re-index: delete previous docs and add new ones
        delete_file_from_index(event.src_path)
        index_file_chunks(event.src_path)

    def on_moved(self, event):
        # treat move as delete old path and index new path
        if not event.is_directory:
            try:
                delete_file_from_index(event.src_path)
            except Exception:
                pass
            if self._is_valid(event.dest_path):
                index_file_chunks(event.dest_path)

    def on_deleted(self, event):
        if event.is_directory: return
        if not self._is_valid(event.src_path): return
        print(f"Detected deleted: {event.src_path}")
        delete_file_from_index(event.src_path)

# --------------------- Watch Manager -----------------------

observer = None

def start_watcher(paths):
    global observer
    if observer and observer.is_alive():
        return
    event_handler = FSHandler()
    observer = Observer()
    for p in paths:
        if os.path.isdir(p):
            observer.schedule(event_handler, path=p, recursive=True)
    observer.start()
    print("Watcher started")

def stop_watcher():
    global observer
    if observer:
        observer.stop()
        observer.join()
        print("Watcher stopped")

# --------------------- Path store --------------------------

def load_watched_paths():
    if os.path.exists(WATCHED_PATHS_FILE):
        try:
            with open(WATCHED_PATHS_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_watched_paths(paths):
    with open(WATCHED_PATHS_FILE, 'w', encoding='utf-8') as f:
        json.dump(paths, f, indent=2)

# --------------------- Search Logic ------------------------

def search_es(query, page=1, file_type=None):
    from_ = (page - 1) * PAGE_SIZE
    body = {
        'from': from_,
        'size': PAGE_SIZE,
        'query': {
            'bool': {
                'must': [
                    { 'match': { 'content': { 'query': query } } }
                ],
                'filter': []
            }
        },
        'highlight': { 'fields': { 'content': {} } }
    }
    if file_type:
        body['query']['bool']['filter'].append({'term': {'file_type': file_type}})

    res = es.search(index=INDEX_NAME, body=body)
    return res

# --------------------- UI / Streamlit ----------------------

st.set_page_config(page_title="File Search Engine", layout="wide")
st.title("🗂️ Streamlit File Search + Elasticsearch")

# Left column: upload/add/watch management
col1, col2 = st.columns([1,2])

with col1:
    st.header("Ingest")
    uploaded_files = st.file_uploader("Upload files", accept_multiple_files=True,
                                      type=['txt','md','pdf','docx','csv','xlsx','xls'])

    if uploaded_files:
        for uf in uploaded_files:
            suffix = os.path.splitext(uf.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uf.read())
                tmp_path = tmp.name
            count = index_file_chunks(tmp_path)
            st.success(f"Indexed {uf.name} -> {count} chunks")

    st.markdown("---")
    st.subheader("Watch folders")
    paths = load_watched_paths()
    st.write("Currently watched paths:")
    for p in paths:
        st.write(f"- {p}")
    new_path = st.text_input("Add folder path to watch (absolute)")
    if st.button("Add path"):
        if os.path.isdir(new_path):
            if new_path not in paths:
                paths.append(new_path)
                save_watched_paths(paths)
                st.success("Path added. Starting initial crawl...")
                # initial crawl
                total = 0
                for root, _, files in os.walk(new_path):
                    for file in files:
                        ext = os.path.splitext(file)[1].lower().lstrip('.')
                        if ext in ['txt','md','pdf','docx','csv','xlsx','xls']:
                            fp = os.path.join(root, file)
                            total += index_file_chunks(fp)
                st.info(f"Indexed {total} chunks from {new_path}")
            else:
                st.warning("Path already monitored")
        else:
            st.error("Path not found or not a directory")

    if st.button("Start/Restart Watcher"):
        paths = load_watched_paths()
        start_watcher(paths)
        st.success("Watcher started for configured paths")

    if st.button("Stop Watcher"):
        stop_watcher()
        st.success("Watcher stopped")

    if st.button("Clear watched paths"):
        save_watched_paths([])
        st.success("Cleared watched paths (does not delete indexed docs)")

with col2:
    st.header("Search")
    query = st.text_input("Enter search query")
    ftype = st.selectbox("Filter by file type (optional)", ["", "txt", "md", "pdf", "docx", "csv", "xlsx"]) 
    page = st.number_input("Page", min_value=1, value=1)

    if st.button("Search") and query:
        res = search_es(query, page=page, file_type=ftype or None)
        total = res['hits']['total']['value'] if isinstance(res['hits']['total'], dict) else res['hits']['total']
        st.write(f"Total hits: {total}")

        hits = res['hits']['hits']
        if not hits:
            st.warning("No results found")
        for h in hits:
            src = h['_source']
            score = h.get('_score', 0)
            last_mod = src.get('last_modified')
            # compute freshness percent
            freshness = "N/A"
            if last_mod:
                lm = datetime.datetime.fromisoformat(last_mod.replace('Z',''))
                days = (datetime.datetime.utcnow() - lm).days
                freshness_pct = max(0, min(100, int(100 - (days * 100 / 365))))
                freshness = f"{freshness_pct}% (modified {days} days ago)"

            # highlight handling
            highlight = ''
            if 'highlight' in h and 'content' in h['highlight']:
                highlight = h['highlight']['content'][0]
            else:
                # fallback truncated content
                highlight = src.get('content','')[:400] + '...'

            st.markdown(f"**File:** {src.get('file_name')}  ")
            st.markdown(f"**Path:** `{src.get('file_path')}`  ")
            st.markdown(f"**Type:** {src.get('file_type')}  | **Confidence:** {round(score, 3)}  | **Freshness:** {freshness}  ")
            # render highlight as HTML/markdown
            st.markdown(highlight, unsafe_allow_html=True)
            st.json(src.get('metadata', {}))
            st.markdown('---')

    # pagination info
    st.caption(f"Results per page: {PAGE_SIZE}. Use Page number input to navigate pages.")

# --------------------- Shutdown Hook -----------------------

def _shutdown():
    try:
        stop_watcher()
    except Exception:
        pass

import atexit
atexit.register(_shutdown)

# --------------------- End of file -------------------------
