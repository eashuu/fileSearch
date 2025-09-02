"""
streamlit_elasticsearch_search_app_improved.py

Improved Google-style UI + multi-route Streamlit app around your existing
Elasticsearch-backed file ingest + watcher system.

Features:
- Multi-page (Search / Ingest / Watched Folders)
- Centered Google-like search bar on the Search page
- Web-style paginated results (page numbers, Prev/Next, ellipses)
- ***Grouped result UI: Multiple hits from the same file appear in one card***
- ***Abstracted file paths in UI for privacy***
- Ingest page to upload files (same parsers as before)
- Watched Folders page to add/remove monitored folders, start/stop watcher, and trigger initial crawl
- Deterministic document IDs, chunking, metadata, and highlighting support (relies on ES highlight)
- Safe handling for Elasticsearch connectivity errors

Requirements (same as yours):
pip install streamlit elasticsearch pandas python-docx PyMuPDF watchdog openpyxl

Run:
streamlit run streamlit_elasticsearch_search_app_improved.py
"""

import streamlit as st
from elasticsearch import Elasticsearch, helpers
import os, tempfile, json, hashlib, time, threading, datetime
import pandas as pd
import docx
import fitz  # PyMuPDF
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from collections import defaultdict # Import defaultdict for grouping

# ------------------------- CONFIG -------------------------
ES_CONFIG = {
    "hosts": ["https://localhost:9200"],
    # "basic_auth": ("user","pass")  # uncomment and set if needed
}
INDEX_NAME = "files_index_v1"
WATCHED_PATHS_FILE = "watched_paths.json"
PAGE_SIZE = 10
SUPPORTED_EXTS = {'txt','md','pdf','docx','csv','xlsx','xls'}

# --------------------- Elasticsearch Setup -----------------
try:
    # NOTE: You may need to adjust your authentication details here
    es = Elasticsearch(**ES_CONFIG,basic_auth=("elastic","ibatHI4+LE0v3K6*sZ=w"),verify_certs=False,ssl_show_warn=False)
except Exception as e:
    es = None
    print("Elasticsearch client could not be created:", e)

def ensure_index():
    global es
    if not es:
        return
    try:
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
    except Exception as e:
        st.warning(f"Unable to create/check index: {e}")

if es:
    ensure_index()

# --------------------- Utility Functions --------------------

def compute_id(file_path: str, locator: str, content: str) -> str:
    digest = hashlib.sha256()
    raw = f"{file_path}:: {locator} ::{content}".encode("utf-8", errors="ignore")
    digest.update(raw)
    return digest.hexdigest()

def read_txt(file_path):
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paras:
        paras = [text]
    chunks = []
    for i, p in enumerate(paras, start=1):
        chunks.append((p, {"paragraph_number": i}))
    return chunks

def read_md(file_path):
    return read_txt(file_path)

def read_docx(file_path):
    doc = docx.Document(file_path)
    chunks = []
    for i, para in enumerate(doc.paragraphs, start=1):
        txt = para.text.strip()
        if txt:
            chunks.append((txt, {"paragraph_number": i}))
    if not chunks:
        chunks.append(("", {"paragraph_number": 1}))
    return chunks

def read_pdf(file_path):
    doc = fitz.open(file_path)
    chunks = []
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text = page.get_text("text").strip()
        if text:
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
    """Parse file and index all chunks. Returns number of indexed chunks."""
    global es
    if not es:
        st.error("Elasticsearch client not available.")
        return 0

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
    for idx, chunk in enumerate(chunks, start=1):
        content, chunk_meta = chunk
        if not str(content).strip():
            continue
        locator_str = json.dumps(chunk_meta, sort_keys=True)
        doc_id = compute_id(file_path, locator_str, str(content)[:500])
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
        try:
            helpers.bulk(es, actions)
        except Exception as e:
            st.warning(f"Bulk index error for {file_path}: {e}")
            # try indexing one by one
            for a in actions:
                try:
                    es.index(index=INDEX_NAME, id=a['_id'], document=a['_source'])
                except Exception as ex:
                    print("single index error:", ex)
    return len(actions)

def delete_file_from_index(file_path: str):
    global es
    if not es:
        return
    try:
        q = {"query": {"term": {"file_path": {"value": os.path.abspath(file_path)}}}}
        es.delete_by_query(index=INDEX_NAME, body=q, refresh=True)
    except Exception as e:
        print("delete error", e)

# --------------------- Watchdog Handler --------------------

class FSHandler(FileSystemEventHandler):
    def __init__(self, watched_exts=None):
        self.watched_exts = watched_exts or SUPPORTED_EXTS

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
        delete_file_from_index(event.src_path)
        index_file_chunks(event.src_path)

    def on_moved(self, event):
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
observer_lock = threading.Lock()

def start_watcher(paths):
    global observer
    if observer and observer.is_alive():
        return
    event_handler = FSHandler()
    obs = Observer()
    for p in paths:
        if os.path.isdir(p):
            obs.schedule(event_handler, path=p, recursive=True)
    obs.start()
    with observer_lock:
        observer = obs
    print("Watcher started")

def stop_watcher():
    global observer
    with observer_lock:
        if observer:
            observer.stop()
            observer.join()
            print("Watcher stopped")
            observer = None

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
    global es
    if not es:
        raise RuntimeError("Elasticsearch client not available.")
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
        'highlight': { 'fields': { 'content': { "fragment_size": 250, "number_of_fragments": 1 } } }
    }
    if file_type:
        body['query']['bool']['filter'].append({'term': {'file_type': file_type}})
    res = es.search(index=INDEX_NAME, body=body)
    return res

def get_total_pages(total_hits):
    return max(1, (total_hits + PAGE_SIZE - 1) // PAGE_SIZE)

# --------------------- UI Helpers --------------------------

st.set_page_config(page_title="File Search Engine", layout="wide")

def abstract_path_display(p: str) -> str:
    """Creates a shorter, less revealing path for display purposes."""
    if not p or not isinstance(p, str):
        return ""
    p = os.path.normpath(p)
    parts = p.split(os.sep)
    # Show last two parts of the path, e.g., ".../parent_dir/file.txt"
    if len(parts) > 2:
        return f"...{os.sep}{os.path.join(*parts[-2:])}"
    return p # Return the original if it's already short

# Navigation using sidebar
if "current_route" not in st.session_state:
    st.session_state.current_route = "Search"

routes = ["Search", "Ingest", "Watched Folders"]
with st.sidebar:
    st.title("🗂️ File Search")
    for r in routes:
        if st.button(r, key=f"nav_{r}"):
            st.session_state.current_route = r
    st.markdown("---")
    st.write("Elasticsearch:")
    if es:
        try:
            info = es.info()
            st.success("Connected")
            st.caption(f"cluster: {info.get('cluster_name','-')}")
        except Exception as e:
            st.error("ES unreachable")
            st.caption(str(e))
    else:
        st.error("ES client not initialized")

# A simple CSS block to make UI look nicer
st.markdown(
    """
    <style>
    .search-box{
        display:flex; justify-content:center; align-items:center; width:100%;
    }
    .search-input{
        width:60%;
        padding:12px 18px;
        border-radius:28px;
        border:1px solid #ddd;
        box-shadow: rgba(0,0,0,0.03) 0px 1px 3px;
        font-size:18px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# --------------------- SEARCH PAGE -------------------------
if st.session_state.current_route == "Search":
    st.markdown("<h1 style='text-align:center'>🔎 Search Files</h1>", unsafe_allow_html=True)

    # Centered search bar
    query_col1, query_col2, query_col3 = st.columns([1,8,1])
    with query_col2:
        q = st.text_input("", value=st.session_state.get("last_query",""),
                          placeholder="Search your indexed files (try: error, invoice, TODOs...)",
                          key="search_input", label_visibility="collapsed")
        search_row = st.container()
        with search_row:
            col_a, col_b = st.columns([4,1])
            with col_a:
                pass
            with col_b:
                if st.button("Search", key="search_button", use_container_width=True):
                    st.session_state.last_query = q
                    st.session_state.current_page = 1

    # Filters row
    f1, f2, f3 = st.columns([1,1,8])
    with f1:
        ftype = st.selectbox("File type", [""] + sorted(list(SUPPORTED_EXTS)), key="filter_type")
    with f2:
        # quick freshness filter (not implemented server-side, just UI for future)
        freshness_filter = st.selectbox("Freshness", ["Any","Last 7 days","Last 30 days","Last 365 days"], index=0)

    # initialize
    if "current_page" not in st.session_state:
        st.session_state.current_page = 1
    if "last_query" not in st.session_state:
        st.session_state.last_query = ""

    # Trigger search if we have query set and user hit Search or navigated pages
    results_container = st.container()
    if st.session_state.get("last_query"):
        q_text = st.session_state.last_query
        page = st.session_state.current_page
        try:
            res = search_es(q_text, page=page, file_type=(ftype or None))
            hits_total_obj = res.get('hits', {}).get('total', 0)
            total_hits = hits_total_obj['value'] if isinstance(hits_total_obj, dict) else hits_total_obj
            hits = res.get('hits', {}).get('hits', [])
            st.session_state.search_results = hits # Store results in session state
        except Exception as e:
            st.error(f"Search failed: {e}")
            st.session_state.search_results = []
            total_hits = 0

        with results_container:
            st.markdown(f"**About {total_hits} results** for `{q_text}`")
            st.markdown("---")

            # --- Group results by file_path ---
            grouped_results = defaultdict(list)
            if st.session_state.search_results:
                for hit in st.session_state.search_results:
                    grouped_results[hit['_source']['file_path']].append(hit)

            if not grouped_results:
                st.warning("No results found")
            else:
                # Outer loop iterates through each FILE
                for file_path, hits_for_file in grouped_results.items():
                    # Get common info from the first hit
                    first_hit_src = hits_for_file[0]['_source']
                    file_name = first_hit_src['file_name']

                    # --- RENDER FILE-LEVEL CARD HEADER (with abstracted path) ---
                    st.markdown(f"### {file_name}")
                    st.caption(abstract_path_display(file_path))

                    # --- RENDER EACH SNIPPET FROM THAT FILE ---
                    # Inner loop iterates through each HIT in the file
                    for i, h in enumerate(hits_for_file):
                        src = h['_source']
                        score = round(h['_score'], 2)
                        
                        # Use highlight if available, otherwise snippet
                        if h.get("highlight"):
                            highlight = h["highlight"]["content"][0]
                        else:
                            highlight = src["content"][:250] + ("..." if len(src["content"]) > 250 else "")

                        st.write(highlight, unsafe_allow_html=True)

                        # Display snippet-specific metadata
                        metadata = src.get('metadata', {})
                        meta_parts = []
                        if 'page_number' in metadata:
                            meta_parts.append(f"Page: {metadata['page_number']}")
                        if 'paragraph_number' in metadata:
                            meta_parts.append(f"Para: {metadata['paragraph_number']}")
                        if 'row_index' in metadata:
                            meta_parts.append(f"Row: {metadata['row_index']}")
                        meta_parts.append(f"Confidence: {score}")

                        st.caption(" | ".join(meta_parts))

                        # Add a light separator between snippets within the same file card
                        if i < len(hits_for_file) - 1:
                            st.markdown("<hr style='margin-top: 0.5rem; margin-bottom: 0.5rem; border-top: 1px solid #444;'>", unsafe_allow_html=True)
                    
                    st.divider() # Main divider between file cards

                # --- PAGINATION (remains the same) ---
                total_pages = get_total_pages(total_hits)
                if total_pages > 1:
                    cur = st.session_state.current_page
                    
                    pagination_items = []
                    if cur > 1:
                        pagination_items.append("Prev")

                    PAGE_WINDOW = 5
                    start = max(1, cur - PAGE_WINDOW // 2)
                    end = min(total_pages, start + PAGE_WINDOW - 1)
                    
                    if start > 1:
                        pagination_items.append(1)
                        if start > 2:
                            pagination_items.append("...")
                    
                    for p in range(start, end + 1):
                        pagination_items.append(p)
                        
                    if end < total_pages:
                        if end < total_pages - 1:
                            pagination_items.append("...")
                        pagination_items.append(total_pages)
                    
                    if cur < total_pages:
                        pagination_items.append("Next")

                    cols = st.columns(len(pagination_items))
                    for i, item in enumerate(pagination_items):
                        with cols[i]:
                            if item == "Prev":
                                if st.button("Prev", key="prev_page", use_container_width=True):
                                    st.session_state.current_page = max(1, cur - 1)
                                    st.rerun()
                            elif item == "Next":
                                if st.button("Next", key="next_page", use_container_width=True):
                                    st.session_state.current_page = min(total_pages, cur + 1)
                                    st.rerun()
                            elif item == "...":
                                st.write("...",)
                            else: # Page number
                                if item == cur:
                                    st.markdown(f"**{item}**")
                                else:
                                    if st.button(str(item), key=f"pg_{item}", use_container_width=True):
                                        st.session_state.current_page = item
                                        st.rerun()

# --------------------- INGEST PAGE -------------------------
elif st.session_state.current_route == "Ingest":
    st.header("📤 Ingest Files")
    st.write("Upload files to parse & index (txt, md, pdf, docx, csv, xlsx, xls).")
    uploaded_files = st.file_uploader("Upload files", accept_multiple_files=True,
                                      type=list(SUPPORTED_EXTS))
    if uploaded_files:
        total_indexed = 0
        for uf in uploaded_files:
            suffix = os.path.splitext(uf.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uf.read())
                tmp_path = tmp.name
            count = index_file_chunks(tmp_path)
            total_indexed += count
            st.success(f"Indexed {uf.name} -> {count} chunks")
        st.info(f"Total indexed: {total_indexed} chunks")

    st.markdown("---")
    st.subheader("Manual index a folder (one-time crawl)")
    folder_to_crawl = st.text_input("Absolute folder path to crawl", key="crawl_path_input")
    if st.button("Crawl folder"):
        if os.path.isdir(folder_to_crawl):
            total = 0
            with st.spinner(f"Crawling folder '{os.path.basename(folder_to_crawl)}'..."):
                for root, _, files in os.walk(folder_to_crawl):
                    for file in files:
                        ext = os.path.splitext(file)[1].lower().lstrip('.')
                        if ext in SUPPORTED_EXTS:
                            fp = os.path.join(root, file)
                            total += index_file_chunks(fp)
            st.success(f"Crawled and indexed {total} chunks from folder '{os.path.basename(folder_to_crawl)}'")
        else:
            st.error("Folder not found or not a directory")

# --------------------- WATCHED FOLDERS PAGE -------------------------
elif st.session_state.current_route == "Watched Folders":
    st.header("📁 Watched Folders")
    paths = load_watched_paths()
    st.write("Configured watched paths:")
    if paths:
        for p in paths:
            st.write(f"- `{abstract_path_display(p)}`")
    else:
        st.caption("No folders are being watched.")
        
    st.markdown("---")
    st.subheader("Add folder to watch")
    new_path = st.text_input("Add folder path to watch (absolute)", key="add_watch_input")
    if st.button("Add path to watch"):
        if os.path.isdir(new_path):
            if new_path not in paths:
                paths.append(new_path)
                save_watched_paths(paths)
                # initial crawl
                st.info(f"Path added. Starting initial crawl for {abstract_path_display(new_path)}...")
                total = 0
                with st.spinner(f"Crawling {abstract_path_display(new_path)}..."):
                    for root, _, files in os.walk(new_path):
                        for file in files:
                            ext = os.path.splitext(file)[1].lower().lstrip('.')
                            if ext in SUPPORTED_EXTS:
                                fp = os.path.join(root, file)
                                total += index_file_chunks(fp)
                st.success(f"Indexed {total} chunks from {abstract_path_display(new_path)}")
                st.rerun()
            else:
                st.warning("Path already monitored")
        else:
            st.error("Path not found or not a directory")

    st.markdown("---")
    col_a, col_b, col_c = st.columns([1,1,1])
    with col_a:
        if st.button("Start Watcher"):
            pth = load_watched_paths()
            if not pth:
                st.warning("No paths configured to watch")
            else:
                try:
                    start_watcher(pth)
                    st.success("Watcher started")
                except Exception as e:
                    st.error(f"Failed to start watcher: {e}")
    with col_b:
        if st.button("Stop Watcher"):
            try:
                stop_watcher()
                st.success("Watcher stopped")
            except Exception as e:
                st.error(f"Failed to stop watcher: {e}")
    with col_c:
        if st.button("Clear watched paths"):
            save_watched_paths([])
            st.success("Cleared watched paths (does not delete indexed docs)")
            st.rerun()

    st.markdown("---")
    if paths:
        st.subheader("Remove a watched path")
        rem_path = st.selectbox("Select path to remove", [""] + paths, key="remove_watch_select", format_func=abstract_path_display)
        if st.button("Remove selected path"):
            if rem_path:
                new = [p for p in paths if p != rem_path]
                save_watched_paths(new)
                st.success(f"Removed {abstract_path_display(rem_path)}")
                st.rerun()
            else:
                st.warning("Select a path first")

# --------------------- Shutdown Hook -----------------------

def _shutdown():
    try:
        stop_watcher()
    except Exception:
        pass

import atexit
atexit.register(_shutdown)