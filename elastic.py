# streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
import json
import uuid
from datetime import datetime
from typing import List, Dict, Any, Optional
import os
import tempfile

# Import required libraries
try:
    import lancedb
    from sentence_transformers import SentenceTransformer
    from elasticsearch import Elasticsearch
    import PyPDF2
    from docx import Document
except ImportError as e:
    st.error(f"Missing required library: {e}")
    st.info("Please install: pip install lancedb sentence-transformers elasticsearch PyPDF2 python-docx")
    st.stop()

# Configuration
class Config:
    ELASTICSEARCH_URL = "https://localhost:9200/"
    ELASTICSEARCH_USERNAME = "elastic" # Set if authentication required
    ELASTICSEARCH_PASSWORD = "ibatHI4+LE0v3K6*sZ=w"  # Set if authentication required
    ELASTICSEARCH_API_KEY = None   # Alternative to username/password
    ELASTICSEARCH_CA_CERT = None   # Path to CA certificate for HTTPS
    LANCEDB_PATH = "./lancedb_data"
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    INDEX_NAME = "hybrid_search_docs"
    VECTOR_DIM = 384

@st.cache_resource
def initialize_search_engine():
    """Initialize and cache the search engine"""
    return HybridSearchEngine()

class DocumentProcessor:
    """Process different document types"""
    
    @staticmethod
    def process_pdf(uploaded_file):
        try:
            pdf_reader = PyPDF2.PdfReader(uploaded_file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            return text.strip()
        except Exception as e:
            st.error(f"Error processing PDF: {e}")
            return ""
    
    @staticmethod
    def process_docx(uploaded_file):
        try:
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix='.docx') as tmp_file:
                tmp_file.write(uploaded_file.read())
                tmp_file.flush()
                
                doc = Document(tmp_file.name)
                text = ""
                for paragraph in doc.paragraphs:
                    text += paragraph.text + "\n"
                
                os.unlink(tmp_file.name)
                return text.strip()
        except Exception as e:
            st.error(f"Error processing DOCX: {e}")
            return ""
    
    @staticmethod
    def process_csv(uploaded_file):
        try:
            df = pd.read_csv(uploaded_file)
            return df.to_string()
        except Exception as e:
            st.error(f"Error processing CSV: {e}")
            return ""
    
    @staticmethod
    def process_excel(uploaded_file):
        try:
            df = pd.read_excel(uploaded_file)
            return df.to_string()
        except Exception as e:
            st.error(f"Error processing Excel: {e}")
            return ""

class HybridSearchEngine:
    def __init__(self):
        self.config = Config()
        self.processor = DocumentProcessor()
        self._initialize_components()
    
    def _initialize_components(self):
        """Initialize Elasticsearch, LanceDB, and embedding model"""
        try:
            # Initialize Elasticsearch with authentication
            es_config = [self.config.ELASTICSEARCH_URL]
            es_kwargs = {}
            
            # Handle different authentication methods
            if self.config.ELASTICSEARCH_API_KEY:
                es_kwargs['api_key'] = self.config.ELASTICSEARCH_API_KEY
            elif self.config.ELASTICSEARCH_USERNAME and self.config.ELASTICSEARCH_PASSWORD:
                es_kwargs['http_auth'] = (self.config.ELASTICSEARCH_USERNAME, self.config.ELASTICSEARCH_PASSWORD)
            
            # Handle HTTPS/SSL
            if self.config.ELASTICSEARCH_CA_CERT:
                es_kwargs['ca_certs'] = self.config.ELASTICSEARCH_CA_CERT
                es_kwargs['verify_certs'] = True
            elif self.config.ELASTICSEARCH_URL.startswith('https'):
                es_kwargs['verify_certs'] = False  # For self-signed certificates
            
            self.es_client = Elasticsearch(es_config, **es_kwargs)
            
            # Test connection
            if not self.es_client.ping():
                st.error("Cannot connect to Elasticsearch. Check your connection settings and authentication.")
                return
            
            # Initialize embedding model
            with st.spinner("Loading embedding model..."):
                self.embedding_model = SentenceTransformer(self.config.EMBEDDING_MODEL)
            
            # Initialize LanceDB
            self.lance_db = lancedb.connect(self.config.LANCEDB_PATH)
            
            # Setup indices
            self._setup_elasticsearch()
            self._setup_lancedb()
            
            st.success("Search engine initialized successfully!")
            
        except Exception as e:
            st.error(f"Failed to initialize search engine: {e}")
    
    def _setup_elasticsearch(self):
        """Setup Elasticsearch index"""
        mapping = {
            "mappings": {
                "properties": {
                    "title": {"type": "text", "analyzer": "standard"},
                    "content": {"type": "text", "analyzer": "standard"},
                    "source": {"type": "keyword"},
                    "metadata": {"type": "object"},
                    "created_at": {"type": "date"},
                    "doc_id": {"type": "keyword"}
                }
            }
        }
        
        if not self.es_client.indices.exists(index=self.config.INDEX_NAME):
            self.es_client.indices.create(index=self.config.INDEX_NAME, body=mapping)
    
    def _setup_lancedb(self):
        """Setup LanceDB table"""
        try:
            self.vector_table = self.lance_db.open_table("documents")
        except:
            # Create new table
            empty_data = pd.DataFrame({
                "doc_id": [],
                "title": [],
                "content": [],
                "source": [],
                "metadata": [],
                "vector": [],
                "created_at": []
            })
            self.vector_table = self.lance_db.create_table("documents", empty_data)
    
    def add_document(self, title: str, content: str, source: str, metadata: Dict = None):
        """Add document to both search engines"""
        if metadata is None:
            metadata = {}
        
        doc_id = str(uuid.uuid4())
        timestamp = datetime.now().isoformat()
        
        # Generate embedding
        embedding = self.embedding_model.encode(f"{title} {content}").astype(np.float32)
        
        # Add to Elasticsearch
        es_doc = {
            "doc_id": doc_id,
            "title": title,
            "content": content,
            "source": source,
            "metadata": metadata,
            "created_at": timestamp
        }
        self.es_client.index(index=self.config.INDEX_NAME, id=doc_id, document=es_doc)
        
        # Add to LanceDB
        vector_doc = pd.DataFrame([{
            "doc_id": doc_id,
            "title": title,
            "content": content,
            "source": source,
            "metadata": json.dumps(metadata),
            "vector": embedding.tolist(),
            "created_at": timestamp
        }])
        
        # Update table
        try:
            existing_data = self.vector_table.to_pandas()
            combined_data = pd.concat([existing_data, vector_doc], ignore_index=True)
            self.lance_db.drop_table("documents")
            self.vector_table = self.lance_db.create_table("documents", combined_data)
        except:
            self.vector_table = self.lance_db.create_table("documents", vector_doc)
        
        return doc_id
    
    def keyword_search(self, query: str, limit: int = 10):
        """Elasticsearch keyword search"""
        search_body = {
            "query": {
                "multi_match": {
                    "query": query,
                    "fields": ["title^2", "content"],
                    "fuzziness": "AUTO"
                }
            },
            "size": limit
        }
        
        try:
            response = self.es_client.search(index=self.config.INDEX_NAME, body=search_body)
            return self._format_es_results(response["hits"]["hits"], "keyword")
        except Exception as e:
            st.error(f"Keyword search error: {e}")
            return []
    
    def semantic_search(self, query: str, limit: int = 10):
        """LanceDB semantic search"""
        try:
            query_embedding = self.embedding_model.encode(query).astype(np.float32)
            results = self.vector_table.search(query_embedding.tolist()).limit(limit).to_pandas()
            return self._format_lance_results(results, "semantic")
        except Exception as e:
            st.error(f"Semantic search error: {e}")
            return []
    
    def hybrid_search(self, query: str, limit: int = 10):
        """Combine keyword and semantic search"""
        keyword_results = self.keyword_search(query, limit * 2)
        semantic_results = self.semantic_search(query, limit * 2)
        
        # Combine and deduplicate
        combined = {}
        
        for result in keyword_results:
            result['score'] *= 1.2  # Boost keyword scores
            combined[result['doc_id']] = result
        
        for result in semantic_results:
            if result['doc_id'] in combined:
                # Average scores
                existing = combined[result['doc_id']]
                existing['score'] = (existing['score'] + result['score']) / 2
                existing['search_type'] = 'hybrid'
            else:
                combined[result['doc_id']] = result
        
        # Sort and return top results
        sorted_results = sorted(combined.values(), key=lambda x: x['score'], reverse=True)
        return sorted_results[:limit]
    
    def _format_es_results(self, hits, search_type):
        """Format Elasticsearch results"""
        results = []
        for hit in hits:
            source = hit["_source"]
            results.append({
                "doc_id": source["doc_id"],
                "title": source["title"],
                "content": source["content"][:300] + "..." if len(source["content"]) > 300 else source["content"],
                "source": source["source"],
                "score": hit["_score"],
                "metadata": source.get("metadata", {}),
                "search_type": search_type,
                "created_at": source.get("created_at", "")
            })
        return results
    
    def _format_lance_results(self, df, search_type):
        """Format LanceDB results"""
        results = []
        for _, row in df.iterrows():
            results.append({
                "doc_id": row["doc_id"],
                "title": row["title"],
                "content": row["content"][:300] + "..." if len(row["content"]) > 300 else row["content"],
                "source": row["source"],
                "score": 1.0 - row["_distance"],  # Convert distance to similarity
                "metadata": json.loads(row["metadata"]) if row["metadata"] else {},
                "search_type": search_type,
                "created_at": row.get("created_at", "")
            })
        return results
    
    def get_stats(self):
        """Get system statistics"""
        try:
            es_count = self.es_client.count(index=self.config.INDEX_NAME)["count"]
            lance_count = len(self.vector_table.to_pandas()) if hasattr(self, 'vector_table') else 0
            
            return {
                "elasticsearch_docs": es_count,
                "lancedb_docs": lance_count,
                "embedding_model": self.config.EMBEDDING_MODEL,
                "vector_dimension": self.config.VECTOR_DIM
            }
        except Exception as e:
            return {"error": str(e)}

# Streamlit App
def main():
    st.set_page_config(
        page_title="Hybrid Search System",
        page_icon="🔍",
        layout="wide"
    )
    
    st.title("🔍 Hybrid Search System")
    st.markdown("**Elasticsearch + LanceDB + Semantic Embeddings**")
    
    # Initialize search engine
    if 'search_engine' not in st.session_state:
        with st.spinner("Initializing search engine..."):
            st.session_state.search_engine = initialize_search_engine()
    
    search_engine = st.session_state.search_engine
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Elasticsearch configuration
        with st.expander("🔧 Elasticsearch Settings"):
            es_url = st.text_input("Elasticsearch URL:", value=Config.ELASTICSEARCH_URL)
            
            auth_method = st.selectbox("Authentication:", ["None", "Username/Password", "API Key"])
            
            if auth_method == "Username/Password":
                es_username = st.text_input("Username:", value=Config.ELASTICSEARCH_USERNAME or "")
                es_password = st.text_input("Password:", type="password", value=Config.ELASTICSEARCH_PASSWORD or "")
                if st.button("Update Auth"):
                    Config.ELASTICSEARCH_USERNAME = es_username
                    Config.ELASTICSEARCH_PASSWORD = es_password
                    st.success("Authentication updated!")
            
            elif auth_method == "API Key":
                es_api_key = st.text_input("API Key:", type="password", value=Config.ELASTICSEARCH_API_KEY or "")
                if st.button("Update API Key"):
                    Config.ELASTICSEARCH_API_KEY = es_api_key
                    st.success("API Key updated!")
            
            # SSL/HTTPS settings
            use_https = st.checkbox("Use HTTPS", value=Config.ELASTICSEARCH_URL.startswith('https'))
            if use_https and not Config.ELASTICSEARCH_URL.startswith('https'):
                Config.ELASTICSEARCH_URL = Config.ELASTICSEARCH_URL.replace('http://', 'https://')
        
        st.info(f"**Current ES URL**: {Config.ELASTICSEARCH_URL}")
        st.info(f"**LanceDB Path**: {Config.LANCEDB_PATH}")
        st.info(f"**Embedding Model**: {Config.EMBEDDING_MODEL}")
        
        # Connection test
        if st.button("🔌 Test ES Connection"):
            try:
                if hasattr(search_engine, 'es_client') and search_engine.es_client.ping():
                    st.success("✅ Elasticsearch connected!")
                else:
                    st.error("❌ Cannot connect to Elasticsearch")
            except Exception as e:
                st.error(f"❌ Connection error: {e}")
        
        # System stats
        if st.button("📊 Refresh Stats"):
            stats = search_engine.get_stats()
            if "error" not in stats:
                st.metric("ES Documents", stats["elasticsearch_docs"])
                st.metric("Vector Documents", stats["lancedb_docs"])
            else:
                st.error(stats["error"])
    
    # Main tabs
    tab1, tab2, tab3 = st.tabs(["🔍 Search", "📁 Upload Documents", "📊 Statistics"])
    
    with tab1:
        st.header("Search Documents")
        
        # Search form
        col1, col2, col3 = st.columns([3, 1, 1])
        
        with col1:
            query = st.text_input("Enter your search query:", placeholder="What are you looking for?")
        
        with col2:
            search_type = st.selectbox(
                "Search Type:",
                ["hybrid", "keyword", "semantic"],
                help="Hybrid combines both keyword and semantic search"
            )
        
        with col3:
            limit = st.selectbox("Results:", [5, 10, 20, 50])
        
        # Search button
        if st.button("🔍 Search", type="primary") and query:
            with st.spinner(f"Performing {search_type} search..."):
                if search_type == "keyword":
                    results = search_engine.keyword_search(query, limit)
                elif search_type == "semantic":
                    results = search_engine.semantic_search(query, limit)
                else:  # hybrid
                    results = search_engine.hybrid_search(query, limit)
            
            # Display results
            if results:
                st.success(f"Found {len(results)} results")
                
                for i, result in enumerate(results):
                    with st.expander(f"📄 {result['title']} (Score: {result['score']:.3f})"):
                        col1, col2 = st.columns([2, 1])
                        
                        with col1:
                            st.write(f"**Content:** {result['content']}")
                            if result['metadata']:
                                st.write(f"**Metadata:** {result['metadata']}")
                        
                        with col2:
                            st.write(f"**Source:** {result['source']}")
                            st.write(f"**Search Type:** {result['search_type']}")
                            st.write(f"**Doc ID:** {result['doc_id'][:8]}...")
                            if result['created_at']:
                                st.write(f"**Created:** {result['created_at'][:10]}")
            else:
                st.warning("No results found. Try different keywords or search type.")
    
    with tab2:
        st.header("Upload and Index Documents")
        
        # Manual text input
        st.subheader("📝 Add Text Document")
        with st.form("text_document"):
            title = st.text_input("Document Title:", placeholder="Enter document title")
            source = st.text_input("Source/Category:", placeholder="e.g., reports, manuals, articles")
            content = st.text_area("Document Content:", height=200, placeholder="Paste your document content here...")
            
            # Additional metadata
            with st.expander("📋 Additional Metadata (Optional)"):
                author = st.text_input("Author:")
                tags = st.text_input("Tags (comma-separated):")
                custom_field = st.text_input("Custom Field:")
            
            if st.form_submit_button("📤 Add Document", type="primary"):
                if title and content and source:
                    metadata = {}
                    if author:
                        metadata['author'] = author
                    if tags:
                        metadata['tags'] = [tag.strip() for tag in tags.split(',')]
                    if custom_field:
                        metadata['custom_field'] = custom_field
                    
                    with st.spinner("Adding document to search index..."):
                        doc_id = search_engine.add_document(title, content, source, metadata)
                        st.success(f"✅ Document added successfully! ID: {doc_id[:8]}...")
                else:
                    st.error("Please fill in all required fields (Title, Content, Source)")
        
        st.divider()
        
        # File upload
        st.subheader("📁 Upload Files")
        uploaded_files = st.file_uploader(
            "Choose files to upload:",
            type=['pdf', 'docx', 'csv', 'xlsx', 'xls', 'txt'],
            accept_multiple_files=True,
            help="Supported formats: PDF, Word, Excel, CSV, Text files"
        )
        
        if uploaded_files:
            # Batch metadata for uploaded files
            col1, col2 = st.columns(2)
            with col1:
                batch_source = st.text_input("Source for all files:", placeholder="e.g., uploaded_documents")
            with col2:
                batch_author = st.text_input("Author for all files (optional):")
            
            if st.button("📤 Process and Index Files", type="primary"):
                if batch_source:
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    for i, uploaded_file in enumerate(uploaded_files):
                        status_text.text(f"Processing {uploaded_file.name}...")
                        
                        # Process file based on type
                        content = ""
                        file_ext = uploaded_file.name.split('.')[-1].lower()
                        
                        if file_ext == 'pdf':
                            content = search_engine.processor.process_pdf(uploaded_file)
                        elif file_ext == 'docx':
                            content = search_engine.processor.process_docx(uploaded_file)
                        elif file_ext in ['csv']:
                            content = search_engine.processor.process_csv(uploaded_file)
                        elif file_ext in ['xlsx', 'xls']:
                            content = search_engine.processor.process_excel(uploaded_file)
                        elif file_ext == 'txt':
                            content = uploaded_file.read().decode('utf-8', errors='ignore')
                        
                        if content:
                            metadata = {
                                'filename': uploaded_file.name,
                                'file_type': file_ext,
                                'file_size': len(uploaded_file.getvalue())
                            }
                            if batch_author:
                                metadata['author'] = batch_author
                            
                            # Use filename as title if no title provided
                            title = uploaded_file.name.rsplit('.', 1)[0]
                            
                            doc_id = search_engine.add_document(title, content, batch_source, metadata)
                            st.success(f"✅ {uploaded_file.name} indexed successfully!")
                        else:
                            st.error(f"❌ Failed to process {uploaded_file.name}")
                        
                        progress_bar.progress((i + 1) / len(uploaded_files))
                    
                    status_text.text("All files processed!")
                    st.balloons()
                else:
                    st.error("Please provide a source for the uploaded files")
    
    with tab3:
        st.header("System Statistics")
        
        if st.button("🔄 Refresh Statistics"):
            stats = search_engine.get_stats()
            
            if "error" not in stats:
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric(
                        label="📊 Elasticsearch Docs",
                        value=stats["elasticsearch_docs"]
                    )
                
                with col2:
                    st.metric(
                        label="🔢 Vector Docs",
                        value=stats["lancedb_docs"]
                    )
                
                with col3:
                    st.metric(
                        label="🧠 Embedding Model",
                        value=stats["embedding_model"]
                    )
                
                with col4:
                    st.metric(
                        label="📐 Vector Dimensions",
                        value=stats["vector_dimension"]
                    )
                
                # Configuration details
                st.subheader("🔧 System Configuration")
                config_data = {
                    "Parameter": [
                        "Elasticsearch URL",
                        "LanceDB Path", 
                        "Embedding Model",
                        "Vector Dimensions",
                        "Index Name"
                    ],
                    "Value": [
                        Config.ELASTICSEARCH_URL,
                        Config.LANCEDB_PATH,
                        Config.EMBEDDING_MODEL,
                        Config.VECTOR_DIM,
                        Config.INDEX_NAME
                    ]
                }
                st.table(pd.DataFrame(config_data))
            else:
                st.error(f"Error getting statistics: {stats['error']}")

if __name__ == "__main__":
    main()