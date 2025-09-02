# requirements.txt
"""
# Core search and embeddings
elasticsearch==8.11.0
sentence-transformers==2.2.2
lancedb==0.4.0

# Document processing
pandas==2.1.4
PyMuPDF==1.23.8  # Better than PyPDF2
python-docx==1.1.0
openpyxl==3.1.2
beautifulsoup4==4.12.2

# API and web interface
fastapi==0.104.1
uvicorn==0.24.0
streamlit==1.28.0

# Utilities
numpy==1.24.3
tqdm==4.66.1
python-multipart==0.0.6
python-dotenv==1.0.0
"""

import os
import json
import uuid
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union
from datetime import datetime
import logging

import pandas as pd
import numpy as np
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer, CrossEncoder
import lancedb
from elasticsearch import Elasticsearch
from tqdm import tqdm
import streamlit as st
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Config:
    """Configuration class with environment variable support"""
    
    # Elasticsearch settings (HTTPS with authentication)
    ELASTICSEARCH_URL = os.getenv("ELASTICSEARCH_URL", "https://localhost:9200")
    ELASTICSEARCH_USERNAME = os.getenv("ELASTICSEARCH_USERNAME", "elastic")  # Default username
    ELASTICSEARCH_PASSWORD = os.getenv("ELASTICSEARCH_PASSWORD")  # Required
    ELASTICSEARCH_API_KEY = os.getenv("ELASTICSEARCH_API_KEY")
    ELASTICSEARCH_VERIFY_CERTS = os.getenv("ELASTICSEARCH_VERIFY_CERTS", "false").lower() == "true"
    
    # Vector database settings
    LANCEDB_PATH = os.getenv("LANCEDB_PATH", "./search_index")
    
    # Model settings
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")  # Better than all-MiniLM
    RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-2-v2")
    
    # Search settings
    INDEX_NAME = "hybrid_search"
    CHUNK_SIZE = 500  # Characters per chunk
    CHUNK_OVERLAP = 50  # Overlap between chunks
    TOP_K_RETRIEVAL = 50  # Retrieve more for reranking
    FINAL_TOP_K = 10  # Final results after reranking

class DocumentChunker:
    """Smart document chunking for different data types"""
    
    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def chunk_text(self, text: str, metadata: Dict = None) -> List[Dict]:
        """Chunk text into overlapping segments"""
        if not text.strip():
            return []
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            
            # Try to break at sentence/paragraph boundaries
            if end < len(text):
                # Look for sentence ending
                last_period = text.rfind('.', start, end)
                last_newline = text.rfind('\n', start, end)
                
                if last_period > start + self.chunk_size // 2:
                    end = last_period + 1
                elif last_newline > start + self.chunk_size // 2:
                    end = last_newline
            
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunk = {
                    'content': chunk_text,
                    'start_pos': start,
                    'end_pos': end,
                    'metadata': metadata or {}
                }
                chunks.append(chunk)
            
            start = max(start + self.chunk_size - self.overlap, end)
        
        return chunks
    
    def chunk_csv_rows(self, df: pd.DataFrame, metadata: Dict = None) -> List[Dict]:
        """Convert CSV rows to searchable chunks"""
        chunks = []
        
        for idx, row in df.iterrows():
            # Convert row to text representation
            row_text = " | ".join([f"{col}: {val}" for col, val in row.items() if pd.notna(val)])
            
            chunk_metadata = {
                'row_index': idx,
                'columns': list(df.columns),
                'data_type': 'csv_row',
                **(metadata or {})
            }
            
            chunk = {
                'content': row_text,
                'start_pos': idx,
                'end_pos': idx + 1,
                'metadata': chunk_metadata,
                'structured_data': row.to_dict()
            }
            chunks.append(chunk)
        
        return chunks
    
    def chunk_pdf_pages(self, pdf_path: str, metadata: Dict = None) -> List[Dict]:
        """Extract and chunk PDF content by pages/paragraphs"""
        chunks = []
        
        try:
            doc = fitz.open(pdf_path)
            
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text()
                
                if text.strip():
                    page_metadata = {
                        'page_number': page_num + 1,
                        'data_type': 'pdf_page',
                        **(metadata or {})
                    }
                    
                    # Chunk the page text
                    page_chunks = self.chunk_text(text, page_metadata)
                    chunks.extend(page_chunks)
            
            doc.close()
        except Exception as e:
            logger.error(f"Error processing PDF {pdf_path}: {e}")
        
        return chunks

class SearchEngine:
    """Production-grade hybrid search engine"""
    
    def __init__(self, config: Config = None):
        self.config = config or Config()
        self.chunker = DocumentChunker(
            chunk_size=self.config.CHUNK_SIZE,
            overlap=self.config.CHUNK_OVERLAP
        )
        
        # Initialize components
        self._setup_elasticsearch()
        self._setup_vector_store()
        self._setup_models()
        
    def _setup_elasticsearch(self):
        """Initialize Elasticsearch with HTTPS authentication"""
        try:
            es_kwargs = {
                'verify_certs': self.config.ELASTICSEARCH_VERIFY_CERTS,
                'ssl_show_warn': False  # Suppress SSL warnings for self-signed certs
            }
            
            # Authentication is required
            if self.config.ELASTICSEARCH_API_KEY:
                es_kwargs['api_key'] = self.config.ELASTICSEARCH_API_KEY
            elif self.config.ELASTICSEARCH_USERNAME and self.config.ELASTICSEARCH_PASSWORD:
                es_kwargs['http_auth'] = (
                    self.config.ELASTICSEARCH_USERNAME,
                    self.config.ELASTICSEARCH_PASSWORD
                )
            else:
                raise ValueError("Elasticsearch authentication required! Set ELASTICSEARCH_USERNAME/PASSWORD or ELASTICSEARCH_API_KEY")
            
            self.es_client = Elasticsearch([self.config.ELASTICSEARCH_URL], **es_kwargs)
            
            # Test connection with authentication
            if not self.es_client.ping():
                raise ConnectionError("Cannot connect to Elasticsearch. Check URL and credentials.")
            
            # Test authentication by getting cluster info
            cluster_info = self.es_client.info()
            logger.info(f"Connected to Elasticsearch {cluster_info['version']['number']}")
            
            # Create index with optimized mapping
            self._create_es_index()
            logger.info("Elasticsearch initialized successfully with authentication")
            
        except Exception as e:
            logger.error(f"Elasticsearch setup failed: {e}")
            logger.error("Make sure Elasticsearch is running on https://localhost:9200 with valid credentials")
            raise
    
    def _setup_vector_store(self):
        """Initialize LanceDB vector store"""
        try:
            self.lance_db = lancedb.connect(self.config.LANCEDB_PATH)
            
            # Try to open existing table
            try:
                self.vector_table = self.lance_db.open_table("documents")
            except:
                # Create new table with schema
                empty_data = pd.DataFrame({
                    "doc_id": [],
                    "chunk_id": [],
                    "content": [],
                    "source": [],
                    "metadata": [],
                    "vector": [],
                    "created_at": []
                })
                self.vector_table = self.lance_db.create_table("documents", empty_data)
            
            logger.info("LanceDB initialized successfully")
            
        except Exception as e:
            logger.error(f"LanceDB setup failed: {e}")
            raise
    
    def _setup_models(self):
        """Initialize embedding and reranking models"""
        try:
            # Load embedding model
            self.embedding_model = SentenceTransformer(self.config.EMBEDDING_MODEL)
            
            # Load reranker for hybrid search
            self.reranker = CrossEncoder(self.config.RERANKER_MODEL)
            
            logger.info(f"Models loaded: {self.config.EMBEDDING_MODEL}, {self.config.RERANKER_MODEL}")
            
        except Exception as e:
            logger.error(f"Model setup failed: {e}")
            raise
    
    def _create_es_index(self):
        """Create optimized Elasticsearch index"""
        mapping = {
            "mappings": {
                "properties": {
                    "doc_id": {"type": "keyword"},
                    "chunk_id": {"type": "keyword"},
                    "content": {
                        "type": "text",
                        "analyzer": "standard",
                        "fields": {
                            "exact": {"type": "keyword"}
                        }
                    },
                    "source": {"type": "keyword"},
                    "metadata": {
                        "type": "object",
                        "dynamic": True
                    },
                    "structured_data": {
                        "type": "object",
                        "dynamic": True
                    },
                    "created_at": {"type": "date"}
                }
            },
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "analysis": {
                    "analyzer": {
                        "custom_standard": {
                            "type": "standard",
                            "stopwords": "_english_"
                        }
                    }
                }
            }
        }
        
        if not self.es_client.indices.exists(index=self.config.INDEX_NAME):
            self.es_client.indices.create(index=self.config.INDEX_NAME, body=mapping)
    
    def add_documents(self, data_path: str, source_name: str, data_type: str = "auto") -> str:
        """
        Add documents from a data path
        
        Args:
            data_path: Path to data file/directory
            source_name: Name/category for the data source
            data_type: Type of data (auto, csv, pdf, txt, etc.)
        
        Returns:
            Document ID for tracking
        """
        doc_id = str(uuid.uuid4())
        path = Path(data_path)
        
        if not path.exists():
            raise FileNotFoundError(f"Data path not found: {data_path}")
        
        # Auto-detect data type if needed
        if data_type == "auto":
            data_type = path.suffix.lower()[1:]  # Remove the dot
        
        chunks = []
        metadata = {
            "source": source_name,
            "file_path": str(path),
            "file_size": path.stat().st_size if path.is_file() else 0,
            "data_type": data_type
        }
        
        try:
            # Process based on data type
            if data_type == "csv":
                df = pd.read_csv(data_path)
                chunks = self.chunker.chunk_csv_rows(df, metadata)
                
            elif data_type == "pdf":
                chunks = self.chunker.chunk_pdf_pages(str(path), metadata)
                
            elif data_type in ["txt", "md"]:
                with open(path, 'r', encoding='utf-8') as f:
                    text = f.read()
                chunks = self.chunker.chunk_text(text, metadata)
                
            elif data_type == "xlsx":
                df = pd.read_excel(data_path)
                chunks = self.chunker.chunk_csv_rows(df, metadata)
                
            else:
                raise ValueError(f"Unsupported data type: {data_type}")
            
            # Index all chunks
            self._index_chunks(doc_id, chunks)
            
            logger.info(f"Indexed {len(chunks)} chunks from {data_path}")
            return doc_id
            
        except Exception as e:
            logger.error(f"Error processing {data_path}: {e}")
            raise
    
    def _index_chunks(self, doc_id: str, chunks: List[Dict]):
        """Index chunks in both Elasticsearch and LanceDB"""
        if not chunks:
            return
        
        es_docs = []
        vector_docs = []
        
        for i, chunk in enumerate(tqdm(chunks, desc="Indexing chunks")):
            chunk_id = f"{doc_id}_{i}"
            timestamp = datetime.now().isoformat()
            
            # Prepare Elasticsearch document
            es_doc = {
                "_index": self.config.INDEX_NAME,
                "_id": chunk_id,
                "_source": {
                    "doc_id": doc_id,
                    "chunk_id": chunk_id,
                    "content": chunk["content"],
                    "source": chunk["metadata"].get("source", ""),
                    "metadata": chunk["metadata"],
                    "structured_data": chunk.get("structured_data", {}),
                    "created_at": timestamp
                }
            }
            es_docs.append(es_doc)
            
            # Generate embedding for vector store
            embedding = self.embedding_model.encode(chunk["content"]).astype(np.float32)
            
            vector_doc = {
                "doc_id": doc_id,
                "chunk_id": chunk_id,
                "content": chunk["content"],
                "source": chunk["metadata"].get("source", ""),
                "metadata": json.dumps(chunk["metadata"]),
                "vector": embedding.tolist(),
                "created_at": timestamp
            }
            vector_docs.append(vector_doc)
        
        # Bulk index to Elasticsearch
        from elasticsearch.helpers import bulk
        bulk(self.es_client, es_docs)
        
        # Add to LanceDB
        vector_df = pd.DataFrame(vector_docs)
        try:
            existing_data = self.vector_table.to_pandas()
            combined_data = pd.concat([existing_data, vector_df], ignore_index=True)
            self.lance_db.drop_table("documents")
            self.vector_table = self.lance_db.create_table("documents", combined_data)
        except:
            self.vector_table = self.lance_db.create_table("documents", vector_df)
    
    def search(self, query: str, top_k: int = None, filters: Dict = None) -> List[Dict]:
        """
        Perform hybrid search with reranking
        
        Args:
            query: Search query
            top_k: Number of final results
            filters: Additional filters (source, data_type, etc.)
        
        Returns:
            List of ranked search results
        """
        top_k = top_k or self.config.FINAL_TOP_K
        
        # Get results from both search methods
        es_results = self._elasticsearch_search(query, self.config.TOP_K_RETRIEVAL, filters)
        vector_results = self._vector_search(query, self.config.TOP_K_RETRIEVAL, filters)
        
        # Combine and deduplicate results
        combined_results = self._combine_results(es_results, vector_results)
        
        # Rerank using cross-encoder
        if len(combined_results) > top_k:
            reranked_results = self._rerank_results(query, combined_results)
            return reranked_results[:top_k]
        
        return combined_results[:top_k]
    
    def _elasticsearch_search(self, query: str, limit: int, filters: Dict = None) -> List[Dict]:
        """Perform BM25 keyword search"""
        search_body = {
            "query": {
                "bool": {
                    "must": [
                        {
                            "multi_match": {
                                "query": query,
                                "fields": ["content^2", "structured_data.*"],
                                "type": "best_fields",
                                "fuzziness": "AUTO"
                            }
                        }
                    ]
                }
            },
            "size": limit,
            "_source": ["doc_id", "chunk_id", "content", "source", "metadata", "structured_data"]
        }
        
        # Apply filters
        if filters:
            filter_clauses = []
            for key, value in filters.items():
                filter_clauses.append({"term": {key: value}})
            if filter_clauses:
                search_body["query"]["bool"]["filter"] = filter_clauses
        
        try:
            response = self.es_client.search(index=self.config.INDEX_NAME, body=search_body)
            
            results = []
            for hit in response["hits"]["hits"]:
                source = hit["_source"]
                results.append({
                    "chunk_id": source["chunk_id"],
                    "content": source["content"],
                    "source": source["source"],
                    "metadata": source["metadata"],
                    "structured_data": source.get("structured_data", {}),
                    "score": hit["_score"],
                    "search_type": "keyword"
                })
            
            return results
        except Exception as e:
            logger.error(f"Elasticsearch search error: {e}")
            return []
    
    def _vector_search(self, query: str, limit: int, filters: Dict = None) -> List[Dict]:
        """Perform semantic vector search"""
        try:
            query_embedding = self.embedding_model.encode(query).astype(np.float32)
            results = self.vector_table.search(query_embedding.tolist()).limit(limit).to_pandas()
            
            search_results = []
            for _, row in results.iterrows():
                # Apply filters if specified
                metadata = json.loads(row["metadata"]) if row["metadata"] else {}
                
                if filters:
                    skip = False
                    for key, value in filters.items():
                        if key == "source" and row["source"] != value:
                            skip = True
                            break
                        elif key in metadata and metadata[key] != value:
                            skip = True
                            break
                    if skip:
                        continue
                
                search_results.append({
                    "chunk_id": row["chunk_id"],
                    "content": row["content"],
                    "source": row["source"],
                    "metadata": metadata,
                    "structured_data": {},
                    "score": 1.0 - row["_distance"],  # Convert distance to similarity
                    "search_type": "semantic"
                })
            
            return search_results
        except Exception as e:
            logger.error(f"Vector search error: {e}")
            return []
    
    def _combine_results(self, es_results: List[Dict], vector_results: List[Dict]) -> List[Dict]:
        """Combine and deduplicate results from both search methods"""
        combined = {}
        
        # Add ES results with keyword boost
        for result in es_results:
            result["score"] *= 1.3  # Boost exact matches
            combined[result["chunk_id"]] = result
        
        # Add vector results (merge if exists)
        for result in vector_results:
            chunk_id = result["chunk_id"]
            if chunk_id in combined:
                # Average the scores
                existing = combined[chunk_id]
                existing["score"] = (existing["score"] + result["score"]) / 2
                existing["search_type"] = "hybrid"
            else:
                combined[chunk_id] = result
        
        # Sort by score
        return sorted(combined.values(), key=lambda x: x["score"], reverse=True)
    
    def _rerank_results(self, query: str, results: List[Dict]) -> List[Dict]:
        """Use cross-encoder to rerank results"""
        if not results:
            return results
        
        try:
            # Prepare query-document pairs
            pairs = [[query, result["content"]] for result in results]
            
            # Get reranking scores
            rerank_scores = self.reranker.predict(pairs)
            
            # Update scores
            for result, score in zip(results, rerank_scores):
                result["rerank_score"] = float(score)
                result["final_score"] = result["score"] * 0.3 + float(score) * 0.7  # Weight reranker higher
            
            # Sort by final score
            return sorted(results, key=lambda x: x["final_score"], reverse=True)
        
        except Exception as e:
            logger.error(f"Reranking error: {e}")
            return results
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get search engine statistics"""
        try:
            es_count = self.es_client.count(index=self.config.INDEX_NAME)["count"]
            vector_count = len(self.vector_table.to_pandas()) if hasattr(self, 'vector_table') else 0
            
            return {
                "total_chunks": es_count,
                "vector_chunks": vector_count,
                "embedding_model": self.config.EMBEDDING_MODEL,
                "reranker_model": self.config.RERANKER_MODEL,
                "index_name": self.config.INDEX_NAME
            }
        except Exception as e:
            return {"error": str(e)}

# Example usage and testing
def main():
    """Example usage of the search engine"""
    
    # Initialize search engine
    search_engine = SearchEngine()
    
    # Example 1: Index CSV data
    print("Indexing CSV file...")
    csv_doc_id = search_engine.add_documents(
        data_path="sales_data.csv",
        source_name="sales_reports",
        data_type="csv"
    )
    
    # Example 2: Index PDF documents
    print("Indexing PDF file...")
    pdf_doc_id = search_engine.add_documents(
        data_path="manual.pdf", 
        source_name="documentation",
        data_type="pdf"
    )
    
    # Example 3: Search with hybrid approach
    print("Searching...")
    results = search_engine.search(
        query="sales performance in Q4",
        top_k=5,
        filters={"source": "sales_reports"}
    )
    
    # Display results
    for i, result in enumerate(results, 1):
        print(f"\n--- Result {i} ---")
        print(f"Content: {result['content'][:200]}...")
        print(f"Source: {result['source']}")
        print(f"Score: {result.get('final_score', result['score']):.4f}")
        print(f"Search Type: {result['search_type']}")
        
        # Show structured data if available
        if result['structured_data']:
            print(f"Structured Data: {result['structured_data']}")

if __name__ == "__main__":
    main()