"""
RAG Retrieval Module

TF-IDF based retrieval over local document corpus.
"""

import os
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Default docs path
DEFAULT_DOCS_PATH = Path(__file__).parent.parent.parent / "docs"


@dataclass
class Chunk:
    """Represents a document chunk for retrieval."""
    id: str
    source: str
    content: str
    score: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "content": self.content,
            "score": self.score
        }


class DocumentRetriever:
    """TF-IDF based document retriever."""
    
    def __init__(self, docs_path: Optional[Path] = None):
        self.docs_path = docs_path or DEFAULT_DOCS_PATH
        self.chunks: List[Chunk] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix: Optional[np.ndarray] = None
        self._is_indexed = False
    
    def load_and_chunk_docs(self) -> List[Chunk]:
        """
        Load documents from docs directory and chunk by sections.
        
        Returns:
            List of Chunk objects.
        """
        self.chunks = []
        
        if not self.docs_path.exists():
            return self.chunks
        
        for doc_file in sorted(self.docs_path.glob("*.md")):
            content = doc_file.read_text(encoding="utf-8")
            source = doc_file.stem  # filename without extension
            
            # Split by headers (## for sections)
            sections = self._split_by_sections(content)
            
            for idx, section_content in enumerate(sections):
                if section_content.strip():
                    chunk_id = f"{source}::chunk{idx}"
                    self.chunks.append(Chunk(
                        id=chunk_id,
                        source=source,
                        content=section_content.strip()
                    ))
        
        return self.chunks
    
    def _split_by_sections(self, content: str) -> List[str]:
        """
        Split document content by markdown headers.
        
        Args:
            content: Full document content
            
        Returns:
            List of section strings.
        """
        # Split on ## headers but keep the header with its content
        pattern = r'(?=^##\s)'
        parts = re.split(pattern, content, flags=re.MULTILINE)
        
        sections = []
        for part in parts:
            part = part.strip()
            if part:
                sections.append(part)
        
        # If no ## headers found, treat whole doc as one chunk
        if len(sections) == 0:
            sections = [content.strip()]
        
        return sections
    
    def build_index(self) -> None:
        """Build TF-IDF index over chunks."""
        if not self.chunks:
            self.load_and_chunk_docs()
        
        if not self.chunks:
            return
        
        # Create TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words='english',
            ngram_range=(1, 2),
            max_features=5000
        )
        
        # Build matrix
        texts = [chunk.content for chunk in self.chunks]
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)
        self._is_indexed = True
    
    def search(self, query: str, top_k: int = 3) -> List[Chunk]:
        """
        Search for relevant chunks using TF-IDF similarity.
        
        Args:
            query: Search query
            top_k: Number of top results to return
            
        Returns:
            List of Chunk objects with scores.
        """
        if not self._is_indexed:
            self.build_index()
        
        if not self.chunks or self.vectorizer is None:
            return []
        
        # Transform query
        query_vec = self.vectorizer.transform([query])
        
        # Compute similarities
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            chunk = self.chunks[idx]
            results.append(Chunk(
                id=chunk.id,
                source=chunk.source,
                content=chunk.content,
                score=float(similarities[idx])
            ))
        
        return results
    
    def get_all_chunks(self) -> List[Chunk]:
        """Get all chunks (useful for small corpora)."""
        if not self.chunks:
            self.load_and_chunk_docs()
        return self.chunks


# Singleton instance
_retriever_instance: Optional[DocumentRetriever] = None


def get_retriever(docs_path: Optional[Path] = None) -> DocumentRetriever:
    """Get or create the document retriever instance."""
    global _retriever_instance
    if _retriever_instance is None or (docs_path and docs_path != _retriever_instance.docs_path):
        _retriever_instance = DocumentRetriever(docs_path)
        _retriever_instance.build_index()
    return _retriever_instance


def search_docs(query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    """
    Convenience function to search documents.
    
    Args:
        query: Search query
        top_k: Number of results
        
    Returns:
        List of chunk dicts with id, source, content, score.
    """
    retriever = get_retriever()
    chunks = retriever.search(query, top_k)
    return [c.to_dict() for c in chunks]


if __name__ == "__main__":
    # Test the retriever
    retriever = get_retriever()
    
    print("=== All Chunks ===")
    for chunk in retriever.get_all_chunks():
        print(f"\n{chunk.id}:")
        print(f"  {chunk.content[:100]}...")
    
    print("\n=== Search: 'return policy beverages' ===")
    results = retriever.search("return policy beverages", top_k=3)
    for r in results:
        print(f"\n{r.id} (score: {r.score:.3f}):")
        print(f"  {r.content[:150]}...")
    
    print("\n=== Search: 'AOV average order value' ===")
    results = retriever.search("AOV average order value", top_k=3)
    for r in results:
        print(f"\n{r.id} (score: {r.score:.3f}):")
        print(f"  {r.content[:150]}...")
    
    print("\n=== Search: 'Summer Beverages 1997 dates' ===")
    results = retriever.search("Summer Beverages 1997 dates", top_k=3)
    for r in results:
        print(f"\n{r.id} (score: {r.score:.3f}):")
        print(f"  {r.content[:150]}...")
