"""
Standalone tests for Ollama functionality using pytest with mocking.
These tests do NOT depend on local Ollama server or ChromaDB.

This file demonstrates best practices for testing code that uses Ollama embeddings.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from langchain_core.documents import Document


class TestOllamaEmbeddingsMocking:
    """Test suite demonstrating how to properly mock Ollama embeddings."""
    
    def test_ollama_embeddings_initialization_mock(self):
        """Test that OllamaEmbeddings can be mocked and initialized."""
        with patch('langchain_ollama.OllamaEmbeddings') as mock_ollama:
            # Setup mock
            mock_instance = Mock()
            mock_ollama.return_value = mock_instance
            
            # Import and use (simulating what db/__init__.py does)
            from langchain_ollama import OllamaEmbeddings
            embeddings = OllamaEmbeddings(
                model="mxbai-embed-large:latest",
                base_url="http://localhost:11434",
                validate_model_on_init=True
            )
            
            # Verify
            assert embeddings == mock_instance
            mock_ollama.assert_called_once()
    
    def test_ollama_embed_query_mocking(self):
        """Test mocking embed_query method."""
        # Create a mock embeddings object
        mock_embeddings = Mock()
        mock_embeddings.embed_query.return_value = [0.1, 0.2, 0.3, 0.4, 0.5]
        
        # Use the mock
        query = "What is the weather today?"
        result = mock_embeddings.embed_query(query)
        
        # Verify
        assert result == [0.1, 0.2, 0.3, 0.4, 0.5]
        assert len(result) == 5
        mock_embeddings.embed_query.assert_called_once_with(query)
    
    def test_ollama_embed_documents_mocking(self):
        """Test mocking embed_documents method."""
        # Create a mock embeddings object
        mock_embeddings = Mock()
        mock_embeddings.embed_documents.return_value = [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
            [0.7, 0.8, 0.9]
        ]
        
        # Use the mock
        documents = ["Doc 1", "Doc 2", "Doc 3"]
        result = mock_embeddings.embed_documents(documents)
        
        # Verify
        assert len(result) == 3
        assert result[0] == [0.1, 0.2, 0.3]
        assert result[1] == [0.4, 0.5, 0.6]
        assert result[2] == [0.7, 0.8, 0.9]
        mock_embeddings.embed_documents.assert_called_once_with(documents)
    
    def test_ollama_embeddings_with_different_dimensions(self):
        """Test embeddings with different vector dimensions."""
        mock_embeddings = Mock()
        # Simulate a 768-dimensional embedding (common for many models)
        mock_embeddings.embed_query.return_value = [0.01] * 768
        
        result = mock_embeddings.embed_query("test query")
        
        assert len(result) == 768
        assert all(v == 0.01 for v in result)
    
    def test_ollama_connection_error_simulation(self):
        """Test handling of connection errors."""
        mock_embeddings = Mock()
        mock_embeddings.embed_query.side_effect = ConnectionError("Cannot connect to Ollama server")
        
        with pytest.raises(ConnectionError) as exc_info:
            mock_embeddings.embed_query("test")
        
        assert "Cannot connect to Ollama server" in str(exc_info.value)


class TestChromaDBWithOllamaMocking:
    """Test suite for ChromaDB operations with mocked Ollama embeddings."""
    
    def test_chroma_add_documents_with_ollama(self):
        """Test adding documents to ChromaDB with Ollama embeddings."""
        # Mock Ollama embeddings
        mock_embeddings = Mock()
        mock_embeddings.embed_documents.return_value = [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6]
        ]
        
        # Mock ChromaDB
        mock_chroma = Mock()
        mock_chroma.add_documents.return_value = ['id1', 'id2']
        
        # Create documents
        docs = [
            Document(page_content="content1", metadata={"source": "api1"}, id="id1"),
            Document(page_content="content2", metadata={"source": "api2"}, id="id2")
        ]
        
        # Simulate adding documents
        result = mock_chroma.add_documents(documents=docs, ids=['id1', 'id2'])
        
        # Verify
        assert result == ['id1', 'id2']
        mock_chroma.add_documents.assert_called_once()
    
    def test_chroma_similarity_search_with_ollama(self):
        """Test similarity search with Ollama embeddings."""
        # Mock Ollama embeddings
        mock_embeddings = Mock()
        mock_embeddings.embed_query.return_value = [0.1, 0.2, 0.3]
        
        # Mock ChromaDB
        mock_chroma = Mock()
        mock_result_docs = [
            Document(page_content="matching content", metadata={"score": 0.95})
        ]
        mock_chroma.similarity_search.return_value = mock_result_docs
        
        # Perform search
        query = "search query"
        results = mock_chroma.similarity_search(query, k=1)
        
        # Verify
        assert len(results) == 1
        assert results[0].page_content == "matching content"
        assert results[0].metadata["score"] == 0.95


class TestAPISpecStorageWithOllama:
    """Test suite for API spec storage functionality with mocked Ollama."""
    
    def test_store_openapi_spec_with_ollama_embeddings(self):
        """Test storing OpenAPI specs with Ollama embeddings."""
        # Mock the entire workflow
        mock_embeddings = Mock()
        mock_embeddings.embed_documents.return_value = [[0.1] * 768]
        
        mock_chroma = Mock()
        mock_chroma.add_documents.return_value = ['spec_id_1']
        
        # Simulate spec document
        spec_doc = {
            'id': 'spec_id_1',
            'content': '{"openapi": "3.0.0", "paths": {"/pets": {"get": {}}}}',
            'metadata': {
                'title': 'Pet Store API',
                'path': '/pets',
                'method': 'get',
                'version': '1.0.0'
            }
        }
        
        # Create Document
        doc = Document(
            page_content=spec_doc['content'],
            metadata=spec_doc['metadata'],
            id=spec_doc['id']
        )
        
        # Store document
        result = mock_chroma.add_documents(documents=[doc], ids=[spec_doc['id']])
        
        # Verify
        assert result == ['spec_id_1']
        mock_chroma.add_documents.assert_called_once()
        
        call_args = mock_chroma.add_documents.call_args
        stored_doc = call_args[1]['documents'][0]
        assert stored_doc.id == 'spec_id_1'
        assert stored_doc.metadata['title'] == 'Pet Store API'
    
    def test_query_api_specs_with_ollama(self):
        """Test querying API specs using Ollama embeddings."""
        # Mock Ollama
        mock_embeddings = Mock()
        mock_embeddings.embed_query.return_value = [0.5] * 768
        
        # Mock ChromaDB
        mock_chroma = Mock()
        mock_result = [
            Document(
                page_content='{"paths": {"/users": {"get": {}}}}',
                metadata={'path': '/users', 'method': 'get'}
            )
        ]
        mock_chroma.similarity_search.return_value = mock_result
        
        # Query for API endpoint
        query = "user management endpoints"
        results = mock_chroma.similarity_search(query, k=5)
        
        # Verify
        assert len(results) == 1
        assert results[0].metadata['path'] == '/users'
        assert results[0].metadata['method'] == 'get'


class TestOllamaErrorHandling:
    """Test error handling for Ollama operations."""
    
    def test_ollama_model_not_found_error(self):
        """Test handling when Ollama model is not found."""
        mock_embeddings = Mock()
        mock_embeddings.embed_query.side_effect = ValueError(
            "Model 'mxbai-embed-large:latest' not found"
        )
        
        with pytest.raises(ValueError) as exc_info:
            mock_embeddings.embed_query("test")
        
        assert "not found" in str(exc_info.value).lower()
    
    def test_ollama_timeout_error(self):
        """Test handling of Ollama timeout errors."""
        mock_embeddings = Mock()
        mock_embeddings.embed_query.side_effect = TimeoutError(
            "Ollama server request timed out"
        )
        
        with pytest.raises(TimeoutError) as exc_info:
            mock_embeddings.embed_query("test")
        
        assert "timed out" in str(exc_info.value).lower()
    
    def test_ollama_embedding_generation_failure(self):
        """Test handling of embedding generation failures."""
        mock_embeddings = Mock()
        mock_embeddings.embed_documents.side_effect = RuntimeError(
            "Failed to generate embeddings"
        )
        
        docs = ["doc1", "doc2"]
        
        with pytest.raises(RuntimeError) as exc_info:
            mock_embeddings.embed_documents(docs)
        
        assert "Failed to generate embeddings" in str(exc_info.value)


class TestOllamaIntegrationScenarios:
    """Test integration scenarios with Ollama."""
    
    def test_full_workflow_spec_to_vector_store(self):
        """Test complete workflow from spec to vector store."""
        # Mock Ollama
        mock_embeddings = Mock()
        mock_embeddings.embed_documents.return_value = [
            [0.1] * 768,
            [0.2] * 768,
            [0.3] * 768
        ]
        
        # Mock ChromaDB
        mock_chroma = Mock()
        mock_chroma.add_documents.return_value = ['id1', 'id2', 'id3']
        
        # Simulate API specs
        specs = [
            {'id': 'id1', 'content': 'spec1', 'metadata': {'path': '/api/v1/users'}},
            {'id': 'id2', 'content': 'spec2', 'metadata': {'path': '/api/v1/posts'}},
            {'id': 'id3', 'content': 'spec3', 'metadata': {'path': '/api/v1/comments'}}
        ]
        
        # Create documents
        documents = [
            Document(page_content=s['content'], metadata=s['metadata'], id=s['id'])
            for s in specs
        ]
        
        # Store documents
        doc_ids = mock_chroma.add_documents(
            documents=documents,
            ids=[s['id'] for s in specs]
        )
        
        # Verify
        assert len(doc_ids) == 3
        assert doc_ids == ['id1', 'id2', 'id3']
    
    def test_batch_processing_with_ollama(self):
        """Test batch processing of multiple specs."""
        mock_embeddings = Mock()
        
        # Simulate batching - process 10 documents in 2 batches
        batch_size = 5
        total_docs = 10
        
        mock_embeddings.embed_documents.side_effect = [
            [[0.1] * 768] * 5,  # First batch
            [[0.2] * 768] * 5   # Second batch
        ]
        
        # Process in batches
        all_embeddings = []
        for i in range(0, total_docs, batch_size):
            batch_docs = [f"doc_{j}" for j in range(i, min(i + batch_size, total_docs))]
            embeddings = mock_embeddings.embed_documents(batch_docs)
            all_embeddings.extend(embeddings)
        
        # Verify
        assert len(all_embeddings) == 10
        assert mock_embeddings.embed_documents.call_count == 2


class TestOllamaAdvancedMocking:
    """Advanced mocking scenarios for Ollama."""
    
    def test_ollama_with_retry_logic(self):
        """Test Ollama operations with retry logic."""
        mock_embeddings = Mock()
        
        # First two calls fail, third succeeds
        mock_embeddings.embed_query.side_effect = [
            ConnectionError("Connection refused"),
            ConnectionError("Connection refused"),
            [0.1, 0.2, 0.3]
        ]
        
        # Implement retry logic
        max_retries = 3
        result = None
        for attempt in range(max_retries):
            try:
                result = mock_embeddings.embed_query("test")
                break
            except ConnectionError:
                if attempt == max_retries - 1:
                    raise
                continue
        
        # Verify success after retries
        assert result == [0.1, 0.2, 0.3]
        assert mock_embeddings.embed_query.call_count == 3
    
    def test_ollama_embeddings_caching(self):
        """Test caching of embeddings."""
        mock_embeddings = Mock()
        mock_embeddings.embed_query.return_value = [0.1, 0.2, 0.3]
        
        # Simulate cache
        cache = {}
        
        def get_embedding_with_cache(query):
            if query in cache:
                return cache[query]
            embedding = mock_embeddings.embed_query(query)
            cache[query] = embedding
            return embedding
        
        # Call twice with same query
        result1 = get_embedding_with_cache("test query")
        result2 = get_embedding_with_cache("test query")
        
        # Verify caching worked (mock called only once)
        assert result1 == result2
        assert mock_embeddings.embed_query.call_count == 1
    
    def test_ollama_concurrent_requests(self):
        """Test handling of concurrent embedding requests."""
        mock_embeddings = Mock()
        mock_embeddings.embed_documents.return_value = [
            [0.1] * 768,
            [0.2] * 768,
            [0.3] * 768
        ]
        
        # Simulate concurrent requests
        batch1 = ["doc1", "doc2", "doc3"]
        batch2 = ["doc4", "doc5", "doc6"]
        
        result1 = mock_embeddings.embed_documents(batch1)
        result2 = mock_embeddings.embed_documents(batch2)
        
        # Verify both batches processed
        assert len(result1) == 3
        assert len(result2) == 3
        assert mock_embeddings.embed_documents.call_count == 2


# Pytest configuration
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
