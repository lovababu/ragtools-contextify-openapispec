"""
Tests for CRUD operations with Ollama embeddings and ChromaDB.
All tests use mocking to avoid dependencies on local Ollama server and ChromaDB.
"""
import pytest
from unittest.mock import Mock, patch, MagicMock
from langchain_core.documents import Document


class TestBuildChromaDocument:
    """Test suite for _build_chroma_document helper function."""
    
    @patch('db.crud.chroma_client')
    def test_build_chroma_document_single_item(self, mock_chroma_client):
        """Test building ChromaDB documents from a single spec document."""
        from db.crud import _build_chroma_document
        
        spec_docs = [
            {
                'id': 'https://api.example.com/pets_get',
                'content': '{"openapi": "3.0.0", "paths": {"/pets": {"get": {}}}}',
                'metadata': {
                    'title': 'Pet Store API',
                    'path': '/pets',
                    'method': 'get'
                }
            }
        ]
        
        ids, documents = _build_chroma_document(spec_docs)
        
        assert len(ids) == 1
        assert len(documents) == 1
        assert ids[0] == 'https://api.example.com/pets_get'
        assert isinstance(documents[0], Document)
        assert documents[0].page_content == spec_docs[0]['content']
        assert documents[0].metadata == spec_docs[0]['metadata']
        assert documents[0].id == spec_docs[0]['id']
    
    @patch('db.crud.chroma_client')
    def test_build_chroma_document_multiple_items(self, mock_chroma_client):
        """Test building ChromaDB documents from multiple spec documents."""
        from db.crud import _build_chroma_document
        
        spec_docs = [
            {
                'id': 'api1_get',
                'content': 'content1',
                'metadata': {'path': '/path1', 'method': 'get'}
            },
            {
                'id': 'api2_post',
                'content': 'content2',
                'metadata': {'path': '/path2', 'method': 'post'}
            },
            {
                'id': 'api3_delete',
                'content': 'content3',
                'metadata': {'path': '/path3', 'method': 'delete'}
            }
        ]
        
        ids, documents = _build_chroma_document(spec_docs)
        
        assert len(ids) == 3
        assert len(documents) == 3
        assert ids == ['api1_get', 'api2_post', 'api3_delete']
        
        for i, doc in enumerate(documents):
            assert isinstance(doc, Document)
            assert doc.page_content == spec_docs[i]['content']
            assert doc.metadata == spec_docs[i]['metadata']
            assert doc.id == spec_docs[i]['id']
    
    @patch('db.crud.chroma_client')
    def test_build_chroma_document_empty_list(self, mock_chroma_client):
        """Test building ChromaDB documents from empty list."""
        from db.crud import _build_chroma_document
        
        spec_docs = []
        ids, documents = _build_chroma_document(spec_docs)
        
        assert len(ids) == 0
        assert len(documents) == 0
        assert ids == []
        assert documents == []


class TestStoreSpecs:
    """Test suite for store_specs function with mocked Ollama and ChromaDB."""
    
    @patch('db.crud.chroma_client')
    def test_store_specs_single_document(self, mock_chroma_client):
        """Test storing a single spec document."""
        from db.crud import store_specs
        
        # Mock the add_documents method
        mock_chroma_client.add_documents.return_value = ['doc_id_1']
        
        spec_docs = [
            {
                'id': 'doc_id_1',
                'content': '{"openapi": "3.0.0"}',
                'metadata': {'title': 'Test API', 'path': '/test', 'method': 'get'}
            }
        ]
        
        result = store_specs(spec_docs)
        
        # Verify the result
        assert result == ['doc_id_1']
        
        # Verify add_documents was called once
        assert mock_chroma_client.add_documents.call_count == 1
        
        # Verify the arguments passed to add_documents
        call_args = mock_chroma_client.add_documents.call_args
        assert 'documents' in call_args[1]
        assert 'ids' in call_args[1]
        assert len(call_args[1]['documents']) == 1
        assert call_args[1]['ids'] == ['doc_id_1']
    
    @patch('db.crud.chroma_client')
    def test_store_specs_multiple_documents(self, mock_chroma_client):
        """Test storing multiple spec documents."""
        from db.crud import store_specs
        
        # Mock the add_documents method to return multiple IDs
        expected_ids = ['doc_1', 'doc_2', 'doc_3']
        mock_chroma_client.add_documents.return_value = expected_ids
        
        spec_docs = [
            {
                'id': 'doc_1',
                'content': 'content1',
                'metadata': {'path': '/path1', 'method': 'get'}
            },
            {
                'id': 'doc_2',
                'content': 'content2',
                'metadata': {'path': '/path2', 'method': 'post'}
            },
            {
                'id': 'doc_3',
                'content': 'content3',
                'metadata': {'path': '/path3', 'method': 'delete'}
            }
        ]
        
        result = store_specs(spec_docs)
        
        assert result == expected_ids
        assert len(result) == 3
        
        # Verify add_documents was called with correct number of documents
        call_args = mock_chroma_client.add_documents.call_args
        assert len(call_args[1]['documents']) == 3
        assert call_args[1]['ids'] == expected_ids
    
    @patch('db.crud.chroma_client')
    def test_store_specs_with_complex_metadata(self, mock_chroma_client):
        """Test storing specs with complex metadata."""
        from db.crud import store_specs
        
        mock_chroma_client.add_documents.return_value = ['complex_doc_1']
        
        spec_docs = [
            {
                'id': 'complex_doc_1',
                'content': '{"openapi": "3.0.4", "info": {"title": "Complex API"}}',
                'metadata': {
                    'title': 'Complex API',
                    'description': 'This is a complex API with multiple features',
                    'version': '1.0.0',
                    'path': '/api/v1/resources',
                    'method': 'post'
                }
            }
        ]
        
        result = store_specs(spec_docs)
        
        assert result == ['complex_doc_1']
        
        # Verify the Document object was created with correct metadata
        call_args = mock_chroma_client.add_documents.call_args
        doc = call_args[1]['documents'][0]
        assert doc.metadata['title'] == 'Complex API'
        assert doc.metadata['description'] == 'This is a complex API with multiple features'
        assert doc.metadata['version'] == '1.0.0'
    
    @patch('db.crud.chroma_client')
    def test_store_specs_empty_list(self, mock_chroma_client):
        """Test storing empty list of specs."""
        from db.crud import store_specs
        
        mock_chroma_client.add_documents.return_value = []
        
        result = store_specs([])
        
        assert result == []
        
        # Verify add_documents was called with empty lists
        call_args = mock_chroma_client.add_documents.call_args
        assert len(call_args[1]['documents']) == 0
        assert len(call_args[1]['ids']) == 0
    
    @patch('db.crud.chroma_client')
    def test_store_specs_chroma_client_error(self, mock_chroma_client):
        """Test error handling when ChromaDB client fails."""
        from db.crud import store_specs
        
        # Mock add_documents to raise an exception
        mock_chroma_client.add_documents.side_effect = Exception("ChromaDB connection error")
        
        spec_docs = [
            {
                'id': 'test_doc',
                'content': 'test content',
                'metadata': {'path': '/test'}
            }
        ]
        
        with pytest.raises(Exception) as exc_info:
            store_specs(spec_docs)
        
        assert "ChromaDB connection error" in str(exc_info.value)


class TestQueryVector:
    """Test suite for query_vector function."""
    
    @patch('db.crud.chroma_client')
    def test_query_vector_not_implemented(self, mock_chroma_client):
        """Test that query_vector is currently not implemented."""
        from db.crud import query_vector
        
        # Since the function currently just passes, verify it returns None
        result = query_vector({'title': 'Test API'}, 'search query')
        
        assert result is None


class TestCrudIntegration:
    """Integration tests for CRUD operations with mocked dependencies."""
    
    @patch('db.OllamaEmbeddings')
    @patch('db.crud.chroma_client')
    def test_end_to_end_spec_storage(self, mock_chroma_client, mock_ollama):
        """Test end-to-end spec storage workflow with mocked Ollama."""
        from db.crud import store_specs
        
        # Mock Ollama embeddings
        mock_embeddings_instance = Mock()
        mock_embeddings_instance.embed_documents.return_value = [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6]
        ]
        mock_ollama.return_value = mock_embeddings_instance
        
        # Mock ChromaDB add_documents
        mock_chroma_client.add_documents.return_value = ['id1', 'id2']
        
        # Create test spec documents
        spec_docs = [
            {
                'id': 'id1',
                'content': '{"paths": {"/pets": {"get": {}}}}',
                'metadata': {'title': 'Pet API', 'path': '/pets', 'method': 'get'}
            },
            {
                'id': 'id2',
                'content': '{"paths": {"/users": {"post": {}}}}',
                'metadata': {'title': 'User API', 'path': '/users', 'method': 'post'}
            }
        ]
        
        # Execute the storage
        result = store_specs(spec_docs)
        
        # Verify results
        assert result == ['id1', 'id2']
        assert mock_chroma_client.add_documents.called
        
        # Verify documents were created correctly
        call_args = mock_chroma_client.add_documents.call_args
        documents = call_args[1]['documents']
        
        assert len(documents) == 2
        assert all(isinstance(doc, Document) for doc in documents)
        assert documents[0].metadata['title'] == 'Pet API'
        assert documents[1].metadata['title'] == 'User API'
    
    @patch('db.OllamaEmbeddings')
    @patch('db.crud.chroma_client')
    def test_spec_storage_with_embedding_failure(self, mock_chroma_client, mock_ollama):
        """Test handling of embedding generation failure."""
        from db.crud import store_specs
        
        # Mock Ollama to fail during embedding
        mock_embeddings_instance = Mock()
        mock_embeddings_instance.embed_documents.side_effect = RuntimeError("Embedding failed")
        mock_ollama.return_value = mock_embeddings_instance
        
        # Mock ChromaDB to raise error (simulating embedding failure propagation)
        mock_chroma_client.add_documents.side_effect = RuntimeError("Cannot add documents without embeddings")
        
        spec_docs = [
            {
                'id': 'test_id',
                'content': 'test content',
                'metadata': {'title': 'Test'}
            }
        ]
        
        # Verify error is raised
        with pytest.raises(RuntimeError):
            store_specs(spec_docs)
    
    @patch('db.crud.chroma_client')
    def test_document_id_uniqueness(self, mock_chroma_client):
        """Test that document IDs are unique and correctly assigned."""
        from db.crud import store_specs
        
        mock_chroma_client.add_documents.return_value = ['unique_1', 'unique_2', 'unique_3']
        
        spec_docs = [
            {'id': 'unique_1', 'content': 'c1', 'metadata': {'path': '/a'}},
            {'id': 'unique_2', 'content': 'c2', 'metadata': {'path': '/b'}},
            {'id': 'unique_3', 'content': 'c3', 'metadata': {'path': '/c'}}
        ]
        
        result = store_specs(spec_docs)
        
        # Verify all IDs are unique
        assert len(result) == len(set(result))
        assert result == ['unique_1', 'unique_2', 'unique_3']
        
        # Verify IDs match the input
        call_args = mock_chroma_client.add_documents.call_args
        assert call_args[1]['ids'] == ['unique_1', 'unique_2', 'unique_3']
