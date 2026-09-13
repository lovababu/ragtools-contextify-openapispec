"""
Tests for Ollama embeddings initialization and configuration.
All tests use mocking to avoid dependencies on local Ollama server.
"""
import pytest
from unittest.mock import Mock, patch, MagicMock


class TestOllamaEmbeddingsInitialization:
    """Test suite for Ollama embeddings initialization without local server dependency."""
    
    @patch('db.HttpClient')
    @patch('db.OllamaEmbeddings')
    @patch('db.Chroma')
    def test_ollama_embeddings_initialization(self, mock_chroma, mock_ollama_embeddings, mock_http_client):
        """Test that OllamaEmbeddings is initialized with correct parameters."""
        # Setup mocks
        mock_embeddings_instance = Mock()
        mock_ollama_embeddings.return_value = mock_embeddings_instance
        
        mock_http_instance = Mock()
        mock_http_client.return_value = mock_http_instance
        
        mock_chroma_instance = Mock()
        mock_chroma.return_value = mock_chroma_instance
        
        # Import module to trigger initialization
        import importlib
        import db
        importlib.reload(db)
        
        # Verify OllamaEmbeddings was called with correct parameters
        mock_ollama_embeddings.assert_called_once_with(
            model="mxbai-embed-large:latest",
            base_url="http://localhost:11434",
            validate_model_on_init=True
        )
        
        # Verify HttpClient was initialized correctly
        mock_http_client.assert_called_once_with(host="0.0.0.0", port=8000, ssl=False)
        
        # Verify Chroma was initialized with embeddings
        mock_chroma.assert_called_once_with(
            client=mock_http_instance,
            collection_name="open_api_spec_vectors",
            embedding_function=mock_embeddings_instance
        )
    
    @patch('db.OllamaEmbeddings')
    def test_ollama_embeddings_model_configuration(self, mock_ollama_embeddings):
        """Test that the correct model name is used for embeddings."""
        mock_embeddings_instance = Mock()
        mock_ollama_embeddings.return_value = mock_embeddings_instance
        
        # Import and check configuration
        from db import model_name
        
        assert model_name == "mxbai-embed-large:latest"
        assert isinstance(model_name, str)
    
    @patch('db.OllamaEmbeddings')
    def test_ollama_embeddings_base_url_configuration(self, mock_ollama_embeddings):
        """Test that the correct base URL is configured for Ollama."""
        mock_embeddings_instance = Mock()
        mock_ollama_embeddings.return_value = mock_embeddings_instance
        
        # Reload module to ensure fresh import
        import importlib
        import db
        importlib.reload(db)
        
        # Check that base_url parameter is correct
        call_kwargs = mock_ollama_embeddings.call_args[1]
        assert call_kwargs['base_url'] == "http://localhost:11434"
    
    @patch('db.OllamaEmbeddings')
    def test_ollama_embeddings_validation_enabled(self, mock_ollama_embeddings):
        """Test that model validation is enabled on initialization."""
        mock_embeddings_instance = Mock()
        mock_ollama_embeddings.return_value = mock_embeddings_instance
        
        # Reload module
        import importlib
        import db
        importlib.reload(db)
        
        # Check that validation is enabled
        call_kwargs = mock_ollama_embeddings.call_args[1]
        assert call_kwargs['validate_model_on_init'] is True
    
    @patch('db.OllamaEmbeddings')
    def test_ollama_embeddings_embed_query_mock(self, mock_ollama_embeddings):
        """Test that embed_query method can be mocked successfully."""
        # Create mock embeddings with embed_query method
        mock_embeddings_instance = Mock()
        mock_embeddings_instance.embed_query.return_value = [0.1, 0.2, 0.3, 0.4, 0.5]
        mock_ollama_embeddings.return_value = mock_embeddings_instance
        
        # Reload module
        import importlib
        import db
        importlib.reload(db)
        
        # Test embedding generation
        test_query = "What is the API endpoint for pets?"
        result = db.ollamma_embeddings.embed_query(test_query)
        
        assert result == [0.1, 0.2, 0.3, 0.4, 0.5]
        mock_embeddings_instance.embed_query.assert_called_once_with(test_query)
    
    @patch('db.OllamaEmbeddings')
    def test_ollama_embeddings_embed_documents_mock(self, mock_ollama_embeddings):
        """Test that embed_documents method can be mocked successfully."""
        # Create mock embeddings with embed_documents method
        mock_embeddings_instance = Mock()
        mock_embeddings_instance.embed_documents.return_value = [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6]
        ]
        mock_ollama_embeddings.return_value = mock_embeddings_instance
        
        # Reload module
        import importlib
        import db
        importlib.reload(db)
        
        # Test embedding multiple documents
        test_docs = ["Document 1", "Document 2"]
        result = db.ollamma_embeddings.embed_documents(test_docs)
        
        assert len(result) == 2
        assert result[0] == [0.1, 0.2, 0.3]
        assert result[1] == [0.4, 0.5, 0.6]
        mock_embeddings_instance.embed_documents.assert_called_once_with(test_docs)


class TestOllamaEmbeddingsErrorHandling:
    """Test error handling for Ollama embeddings operations."""
    
    @patch('db.OllamaEmbeddings')
    def test_ollama_connection_error_handling(self, mock_ollama_embeddings):
        """Test handling of connection errors to Ollama server."""
        # Mock OllamaEmbeddings to raise connection error
        mock_ollama_embeddings.side_effect = ConnectionError("Cannot connect to Ollama server")
        
        # Attempt to reload module and catch error
        with pytest.raises(ConnectionError) as exc_info:
            import importlib
            import db
            importlib.reload(db)
        
        assert "Cannot connect to Ollama server" in str(exc_info.value)
    
    @patch('db.OllamaEmbeddings')
    def test_ollama_model_not_found_error(self, mock_ollama_embeddings):
        """Test handling of model not found errors."""
        # Mock OllamaEmbeddings to raise model not found error
        mock_ollama_embeddings.side_effect = ValueError("Model not found: mxbai-embed-large:latest")
        
        with pytest.raises(ValueError) as exc_info:
            import importlib
            import db
            importlib.reload(db)
        
        assert "Model not found" in str(exc_info.value)
    
    @patch('db.OllamaEmbeddings')
    def test_ollama_embed_query_error(self, mock_ollama_embeddings):
        """Test error handling when embedding query fails."""
        # Create mock that raises error on embed_query
        mock_embeddings_instance = Mock()
        mock_embeddings_instance.embed_query.side_effect = RuntimeError("Embedding generation failed")
        mock_ollama_embeddings.return_value = mock_embeddings_instance
        
        import importlib
        import db
        importlib.reload(db)
        
        # Test that error is properly raised
        with pytest.raises(RuntimeError) as exc_info:
            db.ollamma_embeddings.embed_query("test query")
        
        assert "Embedding generation failed" in str(exc_info.value)


class TestChromaClientWithOllama:
    """Test ChromaDB client integration with Ollama embeddings."""
    
    @patch('db.HttpClient')
    @patch('db.OllamaEmbeddings')
    @patch('db.Chroma')
    def test_chroma_client_initialization_with_embeddings(
        self, mock_chroma, mock_ollama_embeddings, mock_http_client
    ):
        """Test that ChromaDB client is properly initialized with Ollama embeddings."""
        mock_embeddings_instance = Mock()
        mock_ollama_embeddings.return_value = mock_embeddings_instance
        
        mock_http_instance = Mock()
        mock_http_client.return_value = mock_http_instance
        
        mock_chroma_instance = Mock()
        mock_chroma.return_value = mock_chroma_instance
        
        # Reload module
        import importlib
        import db
        importlib.reload(db)
        
        # Verify Chroma received the embeddings function
        assert mock_chroma.call_args[1]['embedding_function'] == mock_embeddings_instance
        assert mock_chroma.call_args[1]['collection_name'] == "open_api_spec_vectors"
    
    @patch('db.HttpClient')
    @patch('db.OllamaEmbeddings')
    @patch('db.Chroma')
    def test_chroma_http_client_configuration(
        self, mock_chroma, mock_ollama_embeddings, mock_http_client
    ):
        """Test that ChromaDB HTTP client is configured correctly."""
        mock_embeddings_instance = Mock()
        mock_ollama_embeddings.return_value = mock_embeddings_instance
        
        mock_http_instance = Mock()
        mock_http_client.return_value = mock_http_instance
        
        import importlib
        import db
        importlib.reload(db)
        
        # Verify HTTP client configuration
        mock_http_client.assert_called_once_with(host="0.0.0.0", port=8000, ssl=False)
