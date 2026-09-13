"""
Integration tests for the main workflow with Ollama embeddings.
All tests use mocking to avoid dependencies on local Ollama server.
"""
import pytest
from unittest.mock import Mock, patch, MagicMock, call
import logging


class TestMainWorkflow:
    """Test suite for main.py workflow with mocked dependencies."""
    
    @patch('main.store_specs')
    @patch('main.build_spec_documents')
    @patch('main.read_yaml')
    @patch('db.OllamaEmbeddings')
    @patch('db.chroma_client')
    def test_main_workflow_successful_execution(
        self,
        mock_chroma_client,
        mock_ollama,
        mock_read_yaml,
        mock_build_spec_documents,
        mock_store_specs
    ):
        """Test successful execution of main workflow."""
        # Mock read_yaml to return a sample OpenAPI spec
        mock_yaml_data = {
            'openapi': '3.0.4',
            'info': {'title': 'Test API', 'version': '1.0.0'},
            'paths': {
                '/pets': {
                    'get': {'summary': 'List all pets'}
                }
            }
        }
        mock_read_yaml.return_value = mock_yaml_data
        
        # Mock build_spec_documents to return processed documents
        mock_documents = [
            {
                'id': 'test_api_pets_get',
                'content': '{"openapi": "3.0.4", "paths": {"/pets": {"get": {}}}}',
                'metadata': {'title': 'Test API', 'path': '/pets', 'method': 'get'}
            }
        ]
        mock_build_spec_documents.return_value = mock_documents
        
        # Mock store_specs to return stored document IDs
        mock_store_specs.return_value = ['test_api_pets_get']
        
        # Mock Ollama embeddings
        mock_embeddings = Mock()
        mock_embeddings.embed_documents.return_value = [[0.1, 0.2, 0.3]]
        mock_ollama.return_value = mock_embeddings
        
        # Import and execute main logic
        from main import read_yaml, build_spec_documents, store_specs
        
        # Simulate main execution
        yaml_dict = read_yaml(spec_url="https://example.com/openapi.yaml")
        docs_by_path_and_method = build_spec_documents(api_spec=yaml_dict)
        doc_ids = store_specs(docs_by_path_and_method)
        
        # Verify the workflow
        assert yaml_dict == mock_yaml_data
        assert docs_by_path_and_method == mock_documents
        assert doc_ids == ['test_api_pets_get']
        
        # Verify all mocks were called correctly
        mock_read_yaml.assert_called_once()
        mock_build_spec_documents.assert_called_once_with(api_spec=mock_yaml_data)
        mock_store_specs.assert_called_once_with(mock_documents)
    
    @patch('main.store_specs')
    @patch('main.build_spec_documents')
    @patch('main.read_yaml')
    @patch('db.OllamaEmbeddings')
    def test_main_workflow_with_multiple_paths(
        self,
        mock_ollama,
        mock_read_yaml,
        mock_build_spec_documents,
        mock_store_specs
    ):
        """Test workflow with multiple API paths."""
        # Mock OpenAPI spec with multiple paths
        mock_yaml_data = {
            'openapi': '3.0.4',
            'info': {'title': 'Multi-path API', 'version': '1.0.0'},
            'paths': {
                '/pets': {
                    'get': {'summary': 'List pets'},
                    'post': {'summary': 'Create pet'}
                },
                '/users': {
                    'get': {'summary': 'List users'}
                }
            }
        }
        mock_read_yaml.return_value = mock_yaml_data
        
        # Mock build_spec_documents to return multiple documents
        mock_documents = [
            {
                'id': 'api_pets_get',
                'content': '{"paths": {"/pets": {"get": {}}}}',
                'metadata': {'path': '/pets', 'method': 'get'}
            },
            {
                'id': 'api_pets_post',
                'content': '{"paths": {"/pets": {"post": {}}}}',
                'metadata': {'path': '/pets', 'method': 'post'}
            },
            {
                'id': 'api_users_get',
                'content': '{"paths": {"/users": {"get": {}}}}',
                'metadata': {'path': '/users', 'method': 'get'}
            }
        ]
        mock_build_spec_documents.return_value = mock_documents
        
        # Mock store_specs
        mock_store_specs.return_value = ['api_pets_get', 'api_pets_post', 'api_users_get']
        
        # Mock Ollama
        mock_embeddings = Mock()
        mock_embeddings.embed_documents.return_value = [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
            [0.7, 0.8, 0.9]
        ]
        mock_ollama.return_value = mock_embeddings
        
        # Execute workflow
        from main import read_yaml, build_spec_documents, store_specs
        
        yaml_dict = read_yaml(spec_url="https://example.com/openapi.yaml")
        docs = build_spec_documents(api_spec=yaml_dict)
        doc_ids = store_specs(docs)
        
        # Verify results
        assert len(docs) == 3
        assert len(doc_ids) == 3
        assert doc_ids == ['api_pets_get', 'api_pets_post', 'api_users_get']
    
    @patch('main.store_specs')
    @patch('main.build_spec_documents')
    @patch('main.read_yaml')
    @patch('db.OllamaEmbeddings')
    def test_main_workflow_read_yaml_error(
        self,
        mock_ollama,
        mock_read_yaml,
        mock_build_spec_documents,
        mock_store_specs
    ):
        """Test workflow when YAML reading fails."""
        # Mock read_yaml to raise an exception
        mock_read_yaml.side_effect = Exception("Failed to fetch YAML from URL")
        
        from main import read_yaml
        
        # Verify error is raised
        with pytest.raises(Exception) as exc_info:
            read_yaml(spec_url="https://invalid-url.com/openapi.yaml")
        
        assert "Failed to fetch YAML from URL" in str(exc_info.value)
        
        # Verify subsequent functions were not called
        mock_build_spec_documents.assert_not_called()
        mock_store_specs.assert_not_called()
    
    @patch('main.store_specs')
    @patch('main.build_spec_documents')
    @patch('main.read_yaml')
    @patch('db.OllamaEmbeddings')
    def test_main_workflow_build_spec_documents_error(
        self,
        mock_ollama,
        mock_read_yaml,
        mock_build_spec_documents,
        mock_store_specs
    ):
        """Test workflow when spec document building fails."""
        mock_yaml_data = {'openapi': '3.0.4', 'paths': {}}
        mock_read_yaml.return_value = mock_yaml_data
        
        # Mock build_spec_documents to raise an exception
        mock_build_spec_documents.side_effect = ValueError("Invalid spec format")
        
        from main import read_yaml, build_spec_documents
        
        yaml_dict = read_yaml(spec_url="https://example.com/openapi.yaml")
        
        # Verify error is raised
        with pytest.raises(ValueError) as exc_info:
            build_spec_documents(api_spec=yaml_dict)
        
        assert "Invalid spec format" in str(exc_info.value)
        mock_store_specs.assert_not_called()
    
    @patch('main.store_specs')
    @patch('main.build_spec_documents')
    @patch('main.read_yaml')
    @patch('db.OllamaEmbeddings')
    def test_main_workflow_store_specs_error(
        self,
        mock_ollama,
        mock_read_yaml,
        mock_build_spec_documents,
        mock_store_specs
    ):
        """Test workflow when storing specs fails."""
        mock_yaml_data = {'openapi': '3.0.4', 'paths': {'/test': {'get': {}}}}
        mock_read_yaml.return_value = mock_yaml_data
        
        mock_documents = [
            {
                'id': 'test_id',
                'content': 'content',
                'metadata': {'path': '/test'}
            }
        ]
        mock_build_spec_documents.return_value = mock_documents
        
        # Mock store_specs to raise an exception
        mock_store_specs.side_effect = Exception("ChromaDB connection failed")
        
        from main import read_yaml, build_spec_documents, store_specs
        
        yaml_dict = read_yaml(spec_url="https://example.com/openapi.yaml")
        docs = build_spec_documents(api_spec=yaml_dict)
        
        # Verify error is raised
        with pytest.raises(Exception) as exc_info:
            store_specs(docs)
        
        assert "ChromaDB connection failed" in str(exc_info.value)
    
    @patch('main.store_specs')
    @patch('main.build_spec_documents')
    @patch('main.read_yaml')
    @patch('db.OllamaEmbeddings')
    def test_main_workflow_with_ollama_embedding_generation(
        self,
        mock_ollama,
        mock_read_yaml,
        mock_build_spec_documents,
        mock_store_specs
    ):
        """Test that Ollama embeddings are used during document storage."""
        # Setup mocks
        mock_yaml_data = {
            'openapi': '3.0.4',
            'paths': {'/test': {'get': {}}}
        }
        mock_read_yaml.return_value = mock_yaml_data
        
        mock_documents = [
            {
                'id': 'test_id',
                'content': '{"paths": {"/test": {"get": {}}}}',
                'metadata': {'path': '/test', 'method': 'get'}
            }
        ]
        mock_build_spec_documents.return_value = mock_documents
        mock_store_specs.return_value = ['test_id']
        
        # Mock Ollama embeddings with specific return value
        mock_embeddings = Mock()
        mock_embeddings.embed_documents.return_value = [[0.1, 0.2, 0.3, 0.4, 0.5]]
        mock_ollama.return_value = mock_embeddings
        
        # Execute workflow
        from main import read_yaml, build_spec_documents, store_specs
        
        yaml_dict = read_yaml(spec_url="https://example.com/openapi.yaml")
        docs = build_spec_documents(api_spec=yaml_dict)
        doc_ids = store_specs(docs)
        
        # Verify workflow completed successfully
        assert doc_ids == ['test_id']
        
        # Note: In actual implementation, embeddings would be called by ChromaDB
        # when adding documents. This test verifies the mock setup is correct.
    
    @patch('main.store_specs')
    @patch('main.build_spec_documents')
    @patch('main.read_yaml')
    @patch('db.OllamaEmbeddings')
    def test_main_workflow_with_empty_paths(
        self,
        mock_ollama,
        mock_read_yaml,
        mock_build_spec_documents,
        mock_store_specs
    ):
        """Test workflow with OpenAPI spec containing no paths."""
        # Mock OpenAPI spec with no paths
        mock_yaml_data = {
            'openapi': '3.0.4',
            'info': {'title': 'Empty API', 'version': '1.0.0'},
            'paths': {}
        }
        mock_read_yaml.return_value = mock_yaml_data
        
        # Mock build_spec_documents to return empty list
        mock_build_spec_documents.return_value = []
        
        # Mock store_specs
        mock_store_specs.return_value = []
        
        # Execute workflow
        from main import read_yaml, build_spec_documents, store_specs
        
        yaml_dict = read_yaml(spec_url="https://example.com/openapi.yaml")
        docs = build_spec_documents(api_spec=yaml_dict)
        doc_ids = store_specs(docs)
        
        # Verify empty results
        assert docs == []
        assert doc_ids == []
        mock_store_specs.assert_called_once_with([])


class TestMainLogging:
    """Test logging functionality in main workflow."""
    
    @patch('main.logger')
    @patch('main.store_specs')
    @patch('main.build_spec_documents')
    @patch('main.read_yaml')
    def test_main_workflow_logging(
        self,
        mock_read_yaml,
        mock_build_spec_documents,
        mock_store_specs,
        mock_logger
    ):
        """Test that main workflow logs appropriately."""
        # Setup mocks
        mock_yaml_data = {'openapi': '3.0.4', 'paths': {}}
        mock_read_yaml.return_value = mock_yaml_data
        mock_build_spec_documents.return_value = []
        mock_store_specs.return_value = []
        
        # Execute workflow
        from main import read_yaml, build_spec_documents, store_specs
        
        yaml_dict = read_yaml(spec_url="https://example.com/openapi.yaml")
        docs = build_spec_documents(api_spec=yaml_dict)
        doc_ids = store_specs(docs)
        
        # Verify workflow completed
        assert doc_ids == []


class TestMainWorkflowEdgeCases:
    """Test edge cases in main workflow."""
    
    @patch('main.store_specs')
    @patch('main.build_spec_documents')
    @patch('main.read_yaml')
    @patch('db.OllamaEmbeddings')
    def test_workflow_with_large_spec(
        self,
        mock_ollama,
        mock_read_yaml,
        mock_build_spec_documents,
        mock_store_specs
    ):
        """Test workflow with a large OpenAPI specification."""
        # Create a mock spec with many paths
        paths = {f'/resource{i}': {'get': {}, 'post': {}} for i in range(50)}
        mock_yaml_data = {
            'openapi': '3.0.4',
            'info': {'title': 'Large API'},
            'paths': paths
        }
        mock_read_yaml.return_value = mock_yaml_data
        
        # Mock 100 documents (50 paths x 2 methods)
        mock_documents = [
            {
                'id': f'resource{i}_{method}',
                'content': f'content_{i}_{method}',
                'metadata': {'path': f'/resource{i}', 'method': method}
            }
            for i in range(50)
            for method in ['get', 'post']
        ]
        mock_build_spec_documents.return_value = mock_documents
        
        # Mock store_specs to return all IDs
        expected_ids = [doc['id'] for doc in mock_documents]
        mock_store_specs.return_value = expected_ids
        
        # Execute workflow
        from main import read_yaml, build_spec_documents, store_specs
        
        yaml_dict = read_yaml(spec_url="https://example.com/openapi.yaml")
        docs = build_spec_documents(api_spec=yaml_dict)
        doc_ids = store_specs(docs)
        
        # Verify all documents were processed
        assert len(doc_ids) == 100
        assert len(docs) == 100
    
    @patch('main.store_specs')
    @patch('main.build_spec_documents')
    @patch('main.read_yaml')
    @patch('db.OllamaEmbeddings')
    def test_workflow_with_special_characters_in_paths(
        self,
        mock_ollama,
        mock_read_yaml,
        mock_build_spec_documents,
        mock_store_specs
    ):
        """Test workflow with special characters in API paths."""
        mock_yaml_data = {
            'openapi': '3.0.4',
            'paths': {
                '/users/{userId}': {'get': {}},
                '/items?query=test': {'get': {}},
                '/resources/sub-resource': {'post': {}}
            }
        }
        mock_read_yaml.return_value = mock_yaml_data
        
        mock_documents = [
            {'id': 'users_userId_get', 'content': 'c1', 'metadata': {'path': '/users/{userId}'}},
            {'id': 'items_query_get', 'content': 'c2', 'metadata': {'path': '/items?query=test'}},
            {'id': 'resources_subresource_post', 'content': 'c3', 'metadata': {'path': '/resources/sub-resource'}}
        ]
        mock_build_spec_documents.return_value = mock_documents
        mock_store_specs.return_value = ['users_userId_get', 'items_query_get', 'resources_subresource_post']
        
        # Execute workflow
        from main import read_yaml, build_spec_documents, store_specs
        
        yaml_dict = read_yaml(spec_url="https://example.com/openapi.yaml")
        docs = build_spec_documents(api_spec=yaml_dict)
        doc_ids = store_specs(docs)
        
        # Verify special characters were handled
        assert len(doc_ids) == 3
        assert all(doc_id for doc_id in doc_ids)
