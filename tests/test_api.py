"""Tests for the API endpoints."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


class TestHealthEndpoint:
    """Tests for health endpoint."""

    def test_health_check(self, client):
        """Test health check returns OK."""
        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "version" in data


class TestReposEndpoints:
    """Tests for repository endpoints."""

    def test_list_repos_empty(self, client):
        """Test listing repos when empty."""
        with patch("src.api.routes.ingest_service") as mock_service:
            mock_service.list_repos.return_value = []

            response = client.get("/repos")

            assert response.status_code == 200
            data = response.json()
            assert data["repos"] == []
            assert data["total"] == 0

    def test_list_repos_with_data(self, client):
        """Test listing repos with data."""
        with patch("src.api.routes.ingest_service") as mock_service:
            mock_service.list_repos.return_value = [
                {
                    "repo_id": "test_repo_abc123",
                    "repo_url": "https://github.com/test/repo",
                    "ref": "main",
                    "files_processed": 10,
                    "chunks_created": 50,
                    "ingested_at": "2024-01-01T00:00:00Z",
                }
            ]

            response = client.get("/repos")

            assert response.status_code == 200
            data = response.json()
            assert len(data["repos"]) == 1
            assert data["repos"][0]["repo_id"] == "test_repo_abc123"

    def test_ingest_invalid_url(self, client):
        """Test ingesting with invalid URL."""
        response = client.post(
            "/repos/ingest",
            json={"repo_url": "https://gitlab.com/test/repo"},
        )

        assert response.status_code == 422  # Validation error

    def test_delete_repo_not_found(self, client):
        """Test deleting non-existent repo."""
        with patch("src.api.routes.ingest_service") as mock_service:
            mock_service.delete_repo.return_value = False

            response = client.delete("/repos/nonexistent")

            assert response.status_code == 404


class TestChatEndpoint:
    """Tests for chat endpoint."""

    def test_chat_missing_repo(self, client):
        """Test chat with missing repo_id."""
        response = client.post(
            "/chat",
            json={"question": "What does this do?"},
        )

        assert response.status_code == 422  # Validation error

    def test_chat_short_question(self, client):
        """Test chat with too short question."""
        response = client.post(
            "/chat",
            json={"repo_id": "test", "question": "ab"},
        )

        assert response.status_code == 422  # Validation error

    def test_chat_repo_not_found(self, client):
        """Test chat with non-existent repo."""
        with patch("src.api.routes.chat_service") as mock_service:
            mock_service.chat = AsyncMock(
                side_effect=ValueError("Repository not found: test")
            )

            response = client.post(
                "/chat",
                json={"repo_id": "test", "question": "What does this do?"},
            )

            assert response.status_code == 404


class TestFileEndpoints:
    """Tests for file endpoints."""

    def test_list_files(self, client):
        """Test listing files in repo."""
        with patch("src.api.routes.ingest_service") as mock_service:
            mock_service.get_repo_files.return_value = [
                {"name": "main.py", "path": "main.py", "type": "file", "size": 100},
                {"name": "src", "path": "src", "type": "directory", "size": None},
            ]

            response = client.get("/repos/test_repo/files")

            assert response.status_code == 200
            data = response.json()
            assert len(data["files"]) == 2
            assert data["files"][0]["name"] == "main.py"

    def test_get_file_content(self, client):
        """Test getting file content."""
        with patch("src.api.routes.ingest_service") as mock_service:
            mock_service.read_file.return_value = "print('hello')"

            response = client.get(
                "/repos/test_repo/files/content",
                params={"path": "main.py"},
            )

            assert response.status_code == 200
            data = response.json()
            assert data["content"] == "print('hello')"
            assert data["path"] == "main.py"

    def test_get_file_content_not_found(self, client):
        """Test getting non-existent file content."""
        with patch("src.api.routes.ingest_service") as mock_service:
            mock_service.read_file.return_value = None

            response = client.get(
                "/repos/test_repo/files/content",
                params={"path": "nonexistent.py"},
            )

            assert response.status_code == 404
