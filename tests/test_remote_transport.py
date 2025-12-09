"""Unit tests for MCP remote transport (HTTP/SSE)."""

import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch, mock_open
from pathlib import Path

from mcp_python_client.config import ServerConfig, MCPConfig


class TestServerConfigExtensions:
    """Test cases for extended ServerConfig with URL and auth support."""

    def test_stdio_server_config(self):
        """Test traditional stdio server configuration."""
        config = ServerConfig(
            command="npx",
            args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
            env={"DEBUG": "true"}
        )
        assert config.command == "npx"
        assert len(config.args) == 3
        assert config.env == {"DEBUG": "true"}
        assert not hasattr(config, 'url') or config.url is None

    def test_remote_server_config_with_url(self):
        """Test remote server configuration with URL."""
        config = ServerConfig(
            command="",
            url="https://mcp.linear.app/sse",
        )
        assert config.url == "https://mcp.linear.app/sse"
        assert config.command == ""

    def test_remote_server_config_with_auth_bearer(self):
        """Test remote server configuration with Bearer token auth."""
        config = ServerConfig(
            command="",
            url="https://api.example.com/mcp",
            auth_type="bearer",
            auth_token="my-secret-token"
        )
        assert config.url == "https://api.example.com/mcp"
        assert config.auth_type == "bearer"
        assert config.auth_token == "my-secret-token"

    def test_remote_server_config_with_auth_api_key(self):
        """Test remote server configuration with API key auth."""
        config = ServerConfig(
            command="",
            url="https://api.example.com/mcp",
            auth_type="api_key",
            auth_token="api-key-123",
            auth_header="X-API-Key"
        )
        assert config.auth_type == "api_key"
        assert config.auth_token == "api-key-123"
        assert config.auth_header == "X-API-Key"

    def test_remote_server_config_with_oauth(self):
        """Test remote server configuration with OAuth."""
        config = ServerConfig(
            command="",
            url="https://api.example.com/mcp",
            auth_type="oauth",
            oauth_client_id="client-123",
            oauth_client_secret="secret-456",
            oauth_token_url="https://auth.example.com/token"
        )
        assert config.auth_type == "oauth"
        assert config.oauth_client_id == "client-123"
        assert config.oauth_client_secret == "secret-456"
        assert config.oauth_token_url == "https://auth.example.com/token"

    def test_remote_server_config_with_timeout_and_retry(self):
        """Test remote server configuration with timeout and retry settings."""
        config = ServerConfig(
            command="",
            url="https://api.example.com/mcp",
            timeout=120,
            max_retries=5,
            retry_delay=2.0
        )
        assert config.timeout == 120
        assert config.max_retries == 5
        assert config.retry_delay == 2.0

    def test_remote_server_config_defaults(self):
        """Test remote server configuration with default values."""
        config = ServerConfig(
            command="",
            url="https://api.example.com/mcp"
        )
        assert config.timeout == 60  # Default timeout
        assert config.max_retries == 3  # Default retries
        assert config.retry_delay == 1.0  # Default retry delay
        assert config.auth_type is None  # No auth by default

    def test_session_id_override(self):
        """Test session ID can be configured."""
        config = ServerConfig(
            command="",
            url="https://api.example.com/mcp",
            session_id="my-custom-session-123"
        )
        assert config.session_id == "my-custom-session-123"

    def test_proxy_pattern_compatibility(self):
        """Test compatibility with npx mcp-remote proxy pattern."""
        config = ServerConfig(
            command="npx",
            args=["-y", "mcp-remote", "https://mcp.linear.app/sse"]
        )
        assert config.command == "npx"
        assert "mcp-remote" in config.args
        assert "https://mcp.linear.app/sse" in config.args


class TestMCPConfigWithRemote:
    """Test MCPConfig with remote server configurations."""

    def test_load_config_with_remote_servers(self, tmp_path):
        """Test loading configuration file with remote servers."""
        config_data = {
            "mcpServers": {
                "linear": {
                    "url": "https://mcp.linear.app/sse",
                    "auth_type": "bearer",
                    "auth_token": "lin_api_xxx",
                    "timeout": 90
                },
                "local-fs": {
                    "command": "npx",
                    "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
                }
            }
        }

        config_path = tmp_path / "config.json"
        with open(config_path, "w") as f:
            json.dump(config_data, f)

        config = MCPConfig.load_from_file(str(config_path))

        # Check remote server
        assert "linear" in config.mcp_servers
        linear = config.mcp_servers["linear"]
        assert linear.url == "https://mcp.linear.app/sse"
        assert linear.auth_type == "bearer"
        assert linear.timeout == 90

        # Check local server
        assert "local-fs" in config.mcp_servers
        local_fs = config.mcp_servers["local-fs"]
        assert local_fs.command == "npx"


@pytest.mark.asyncio
class TestHTTPTransport:
    """Test cases for HTTP transport implementation."""

    async def test_http_transport_initialization(self):
        """Test HTTP transport initialization with URL."""
        from mcp_python_client.client.http_transport import HTTPTransport

        transport = HTTPTransport(
            url="https://api.example.com/mcp",
            timeout=60
        )
        assert transport.url == "https://api.example.com/mcp"
        assert transport.timeout == 60

    async def test_http_transport_with_bearer_auth(self):
        """Test HTTP transport with Bearer token authentication."""
        from mcp_python_client.client.http_transport import HTTPTransport

        transport = HTTPTransport(
            url="https://api.example.com/mcp",
            auth_type="bearer",
            auth_token="my-token"
        )

        headers = transport.get_headers()
        assert "Authorization" in headers
        assert headers["Authorization"] == "Bearer my-token"

    async def test_http_transport_with_api_key_auth(self):
        """Test HTTP transport with API key authentication."""
        from mcp_python_client.client.http_transport import HTTPTransport

        transport = HTTPTransport(
            url="https://api.example.com/mcp",
            auth_type="api_key",
            auth_token="my-api-key",
            auth_header="X-API-Key"
        )

        headers = transport.get_headers()
        assert "X-API-Key" in headers
        assert headers["X-API-Key"] == "my-api-key"

    @patch('mcp_python_client.client.http_transport.httpx.AsyncClient')
    async def test_http_post_with_json_response(self, mock_client):
        """Test HTTP POST request with JSON response."""
        from mcp_python_client.client.http_transport import HTTPTransport

        # Mock response
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {"Content-Type": "application/json"}
        mock_response.json = MagicMock(return_value={
            "jsonrpc": "2.0",
            "id": 1,
            "result": {"status": "ok"}
        })
        mock_response.raise_for_status = MagicMock()

        mock_client_instance = AsyncMock()
        mock_client_instance.post = AsyncMock(return_value=mock_response)
        mock_client.return_value.__aenter__.return_value = mock_client_instance

        transport = HTTPTransport(url="https://api.example.com/mcp")

        message = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize"
        }

        response = await transport.send(message)

        assert response["result"]["status"] == "ok"
        mock_client_instance.post.assert_called_once()

    @patch('mcp_python_client.client.http_transport.httpx.AsyncClient')
    async def test_http_post_with_sse_response(self, mock_client):
        """Test HTTP POST request with SSE streaming response."""
        from mcp_python_client.client.http_transport import HTTPTransport

        # Simulate SSE events
        async def mock_iter_lines():
            yield "data: {\"jsonrpc\": \"2.0\", \"id\": 1, \"result\": {\"status\": \"ok\"}}"

        # Mock SSE stream response
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {"Content-Type": "text/event-stream"}
        mock_response.aiter_lines = mock_iter_lines
        mock_response.raise_for_status = MagicMock()

        # Create proper async context manager for the response
        class MockStreamContext:
            async def __aenter__(self):
                return mock_response
            async def __aexit__(self, *args):
                pass

        mock_client_instance = MagicMock()
        mock_client_instance.stream = MagicMock(return_value=MockStreamContext())

        # Create proper async context manager for the client
        class MockClientContext:
            async def __aenter__(self):
                return mock_client_instance
            async def __aexit__(self, *args):
                pass

        mock_client.return_value = MockClientContext()

        transport = HTTPTransport(url="https://api.example.com/mcp")

        message = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize"
        }

        events = []
        async for event in transport.send_stream(message):
            events.append(event)

        assert len(events) == 1
        assert events[0]["result"]["status"] == "ok"

    @patch('mcp_python_client.client.http_transport.httpx.AsyncClient')
    async def test_session_id_handling(self, mock_client):
        """Test Mcp-Session-Id header handling."""
        from mcp_python_client.client.http_transport import HTTPTransport

        # Mock response with session ID
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {
            "Content-Type": "application/json",
            "Mcp-Session-Id": "session-abc-123"
        }
        mock_response.json = MagicMock(return_value={
            "jsonrpc": "2.0",
            "id": 1,
            "result": {"status": "ok"}
        })
        mock_response.raise_for_status = MagicMock()

        mock_client_instance = AsyncMock()
        mock_client_instance.post = AsyncMock(return_value=mock_response)
        mock_client.return_value.__aenter__.return_value = mock_client_instance

        transport = HTTPTransport(url="https://api.example.com/mcp")

        message = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize"
        }

        await transport.send(message)

        # Session ID should be stored
        assert transport.session_id == "session-abc-123"

        # Second request should include session ID header
        await transport.send(message)

        call_args = mock_client_instance.post.call_args_list[1]
        headers = call_args[1]["headers"]
        assert "Mcp-Session-Id" in headers
        assert headers["Mcp-Session-Id"] == "session-abc-123"

    async def test_session_persistence_to_disk(self, tmp_path):
        """Test session ID persistence to disk."""
        from mcp_python_client.client.http_transport import HTTPTransport

        session_dir = tmp_path / ".mcp_sessions"

        transport = HTTPTransport(
            url="https://api.example.com/mcp",
            session_dir=str(session_dir)
        )

        # Set session ID
        transport.session_id = "session-xyz-789"
        await transport.save_session()

        # Verify directory and file were created
        assert session_dir.exists()
        session_files = list(session_dir.glob("*.json"))
        assert len(session_files) == 1

        # Load session in new transport instance
        transport2 = HTTPTransport(
            url="https://api.example.com/mcp",
            session_dir=str(session_dir)
        )
        await transport2.load_session()

        assert transport2.session_id == "session-xyz-789"

    @patch('mcp_python_client.client.http_transport.httpx.AsyncClient')
    async def test_retry_on_failure(self, mock_client):
        """Test retry logic with exponential backoff."""
        from mcp_python_client.client.http_transport import HTTPTransport
        import httpx

        # Mock successful response
        mock_success_response = MagicMock()
        mock_success_response.status_code = 200
        mock_success_response.headers = {"Content-Type": "application/json"}
        mock_success_response.json = MagicMock(return_value={"jsonrpc": "2.0", "id": 1, "result": {}})
        mock_success_response.raise_for_status = MagicMock()

        # First two calls fail, third succeeds
        mock_client_instance = AsyncMock()
        mock_client_instance.post = AsyncMock(side_effect=[
            httpx.RequestError("Network error"),
            httpx.RequestError("Network error"),
            mock_success_response
        ])
        mock_client.return_value.__aenter__.return_value = mock_client_instance

        transport = HTTPTransport(
            url="https://api.example.com/mcp",
            max_retries=3,
            retry_delay=0.1  # Short delay for testing
        )

        message = {"jsonrpc": "2.0", "id": 1, "method": "test"}

        response = await transport.send(message)

        # Should have retried 3 times total
        assert mock_client_instance.post.call_count == 3
        assert response["result"] == {}

    @patch('mcp_python_client.client.http_transport.httpx.AsyncClient')
    async def test_timeout_configuration(self, mock_client):
        """Test timeout configuration."""
        from mcp_python_client.client.http_transport import HTTPTransport

        mock_client_instance = AsyncMock()
        mock_client.return_value.__aenter__.return_value = mock_client_instance

        transport = HTTPTransport(
            url="https://api.example.com/mcp",
            timeout=120
        )

        message = {"jsonrpc": "2.0", "id": 1, "method": "test"}

        # Mock a timeout error
        import httpx
        mock_client_instance.post.side_effect = httpx.TimeoutException("Timeout")

        with pytest.raises(httpx.TimeoutException):
            await transport.send(message)


@pytest.mark.asyncio
class TestOAuthAuthentication:
    """Test cases for OAuth authentication."""

    @patch('mcp_python_client.client.http_transport.httpx.AsyncClient')
    async def test_oauth_token_acquisition(self, mock_client):
        """Test OAuth token acquisition."""
        from mcp_python_client.client.http_transport import HTTPTransport

        # Mock OAuth token response
        mock_token_response = MagicMock()
        mock_token_response.status_code = 200
        mock_token_response.json = MagicMock(return_value={
            "access_token": "oauth-token-123",
            "token_type": "Bearer",
            "expires_in": 3600
        })
        mock_token_response.raise_for_status = MagicMock()

        mock_client_instance = AsyncMock()
        mock_client_instance.post = AsyncMock(return_value=mock_token_response)
        mock_client.return_value.__aenter__.return_value = mock_client_instance

        transport = HTTPTransport(
            url="https://api.example.com/mcp",
            auth_type="oauth",
            oauth_client_id="client-123",
            oauth_client_secret="secret-456",
            oauth_token_url="https://auth.example.com/token"
        )

        await transport.acquire_oauth_token()

        assert transport.oauth_access_token == "oauth-token-123"

        # Check that token is used in subsequent requests
        headers = transport.get_headers()
        assert headers["Authorization"] == "Bearer oauth-token-123"

    @patch('mcp_python_client.client.http_transport.httpx.AsyncClient')
    async def test_oauth_token_refresh(self, mock_client):
        """Test OAuth token refresh when expired."""
        from mcp_python_client.client.http_transport import HTTPTransport
        import time

        # Mock initial token response
        mock_token_response = MagicMock()
        mock_token_response.status_code = 200
        mock_token_response.json = MagicMock(return_value={
            "access_token": "oauth-token-123",
            "token_type": "Bearer",
            "expires_in": 1  # Expires in 1 second
        })
        mock_token_response.raise_for_status = MagicMock()

        # Mock refreshed token response
        mock_refresh_response = MagicMock()
        mock_refresh_response.status_code = 200
        mock_refresh_response.json = MagicMock(return_value={
            "access_token": "oauth-token-456",
            "token_type": "Bearer",
            "expires_in": 3600
        })
        mock_refresh_response.raise_for_status = MagicMock()

        mock_client_instance = AsyncMock()
        mock_client_instance.post = AsyncMock(side_effect=[
            mock_token_response,
            mock_refresh_response
        ])
        mock_client.return_value.__aenter__.return_value = mock_client_instance

        transport = HTTPTransport(
            url="https://api.example.com/mcp",
            auth_type="oauth",
            oauth_client_id="client-123",
            oauth_client_secret="secret-456",
            oauth_token_url="https://auth.example.com/token"
        )

        await transport.acquire_oauth_token()
        assert transport.oauth_access_token == "oauth-token-123"

        # Wait for token to expire
        import asyncio
        await asyncio.sleep(1.1)

        # Should refresh token
        await transport.ensure_valid_oauth_token()
        assert transport.oauth_access_token == "oauth-token-456"
