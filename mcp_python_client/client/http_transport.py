"""HTTP/SSE transport implementation for MCP remote servers."""

import json
import asyncio
import hashlib
import time
from pathlib import Path
from typing import Any, Dict, Optional, AsyncGenerator
from urllib.parse import urlparse

import httpx
from loguru import logger

from .utils import exponential_retry


class HTTPTransport:
    """HTTP/SSE transport for remote MCP servers.

    Implements the MCP Streamable HTTP transport specification:
    - Supports POST with JSON or SSE responses
    - Supports GET for SSE streaming
    - Handles Mcp-Session-Id header for session management
    - Supports Bearer, API Key, and OAuth authentication
    - Implements retry logic with exponential backoff
    """

    def __init__(
        self,
        url: str,
        auth_type: Optional[str] = None,
        auth_token: Optional[str] = None,
        auth_header: Optional[str] = None,
        oauth_client_id: Optional[str] = None,
        oauth_client_secret: Optional[str] = None,
        oauth_token_url: Optional[str] = None,
        oauth_scope: Optional[str] = None,
        timeout: int = 60,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        session_id: Optional[str] = None,
        persist_session: bool = True,
        session_dir: Optional[str] = None,
    ):
        """Initialize HTTP transport.

        Args:
            url: Base URL for the MCP server
            auth_type: Authentication type ('bearer', 'api_key', 'oauth')
            auth_token: Bearer token or API key
            auth_header: Custom header name for API key auth
            oauth_client_id: OAuth client ID
            oauth_client_secret: OAuth client secret
            oauth_token_url: OAuth token endpoint URL
            oauth_scope: OAuth scope
            timeout: Request timeout in seconds
            max_retries: Maximum retry attempts
            retry_delay: Base delay between retries
            session_id: Override session ID
            persist_session: Whether to persist session to disk
            session_dir: Directory for session persistence
        """
        self.url = url
        self.auth_type = auth_type
        self.auth_token = auth_token
        self.auth_header = auth_header or "Authorization"

        # OAuth configuration
        self.oauth_client_id = oauth_client_id
        self.oauth_client_secret = oauth_client_secret
        self.oauth_token_url = oauth_token_url
        self.oauth_scope = oauth_scope
        self.oauth_access_token: Optional[str] = None
        self.oauth_token_expires_at: Optional[float] = None

        # Connection configuration
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        # Session management
        self.session_id = session_id
        self.persist_session = persist_session
        self.session_dir = session_dir or str(Path.home() / ".mcp_sessions")

        # Message ID counter for JSON-RPC
        self._message_id = 0

    def _get_session_file_path(self) -> Path:
        """Get the file path for session persistence."""
        # Create a safe filename from the URL
        parsed = urlparse(self.url)
        hostname = parsed.hostname or "unknown"
        safe_name = hashlib.md5(self.url.encode()).hexdigest()[:8]
        filename = f"{hostname}_{safe_name}.json"

        session_path = Path(self.session_dir)
        session_path.mkdir(parents=True, exist_ok=True)

        return session_path / filename

    async def save_session(self) -> None:
        """Save session ID to disk."""
        if not self.persist_session or not self.session_id:
            return

        try:
            session_file = self._get_session_file_path()
            session_data = {
                "session_id": self.session_id,
                "url": self.url,
                "timestamp": time.time()
            }

            with open(session_file, 'w') as f:
                json.dump(session_data, f)

            logger.debug(f"Saved session to {session_file}")
        except Exception as e:
            logger.warning(f"Failed to save session: {e}")

    async def load_session(self) -> None:
        """Load session ID from disk."""
        if not self.persist_session:
            return

        try:
            session_file = self._get_session_file_path()

            if not session_file.exists():
                return

            with open(session_file, 'r') as f:
                session_data = json.load(f)

            # Only load if URL matches
            if session_data.get("url") == self.url:
                self.session_id = session_data.get("session_id")
                logger.debug(f"Loaded session from {session_file}")
        except Exception as e:
            logger.warning(f"Failed to load session: {e}")

    def get_headers(self) -> Dict[str, str]:
        """Get HTTP headers for requests.

        Returns:
            Dictionary of headers including authentication and session ID
        """
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }

        # Add authentication headers
        if self.auth_type == "bearer" and self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        elif self.auth_type == "api_key" and self.auth_token:
            if self.auth_header == "Authorization":
                headers["Authorization"] = f"Bearer {self.auth_token}"
            else:
                headers[self.auth_header] = self.auth_token
        elif self.auth_type == "oauth" and self.oauth_access_token:
            headers["Authorization"] = f"Bearer {self.oauth_access_token}"

        # Add session ID if available
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id

        return headers

    async def acquire_oauth_token(self) -> None:
        """Acquire OAuth access token."""
        if not self.oauth_token_url:
            raise ValueError("OAuth token URL not configured")

        data = {
            "grant_type": "client_credentials",
            "client_id": self.oauth_client_id,
            "client_secret": self.oauth_client_secret,
        }

        if self.oauth_scope:
            data["scope"] = self.oauth_scope

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                self.oauth_token_url,
                data=data,
                headers={"Content-Type": "application/x-www-form-urlencoded"}
            )

            response.raise_for_status()
            token_data = response.json()

            self.oauth_access_token = token_data["access_token"]
            expires_in = token_data.get("expires_in", 3600)
            self.oauth_token_expires_at = time.time() + expires_in

            logger.debug("Acquired OAuth access token")

    async def ensure_valid_oauth_token(self) -> None:
        """Ensure OAuth token is valid, refresh if needed."""
        if self.auth_type != "oauth":
            return

        # Check if token needs to be acquired or refreshed
        if not self.oauth_access_token or not self.oauth_token_expires_at:
            await self.acquire_oauth_token()
        elif time.time() >= self.oauth_token_expires_at - 60:  # Refresh 1 min before expiry
            logger.debug("OAuth token expired, refreshing...")
            await self.acquire_oauth_token()

    @exponential_retry(
        max_retries=3,
        base_delay=1.0,
        max_delay=60.0,
        jitter=True,
        retryable_exceptions=(
            httpx.RequestError,
            httpx.HTTPStatusError,
            httpx.TimeoutException,
        ),
    )
    async def send(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """Send a message via HTTP POST and receive JSON response.

        Args:
            message: JSON-RPC message to send

        Returns:
            JSON-RPC response message

        Raises:
            httpx.HTTPError: On HTTP errors
            ValueError: On invalid response
        """
        # Ensure OAuth token is valid
        await self.ensure_valid_oauth_token()

        headers = self.get_headers()

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                self.url,
                json=message,
                headers=headers,
                follow_redirects=True
            )

            response.raise_for_status()

            # Extract and store session ID if provided
            if "Mcp-Session-Id" in response.headers:
                new_session_id = response.headers["Mcp-Session-Id"]
                if new_session_id != self.session_id:
                    self.session_id = new_session_id
                    await self.save_session()
                    logger.debug(f"Received new session ID: {self.session_id}")

            # Check content type
            content_type = response.headers.get("Content-Type", "")

            if "application/json" in content_type:
                return response.json()
            elif "text/event-stream" in content_type:
                # For SSE response in POST, we need to handle it differently
                # Collect all events and return the last one
                events = []
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data = line[6:]  # Remove "data: " prefix
                        try:
                            event = json.loads(data)
                            events.append(event)
                        except json.JSONDecodeError:
                            continue

                if events:
                    return events[-1]
                else:
                    raise ValueError("No events received from SSE stream")
            else:
                raise ValueError(f"Unexpected content type: {content_type}")

    async def send_stream(
        self,
        message: Dict[str, Any]
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Send a message via HTTP POST and receive SSE stream.

        Args:
            message: JSON-RPC message to send

        Yields:
            JSON-RPC messages from SSE stream

        Raises:
            httpx.HTTPError: On HTTP errors
        """
        # Ensure OAuth token is valid
        await self.ensure_valid_oauth_token()

        headers = self.get_headers()

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream(
                "POST",
                self.url,
                json=message,
                headers=headers,
                follow_redirects=True
            ) as response:
                response.raise_for_status()

                # Extract and store session ID if provided
                if "Mcp-Session-Id" in response.headers:
                    new_session_id = response.headers["Mcp-Session-Id"]
                    if new_session_id != self.session_id:
                        self.session_id = new_session_id
                        await self.save_session()
                        logger.debug(f"Received new session ID: {self.session_id}")

                # Process SSE stream
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data = line[6:]  # Remove "data: " prefix
                        try:
                            event = json.loads(data)
                            yield event
                        except json.JSONDecodeError as e:
                            logger.warning(f"Failed to parse SSE event: {e}")
                            continue

    async def get_stream(self) -> AsyncGenerator[Dict[str, Any], None]:
        """Connect via HTTP GET for SSE streaming.

        Yields:
            JSON-RPC messages from SSE stream

        Raises:
            httpx.HTTPError: On HTTP errors
        """
        # Ensure OAuth token is valid
        await self.ensure_valid_oauth_token()

        headers = self.get_headers()
        headers["Accept"] = "text/event-stream"  # GET requires SSE

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream(
                "GET",
                self.url,
                headers=headers,
                follow_redirects=True
            ) as response:
                response.raise_for_status()

                # Extract and store session ID if provided
                if "Mcp-Session-Id" in response.headers:
                    new_session_id = response.headers["Mcp-Session-Id"]
                    if new_session_id != self.session_id:
                        self.session_id = new_session_id
                        await self.save_session()
                        logger.debug(f"Received new session ID: {self.session_id}")

                # Process SSE stream
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data = line[6:]  # Remove "data: " prefix
                        try:
                            event = json.loads(data)
                            yield event
                        except json.JSONDecodeError as e:
                            logger.warning(f"Failed to parse SSE event: {e}")
                            continue

    def next_message_id(self) -> int:
        """Get next message ID for JSON-RPC.

        Returns:
            Incrementing message ID
        """
        self._message_id += 1
        return self._message_id

    async def close(self) -> None:
        """Clean up resources."""
        # Save session one last time
        await self.save_session()
