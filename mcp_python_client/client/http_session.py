"""HTTP session wrapper for MCP client integration."""

import json
from typing import Any, Dict, List, Optional
from contextlib import asynccontextmanager

from loguru import logger
from mcp.types import Tool, InitializeResult, CallToolResult

from .http_transport import HTTPTransport


class HTTPClientSession:
    """HTTP-based MCP client session.

    Provides a similar interface to mcp.ClientSession but using HTTP transport.
    """

    def __init__(self, transport: HTTPTransport):
        """Initialize HTTP client session.

        Args:
            transport: HTTP transport instance
        """
        self.transport = transport
        self._initialized = False
        self._tools: List[Tool] = []

    async def initialize(self) -> InitializeResult:
        """Initialize the MCP session.

        Returns:
            Initialization result from server

        Raises:
            RuntimeError: If initialization fails
        """
        logger.info("Initializing HTTP MCP session")

        message = {
            "jsonrpc": "2.0",
            "id": self.transport.next_message_id(),
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {
                    "tools": {},
                    "resources": {},
                    "prompts": {}
                },
                "clientInfo": {
                    "name": "mcp-python-client",
                    "version": "0.2.0"
                }
            }
        }

        try:
            response = await self.transport.send(message)

            if "error" in response:
                raise RuntimeError(f"Initialization error: {response['error']}")

            if "result" not in response:
                raise RuntimeError("No result in initialization response")

            self._initialized = True
            logger.info("HTTP MCP session initialized successfully")

            # Convert response to InitializeResult
            result_data = response["result"]

            # Send initialized notification
            await self._send_notification("notifications/initialized")

            return InitializeResult(**result_data)

        except Exception as e:
            logger.error(f"Failed to initialize HTTP session: {e}")
            raise

    async def _send_notification(self, method: str, params: Optional[Dict] = None) -> None:
        """Send a JSON-RPC notification (no response expected).

        Args:
            method: Notification method name
            params: Optional parameters
        """
        message = {
            "jsonrpc": "2.0",
            "method": method
        }

        if params:
            message["params"] = params

        try:
            # Notifications don't expect a response, but we still send them
            await self.transport.send(message)
        except Exception as e:
            logger.warning(f"Failed to send notification {method}: {e}")

    async def list_tools(self) -> Any:
        """List available tools from the server.

        Returns:
            Object with tools list attribute
        """
        logger.debug("Listing tools via HTTP")

        message = {
            "jsonrpc": "2.0",
            "id": self.transport.next_message_id(),
            "method": "tools/list"
        }

        try:
            response = await self.transport.send(message)

            if "error" in response:
                raise RuntimeError(f"Failed to list tools: {response['error']}")

            if "result" not in response:
                raise RuntimeError("No result in list_tools response")

            # Convert tools to Tool objects
            tools_data = response["result"].get("tools", [])
            self._tools = []

            for tool_data in tools_data:
                tool = Tool(
                    name=tool_data["name"],
                    description=tool_data.get("description", ""),
                    inputSchema=tool_data.get("inputSchema", {})
                )
                self._tools.append(tool)

            logger.debug(f"Listed {len(self._tools)} tools")

            # Return an object with tools attribute for compatibility
            class ToolsList:
                def __init__(self, tools):
                    self.tools = tools

            return ToolsList(self._tools)

        except Exception as e:
            logger.error(f"Failed to list tools: {e}")
            raise

    async def call_tool(
        self,
        name: str,
        arguments: Optional[Dict[str, Any]] = None
    ) -> CallToolResult:
        """Call a tool on the server.

        Args:
            name: Tool name
            arguments: Tool arguments

        Returns:
            Tool execution result
        """
        logger.debug(f"Calling tool {name} with args: {arguments}")

        message = {
            "jsonrpc": "2.0",
            "id": self.transport.next_message_id(),
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": arguments or {}
            }
        }

        try:
            response = await self.transport.send(message)

            if "error" in response:
                error_msg = response["error"].get("message", str(response["error"]))
                logger.error(f"Tool call error: {error_msg}")

                # Return error as CallToolResult
                return CallToolResult(
                    content=[{"type": "text", "text": f"Error: {error_msg}"}],
                    isError=True
                )

            if "result" not in response:
                raise RuntimeError("No result in tool call response")

            result_data = response["result"]

            # Convert to CallToolResult
            content = result_data.get("content", [])
            is_error = result_data.get("isError", False)

            # Ensure content has proper structure
            if not content:
                content = [{"type": "text", "text": "Tool executed successfully"}]

            # Convert content items to proper format
            formatted_content = []
            for item in content:
                if isinstance(item, dict):
                    formatted_content.append(item)
                elif isinstance(item, str):
                    formatted_content.append({"type": "text", "text": item})
                else:
                    formatted_content.append({"type": "text", "text": str(item)})

            return CallToolResult(
                content=formatted_content,
                isError=is_error
            )

        except Exception as e:
            logger.error(f"Failed to call tool {name}: {e}")
            # Return error result instead of raising
            return CallToolResult(
                content=[{"type": "text", "text": f"Error calling tool: {str(e)}"}],
                isError=True
            )

    async def list_resources(self) -> Any:
        """List available resources from the server.

        Returns:
            Object with resources list
        """
        message = {
            "jsonrpc": "2.0",
            "id": self.transport.next_message_id(),
            "method": "resources/list"
        }

        response = await self.transport.send(message)

        if "error" in response:
            raise RuntimeError(f"Failed to list resources: {response['error']}")

        class ResourcesList:
            def __init__(self, resources):
                self.resources = resources

        return ResourcesList(response.get("result", {}).get("resources", []))

    async def list_prompts(self) -> Any:
        """List available prompts from the server.

        Returns:
            Object with prompts list
        """
        message = {
            "jsonrpc": "2.0",
            "id": self.transport.next_message_id(),
            "method": "prompts/list"
        }

        response = await self.transport.send(message)

        if "error" in response:
            raise RuntimeError(f"Failed to list prompts: {response['error']}")

        class PromptsList:
            def __init__(self, prompts):
                self.prompts = prompts

        return PromptsList(response.get("result", {}).get("prompts", []))

    async def __aenter__(self):
        """Async context manager entry."""
        # Load existing session if available
        await self.transport.load_session()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.transport.close()
        return False


@asynccontextmanager
async def http_client(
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
    """Create an HTTP client session context manager.

    This function provides a similar interface to mcp.client.stdio.stdio_client
    but for HTTP/SSE transport.

    Args:
        url: MCP server URL
        auth_type: Authentication type
        auth_token: Authentication token
        auth_header: Custom auth header name
        oauth_client_id: OAuth client ID
        oauth_client_secret: OAuth client secret
        oauth_token_url: OAuth token URL
        oauth_scope: OAuth scope
        timeout: Request timeout
        max_retries: Max retry attempts
        retry_delay: Retry delay
        session_id: Session ID override
        persist_session: Whether to persist session
        session_dir: Session directory

    Yields:
        HTTPClientSession instance
    """
    transport = HTTPTransport(
        url=url,
        auth_type=auth_type,
        auth_token=auth_token,
        auth_header=auth_header,
        oauth_client_id=oauth_client_id,
        oauth_client_secret=oauth_client_secret,
        oauth_token_url=oauth_token_url,
        oauth_scope=oauth_scope,
        timeout=timeout,
        max_retries=max_retries,
        retry_delay=retry_delay,
        session_id=session_id,
        persist_session=persist_session,
        session_dir=session_dir,
    )

    async with HTTPClientSession(transport) as session:
        yield session
