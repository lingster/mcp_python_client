"""Example: Connecting to remote MCP servers via HTTP/SSE.

This example demonstrates various remote MCP server configurations including:
- Bearer token authentication
- API key authentication
- OAuth authentication
- Session management
- Timeout and retry configuration

Usage:
    python examples/remote_server_example.py
"""

import asyncio
import sys
from pathlib import Path

# Add parent directory to path for local development
sys.path.insert(0, str(Path(__file__).parent.parent))

from mcp_python_client import MCPClient
from loguru import logger


async def example_bearer_auth():
    """Example: Remote server with Bearer token authentication."""
    logger.info("=== Bearer Token Authentication Example ===")

    mcp_servers = {
        "mcpServers": {
            "remote-api": {
                "url": "https://api.example.com/mcp",
                "auth_type": "bearer",
                "auth_token": "your-bearer-token-here",
                "timeout": 60,
                "max_retries": 3
            }
        }
    }

    client = MCPClient(
        mcp_servers=mcp_servers,
        api_key="your-llm-api-key",
        model="anthropic/claude-3-5-sonnet-20241022"
    )

    try:
        await client.connect_to_server("remote-api")
        tools = client.get_available_tools()
        logger.info(f"Connected! Found {len(tools)} tools")
    except Exception as e:
        logger.error(f"Connection failed: {e}")
    finally:
        await client.cleanup()


async def example_api_key_auth():
    """Example: Remote server with custom API key header."""
    logger.info("\n=== API Key Authentication Example ===")

    mcp_servers = {
        "mcpServers": {
            "remote-api": {
                "url": "https://api.example.com/mcp",
                "auth_type": "api_key",
                "auth_token": "your-api-key-here",
                "auth_header": "X-API-Key",  # Custom header name
                "timeout": 60
            }
        }
    }

    client = MCPClient(
        mcp_servers=mcp_servers,
        api_key="your-llm-api-key",
        model="anthropic/claude-3-5-sonnet-20241022"
    )

    try:
        await client.connect_to_server("remote-api")
        tools = client.get_available_tools()
        logger.info(f"Connected! Found {len(tools)} tools")
    except Exception as e:
        logger.error(f"Connection failed: {e}")
    finally:
        await client.cleanup()


async def example_oauth():
    """Example: Remote server with OAuth authentication."""
    logger.info("\n=== OAuth Authentication Example ===")

    mcp_servers = {
        "mcpServers": {
            "remote-api": {
                "url": "https://api.example.com/mcp",
                "auth_type": "oauth",
                "oauth_client_id": "your-client-id",
                "oauth_client_secret": "your-client-secret",
                "oauth_token_url": "https://auth.example.com/oauth/token",
                "oauth_scope": "mcp.read mcp.write",
                "timeout": 60
            }
        }
    }

    client = MCPClient(
        mcp_servers=mcp_servers,
        api_key="your-llm-api-key",
        model="anthropic/claude-3-5-sonnet-20241022"
    )

    try:
        await client.connect_to_server("remote-api")
        tools = client.get_available_tools()
        logger.info(f"Connected! Found {len(tools)} tools")
    except Exception as e:
        logger.error(f"Connection failed: {e}")
    finally:
        await client.cleanup()


async def example_mixed_servers():
    """Example: Both remote and local servers."""
    logger.info("\n=== Mixed Remote and Local Servers Example ===")

    mcp_servers = {
        "mcpServers": {
            # Remote HTTP/SSE server
            "linear": {
                "url": "https://mcp.linear.app/sse",
                "auth_type": "bearer",
                "auth_token": "lin_api_xxx",
                "timeout": 90,
                "persist_session": True
            },
            # Local stdio server
            "filesystem": {
                "command": "npx",
                "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
                "env": {"DEBUG": "false"}
            }
        }
    }

    client = MCPClient(
        mcp_servers=mcp_servers,
        api_key="your-llm-api-key",
        model="anthropic/claude-3-5-sonnet-20241022"
    )

    try:
        # Connect to all servers
        await client.connect_to_all_servers()

        # List all available tools
        tools = client.get_available_tools()
        logger.info(f"\nTotal tools available: {len(tools)}")

        # Group by server
        for server_name in client.sessions.keys():
            server_tools = client.server_tools.get(server_name, [])
            logger.info(f"  {server_name}: {len(server_tools)} tools")

    except Exception as e:
        logger.error(f"Error: {e}")
    finally:
        await client.cleanup()


async def example_custom_session():
    """Example: Custom session ID and persistence configuration."""
    logger.info("\n=== Custom Session Configuration Example ===")

    mcp_servers = {
        "mcpServers": {
            "remote-api": {
                "url": "https://api.example.com/mcp",
                "auth_type": "bearer",
                "auth_token": "your-token",
                "session_id": "my-custom-session-123",  # Custom session ID
                "persist_session": True,  # Save session to disk (default)
                "timeout": 120,  # 2 minute timeout
                "max_retries": 5,  # Retry up to 5 times
                "retry_delay": 2.0  # 2 second base delay
            }
        }
    }

    client = MCPClient(
        mcp_servers=mcp_servers,
        api_key="your-llm-api-key",
        model="anthropic/claude-3-5-sonnet-20241022"
    )

    try:
        await client.connect_to_server("remote-api")
        logger.info("Connected with custom session configuration")

        # Session is automatically saved to ~/.mcp_sessions/
        # and will be reused on next connection

    except Exception as e:
        logger.error(f"Connection failed: {e}")
    finally:
        await client.cleanup()


async def main():
    """Run all examples."""
    logger.info("Remote MCP Server Examples\n")
    logger.info("Note: These are demonstration examples.")
    logger.info("Replace URLs and credentials with actual values to test.\n")

    # Uncomment the examples you want to run:

    # await example_bearer_auth()
    # await example_api_key_auth()
    # await example_oauth()
    # await example_mixed_servers()
    # await example_custom_session()

    logger.info("\nTo run these examples, uncomment the desired example calls in main()")
    logger.info("For a working example, see linear_remote_example.py")


if __name__ == "__main__":
    asyncio.run(main())
