"""Example: Connecting to Linear.app remote MCP server.

This example demonstrates how to connect to Linear's remote MCP server
using the HTTP/SSE transport.

Requirements:
- Linear API key (get from https://linear.app/settings/api)
- Set LINEAR_API_KEY environment variable or add to config

Usage:
    export LINEAR_API_KEY=lin_api_xxx
    python examples/linear_remote_example.py
"""

import asyncio
import os
import sys
from pathlib import Path

# Add parent directory to path for local development
sys.path.insert(0, str(Path(__file__).parent.parent))

from mcp_python_client import MCPClient
from loguru import logger


async def main():
    """Demonstrate Linear.app remote MCP connection."""

    # Option 1: Using config file
    # Create a config.json file with:
    # {
    #   "mcpServers": {
    #     "linear": {
    #       "url": "https://mcp.linear.app/sse",
    #       "auth_type": "bearer",
    #       "auth_token": "lin_api_xxx",
    #       "timeout": 90
    #     }
    #   }
    # }

    # Option 2: Using programmatic configuration (shown below)
    linear_api_key = os.environ.get("LINEAR_API_KEY")
    if not linear_api_key:
        logger.error("LINEAR_API_KEY environment variable not set")
        logger.info("Get your API key from: https://linear.app/settings/api")
        return

    anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not anthropic_api_key:
        logger.error("ANTHROPIC_API_KEY environment variable not set")
        return

    # Create client with Linear remote server configuration
    mcp_servers = {
        "mcpServers": {
            "linear": {
                "url": "https://mcp.linear.app/sse",
                "auth_type": "bearer",
                "auth_token": linear_api_key,
                "timeout": 90,
                "max_retries": 3,
                "persist_session": True
            }
        }
    }

    logger.info("Initializing MCP client with Linear remote server...")

    client = MCPClient(
        mcp_servers=mcp_servers,
        api_key=anthropic_api_key,
        model="anthropic/claude-3-5-sonnet-20241022"
    )

    try:
        # Connect to Linear server
        logger.info("Connecting to Linear MCP server...")
        await client.connect_to_server("linear")

        # List available tools
        tools = client.get_available_tools()
        logger.info(f"\nAvailable Linear tools ({len(tools)}):")
        for tool in tools:
            tool_func = tool.get("function", {})
            print(f"  - {tool_func.get('name')}: {tool_func.get('description')}")

        # Example 1: List issues
        logger.info("\n=== Example 1: List recent issues ===")
        query = "Show me my recent Linear issues"

        async for chunk in client.aprocess_query(query):
            print(chunk, end="", flush=True)
        print("\n")

        # Example 2: Create an issue (commented out to avoid creating test issues)
        # logger.info("\n=== Example 2: Create an issue ===")
        # query = "Create a new issue titled 'Test MCP Integration' with description 'Testing remote MCP connection'"
        #
        # async for chunk in client.aprocess_query(query):
        #     print(chunk, end="", flush=True)
        # print("\n")

        # Example 3: Search issues
        logger.info("\n=== Example 3: Search issues ===")
        query = "Find all issues assigned to me that are in progress"

        async for chunk in client.aprocess_query(query):
            print(chunk, end="", flush=True)
        print("\n")

    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # Cleanup
        await client.cleanup()
        logger.info("Cleanup complete")


if __name__ == "__main__":
    asyncio.run(main())
