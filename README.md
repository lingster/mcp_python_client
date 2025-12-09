# MCP Python Client

A reusable Python client for interacting with MCP (Machine Conversation Protocol) servers and LLMs.

## Features

- **Connect to multiple MCP servers** - Both local (stdio) and remote (HTTP/SSE)
- **Remote MCP support** - Full implementation of MCP remote specification (2025-03-26)
- **Flexible authentication** - Bearer tokens, API keys, and OAuth support
- **Session management** - Automatic session persistence with Mcp-Session-Id headers
- **Call tools** - Execute tools provided by any connected MCP server
- **LLM integration** - Process queries using various LLM models via LiteLLM
- **Streaming responses** - Real-time streaming for interactive applications
- **Resilient connections** - Configurable retry logic with exponential backoff
- **Type-safe configuration** - Pydantic models for robust config validation

## Installation

```bash
pip install mcp-python-client
```

## Quick Start

```python
import asyncio
from mcp_python_client import MCPClient

async def main():
    # Create a client with your preferred LLM settings
    client = MCPClient(
        model="anthropic/claude-3-sonnet-20240229",
        api_key="your_api_key_here"  # Or set via env var
    )
    
    # Connect to MCP servers defined in your config
    await client.connect_to_all_servers()
    
    # Process a query
    query = "What is the current weather in New York?"
    
    # Stream response
    async for chunk in client.aprocess_query(query):
        print(chunk, end="", flush=True)
    
    # Clean up
    await client.cleanup()

# Run the example
asyncio.run(main())
```

## Configuration

The client looks for a configuration file in the following locations:

1. Path specified when creating the client
2. `~/.config/mcp-client/config.json`
3. `~/.mcp-client.json`
4. `./mcp-client.json`
5. `./config.json`

### Local Servers (stdio)

Example configuration for local MCP servers:

```json
{
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
      "env": {
        "DEBUG": "false"
      }
    },
    "python-server": {
      "command": "mcp-python-server",
      "args": []
    }
  }
}
```

### Remote Servers (HTTP/SSE)

Example configuration for remote MCP servers with various authentication methods:

#### Bearer Token Authentication

```json
{
  "mcpServers": {
    "linear": {
      "url": "https://mcp.linear.app/sse",
      "auth_type": "bearer",
      "auth_token": "lin_api_xxx",
      "timeout": 90,
      "max_retries": 3,
      "persist_session": true
    }
  }
}
```

#### API Key Authentication

```json
{
  "mcpServers": {
    "custom-api": {
      "url": "https://api.example.com/mcp",
      "auth_type": "api_key",
      "auth_token": "your-api-key",
      "auth_header": "X-API-Key",
      "timeout": 60
    }
  }
}
```

#### OAuth Authentication

```json
{
  "mcpServers": {
    "oauth-api": {
      "url": "https://api.example.com/mcp",
      "auth_type": "oauth",
      "oauth_client_id": "your-client-id",
      "oauth_client_secret": "your-client-secret",
      "oauth_token_url": "https://auth.example.com/oauth/token",
      "oauth_scope": "mcp.read mcp.write"
    }
  }
}
```

### Mixed Configuration

You can combine local and remote servers in a single configuration:

```json
{
  "mcpServers": {
    "linear": {
      "url": "https://mcp.linear.app/sse",
      "auth_type": "bearer",
      "auth_token": "lin_api_xxx"
    },
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
    }
  }
}
```

### Configuration Options

#### Remote Server Options

- `url` (required) - Remote MCP server URL
- `auth_type` - Authentication type: `bearer`, `api_key`, or `oauth`
- `auth_token` - Bearer token or API key value
- `auth_header` - Custom header name for API key auth (default: `Authorization`)
- `oauth_client_id` - OAuth client ID
- `oauth_client_secret` - OAuth client secret
- `oauth_token_url` - OAuth token endpoint
- `oauth_scope` - OAuth scope string
- `timeout` - Request timeout in seconds (default: 60)
- `max_retries` - Maximum retry attempts (default: 3)
- `retry_delay` - Base delay between retries in seconds (default: 1.0)
- `session_id` - Custom session ID (optional, auto-managed by default)
- `persist_session` - Save session to disk (default: true)

#### Local Server Options

- `command` (required) - Executable command
- `args` - Command line arguments
- `env` - Environment variables

## Examples

### Linear.app Remote Connection

```python
import asyncio
import os
from mcp_python_client import MCPClient

async def main():
    # Using config file (see examples/linear_config.json)
    client = MCPClient(
        config_path="linear_config.json",
        api_key=os.environ["ANTHROPIC_API_KEY"]
    )

    await client.connect_to_server("linear")

    # Use Linear tools via natural language
    async for chunk in client.aprocess_query("Show my recent issues"):
        print(chunk, end="", flush=True)

    await client.cleanup()

asyncio.run(main())
```

### Programmatic Configuration

```python
import asyncio
from mcp_python_client import MCPClient

async def main():
    mcp_servers = {
        "mcpServers": {
            "linear": {
                "url": "https://mcp.linear.app/sse",
                "auth_type": "bearer",
                "auth_token": "lin_api_xxx",
                "timeout": 90
            }
        }
    }

    client = MCPClient(
        mcp_servers=mcp_servers,
        api_key="your-anthropic-key",
        model="anthropic/claude-3-5-sonnet-20241022"
    )

    await client.connect_to_all_servers()

    # Your code here

    await client.cleanup()

asyncio.run(main())
```

### More Examples

See the `examples/` directory for more detailed examples:
- `linear_remote_example.py` - Complete Linear.app integration
- `remote_server_example.py` - Various remote server configurations
- `basic_usage.py` - Basic client usage
- `tool_usage.py` - Tool calling examples

## Transport Support

This client implements the **MCP Remote Specification (2025-03-26)** with full support for:

- ✅ **Streamable HTTP** - POST and GET methods with JSON and SSE responses
- ✅ **Session Management** - Automatic `Mcp-Session-Id` header handling
- ✅ **Authentication** - Bearer tokens, API keys, and OAuth 2.0
- ✅ **Retry Logic** - Configurable exponential backoff
- ✅ **Session Persistence** - Sessions saved to `~/.mcp_sessions/`
- ✅ **stdio Transport** - Traditional local server support

## Advanced Usage

See the [documentation](https://github.com/lingster/mcp-python-client) for more advanced usage examples and API details.

## Publishing
``` 
uv build
uv publish
```
## License

MIT
