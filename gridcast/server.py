"""Connects the tools to Claude (or any assistant that supports MCP).

    python -m gridcast.server
"""

from functools import wraps

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from .tools import TOOLS

mcp = MCPServer(
    "gridcast",
    instructions=(
        "Answers questions about US electricity demand forecasts. Take every number from a tool "
        "result; never estimate or do arithmetic on them yourself. Always say whether a result is "
        "from the live record or the backtest. If a tool says there is no data, say so."
    ),
)


def explain(tool):
    """Pass our own messages, such as "unknown grid", on to the assistant."""
    @wraps(tool)
    def wrapped(*args, **kwargs):
        try:
            return tool(*args, **kwargs)
        except ValueError as err:
            raise ToolError(str(err)) from err
    return wrapped


for tool in TOOLS:
    mcp.tool()(explain(tool))

if __name__ == "__main__":
    mcp.run()
