"""MCP server exposing the FA copilot tools, so any MCP client (Claude Desktop, Claude Code,
an IDE) can investigate the lakehouse.

    nandlake-mcp --lakehouse data/lakehouse          # stdio transport

Example client config:

    {"mcpServers": {"nandlake": {"command": "nandlake-mcp",
                                  "args": ["--lakehouse", "/path/to/data/lakehouse"]}}}
"""

from __future__ import annotations

import argparse
import json

from nandlake.copilot.investigator import investigate as _investigate
from nandlake.copilot.toolkit import FAToolkit
from nandlake.data import LocalSource


def build_server(tk: FAToolkit):
    from mcp.server.mcpserver import MCPServer

    server = MCPServer(
        name="nandlake-fa-copilot",
        instructions="Failure-analysis tools over a synthetic NAND test lakehouse. "
        "Gather evidence with these tools and cite it; the data is synthetic.",
    )

    @server.tool(description="Run one read-only SQL SELECT over the gold tables.")
    def sql(query: str) -> str:
        return json.dumps(tk.sql(query), default=str)

    @server.tool(description="Search the failure-analysis knowledge base.")
    def search_knowledge(query: str) -> str:
        return json.dumps(tk.search_knowledge(query), default=str)

    @server.tool(description="Genealogy, bins and parametric values of one die.")
    def die_profile(die_uid: str) -> str:
        return json.dumps(tk.die_profile(die_uid), default=str)

    @server.tool(description="Yield, bins, tools and radial profile of one wafer.")
    def wafer_summary(wafer_id: str) -> str:
        return json.dumps(tk.wafer_summary(wafer_id), default=str)

    @server.tool(description="Yield and bin pareto of one lot against the other lots.")
    def lot_summary(lot_id: str) -> str:
        return json.dumps(tk.lot_summary(lot_id), default=str)

    @server.tool(description="Equipment and tester commonality of fails, for all lots or one lot.")
    def commonality_scan(lot_id: str | None = None) -> str:
        return json.dumps(tk.commonality_scan(lot_id), default=str)

    @server.tool(description="Full evidence-based investigation of a die, wafer, lot or free-text question.")
    def investigate(target: str) -> str:
        return _investigate(tk, target).markdown

    return server


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Serve the FA copilot tools over MCP (stdio).")
    ap.add_argument("--lakehouse", default="data/lakehouse")
    args = ap.parse_args(argv)
    build_server(FAToolkit(LocalSource(args.lakehouse))).run("stdio")


if __name__ == "__main__":
    main()
