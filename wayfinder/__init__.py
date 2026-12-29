"""Wayfinder: an AI destination finder built on LangGraph, MCP, Supabase and NVIDIA NIM."""
import sys

__version__ = "0.1.0"

if sys.platform == "win32":
    # psycopg's async mode cannot run on Windows' default ProactorEventLoop. The MCP client falls back to a
    # thread-based subprocess transport on the selector loop, so stdio tool servers keep working.
    import asyncio
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
