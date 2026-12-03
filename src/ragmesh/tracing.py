"""Optional Langfuse tracing for the agent.

One trace per /chat call. The MCP retrieval call is a LangChain tool, so it shows
up inside that trace as its own span (query in, retrieved chunks out, latency).
Tracing is off unless both LANGFUSE_* keys are set, and the app runs fine without
the `langfuse` package installed.
"""

from typing import Any

from ragmesh.config import settings


def tracing_enabled() -> bool:
    return bool(settings.langfuse_public_key and settings.langfuse_secret_key)


def get_run_config() -> dict[str, Any]:
    """LangChain run config for agent.ainvoke(...). Empty dict when tracing is off."""
    if not tracing_enabled():
        return {}
    try:
        from langfuse import Langfuse
        from langfuse.langchain import CallbackHandler
    except ImportError:
        return {}

    # Initialise the shared client from our settings, so a .env file works too.
    Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
    )
    return {"callbacks": [CallbackHandler()], "run_name": "ragmesh-chat"}
