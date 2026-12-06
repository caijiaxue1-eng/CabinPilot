"""Create the ChatOpenAI client used by CabinPilot.

The OpenAI-compatible endpoint can be DeepSeek or another provider. Network
configuration is deliberately kept here instead of being spread across nodes.
"""

import atexit
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_openai._compat import httpx

from app.llm.telemetry import record_http_request, record_http_response

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load local development variables without overriding explicitly exported values.
load_dotenv(PROJECT_ROOT / ".env", override=False)


def build_llm() -> ChatOpenAI:
    """Build a deterministic ChatOpenAI client for an OpenAI-compatible API."""
    api_key = os.getenv("API95_KEY")
    base_url = os.getenv("API95_BASE_URL")
    model_name = os.getenv("API95_MODEL")

    missing = [
        name
        for name, value in (
            ("API95_KEY", api_key),
            ("API95_BASE_URL", base_url),
            ("API95_MODEL", model_name),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(
            "Missing required environment variables: " + ", ".join(missing)
        )

    network_mode = os.getenv("API95_NETWORK_MODE", "direct").strip().lower()
    if network_mode not in {"direct", "proxy"}:
        raise ValueError("API95_NETWORK_MODE must be 'direct' or 'proxy'.")

    timeout = httpx.Timeout(
        90.0,
        connect=20.0,
        read=90.0,
        write=30.0,
        pool=30.0,
    )
    limits = httpx.Limits(
        max_connections=10,
        max_keepalive_connections=5,
        keepalive_expiry=20.0,
    )

    client_options: dict[str, object] = {
        # Avoid inheriting an unexpected proxy from the shell environment.
        "trust_env": False,
        "timeout": timeout,
        "limits": limits,
    }
    if network_mode == "proxy":
        client_options["proxy"] = os.getenv(
            "API95_PROXY",
            "http://127.0.0.1:7897",
        )

    http_client = httpx.Client(
        **client_options,
        event_hooks={"request": [record_http_request], "response": [record_http_response]},
    )

    try:
        llm = ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=0,
            timeout=timeout,
            max_retries=3,
            http_client=http_client,
            http_async_client=httpx.AsyncClient(**client_options),
            http_socket_options=(),
        )
    except Exception:
        http_client.close()
        raise

    # The client is shared by the chat model for the life of this process.
    atexit.register(http_client.close)

    logger.info(
        "Initialized ChatOpenAI model=%s network_mode=%s base_url=%s",
        model_name,
        network_mode,
        base_url,
    )
    return llm
