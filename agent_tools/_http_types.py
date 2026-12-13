"""Lazy aiohttp type facade that avoids importing aiohttp at startup."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import aiohttp as aiohttp
    from aiohttp import ClientResponse as ClientResponse
    from aiohttp import ClientSession as ClientSession
    from aiohttp import TCPConnector as TCPConnector
    from ._public_resolver import PublicResolver as PublicResolver


def __getattr__(name: str) -> Any:
    if name == "PublicResolver":
        from ._public_resolver import PublicResolver
        value: Any = PublicResolver
    elif name in {"aiohttp", "ClientResponse", "ClientSession", "TCPConnector"}:
        import aiohttp
        value = aiohttp if name == "aiohttp" else getattr(aiohttp, name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value
