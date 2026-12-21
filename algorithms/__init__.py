"""Server-side aggregation strategies used by the active runners."""

from .async_fl import AsynchronousStrategy, AsyncHistory

__all__ = ["AsynchronousStrategy", "AsyncHistory"]
