import asyncio
import logging
import random
from collections.abc import Callable
from functools import wraps
from typing import Any

logger = logging.getLogger("Backoff")


def exponential_backoff(
    retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 10.0,
    jitter: bool = True,
) -> Callable[[Callable], Callable]:
    """Decorator for exponential backoff on function failure."""

    def decorator(func: Callable) -> Callable:
        """Decorator for function wrapping."""

        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            """Wrapper for function execution."""
            delay = base_delay
            last_exception = None

            for i in range(retries + 1):
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    if i == retries:
                        break

                    wait_time = delay
                    if jitter:
                        wait_time += random.uniform(0, 0.1 * delay)

                    wait_time = min(wait_time, max_delay)
                    logger.warning(
                        "Attempt %d failed: %s. Retrying in %.2fs...",
                        i + 1,
                        e,
                        wait_time,
                    )
                    await asyncio.sleep(wait_time)
                    delay *= 2

            if last_exception:
                raise last_exception
            msg = f"All {retries + 1} attempts failed for {func.__name__} without exception."
            raise RuntimeError(msg)

        return wrapper

    return decorator
