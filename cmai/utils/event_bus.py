import asyncio
import logging
from collections.abc import Callable
from datetime import datetime
from typing import Any, Self

logger = logging.getLogger("EventBus")


class EventBus:
    """Central event bus for agent telemetry and system auditing."""

    _instance: "EventBus | None" = None
    _subscribers: dict[str, list[Callable]] = {}

    def __new__(cls) -> Self:
        """Singleton pattern for central event bus."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def subscribe(self, event_type: str, callback: Callable) -> None:
        if event_type not in self._subscribers:
            self._subscribers[event_type] = []
        self._subscribers[event_type].append(callback)

    def on(self, event_type: str) -> Callable[[Callable], Callable]:
        """Decorator for event subscription."""

        def decorator(callback: Callable) -> Callable:
            self.subscribe(event_type, callback)
            return callback

        return decorator

    def emit(self, event_type: str, payload: dict[str, Any]) -> None:
        timestamp = datetime.now().isoformat()
        full_payload = {
            "event_type": event_type,
            "timestamp": timestamp,
            "data": payload,
        }

        logger.info(f"EVENT [{event_type}]: {payload}")

        # Trigger any specific callbacks
        if event_type in self._subscribers:
            for callback in self._subscribers[event_type]:
                try:
                    if asyncio.iscoroutinefunction(callback):
                        asyncio.create_task(callback(full_payload))
                    else:
                        callback(full_payload)
                except Exception as e:
                    logger.exception(f"Error in EventBus callback for {event_type}: {e}")


# Global instance
event_bus = EventBus()
