"""
EchoGuard — WebSocket Connection Manager
Manages all connected dashboard clients for real-time alert broadcasting.
"""

from fastapi import WebSocket
from typing import List
from utils.logger import get_logger

log = get_logger("WS")


class WebSocketManager:
    """
    Tracks active WebSocket connections and broadcasts messages to all clients.

    Usage:
        manager = WebSocketManager()
        await manager.connect(websocket)
        await manager.broadcast({"alert": "Fall Detected"})
    """

    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        """Accept and register a new WebSocket connection."""
        await websocket.accept()
        self.active_connections.append(websocket)
        log.info(f"Dashboard connected — {len(self.active_connections)} client(s) active")

    def disconnect(self, websocket: WebSocket):
        """Remove a disconnected client."""
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        log.info(f"Dashboard disconnected — {len(self.active_connections)} client(s) active")

    async def broadcast(self, message: dict):
        """Send a JSON message to ALL connected dashboard clients."""
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                disconnected.append(connection)

        # Clean up dead connections
        for conn in disconnected:
            self.disconnect(conn)

        if self.active_connections:
            log.info(f"Broadcast sent to {len(self.active_connections)} client(s)")

    @property
    def client_count(self) -> int:
        return len(self.active_connections)
