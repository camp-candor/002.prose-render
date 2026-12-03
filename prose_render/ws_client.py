import base64
import hashlib
import os
import socket
import struct
from typing import Optional
from urllib.parse import urlparse


class WebSocketError(RuntimeError):
    """Raised when a WebSocket connection or frame read fails."""


class SimpleWebSocket:
    """
    Minimal RFC 6455 text WebSocket client built purely on Python stdlib.
    Designed for listening to ComfyUI's local /ws?clientId=... event stream
    without requiring external dependencies.
    """

    GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

    def __init__(self, url: str, timeout: float = 30.0) -> None:
        self.url = url
        self.timeout = timeout
        self._sock: Optional[socket.socket] = None

    def connect(self) -> None:
        parsed = urlparse(self.url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        sock = socket.create_connection((host, port), timeout=self.timeout)
        sock.settimeout(self.timeout)

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        handshake = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n"
            f"\r\n"
        )
        sock.sendall(handshake.encode("ascii"))

        response = b""
        while b"\r\n\r\n" not in response:
            chunk = sock.recv(4096)
            if not chunk:
                sock.close()
                raise WebSocketError("Connection closed during WebSocket handshake.")
            response += chunk

        header_text = response.split(b"\r\n\r\n", 1)[0].decode("latin-1")
        if "101" not in header_text.splitlines()[0]:
            sock.close()
            raise WebSocketError(f"WebSocket upgrade rejected: {header_text.splitlines()[0]}")

        expected_accept = base64.b64encode(
            hashlib.sha1((key + self.GUID).encode("ascii")).digest()
        ).decode("ascii")
        if expected_accept not in header_text:
            sock.close()
            raise WebSocketError("Invalid Sec-WebSocket-Accept header.")

        self._sock = sock

    def _recv_exact(self, n: int) -> bytes:
        assert self._sock is not None
        buf = bytearray()
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise WebSocketError("WebSocket closed unexpectedly.")
            buf.extend(chunk)
        return bytes(buf)

    def _send_control(self, opcode: int, payload: bytes = b"") -> None:
        if self._sock is None:
            return
        mask_key = os.urandom(4)
        header = bytearray([0x80 | opcode, 0x80 | len(payload)])
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def recv_text(self) -> Optional[str]:
        """Receive the next text message. Returns None on binary/close frames."""
        if self._sock is None:
            raise WebSocketError("WebSocket is not connected.")

        fragments = bytearray()
        is_text = False

        while True:
            b1, b2 = self._recv_exact(2)
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            length = b2 & 0x7F

            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]

            mask_key = self._recv_exact(4) if masked else None
            payload = self._recv_exact(length) if length else b""
            if mask_key:
                payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))

            if opcode == 0x8:  # Close
                self.close()
                return None
            if opcode == 0x9:  # Ping -> Pong
                self._send_control(0xA, payload)
                continue
            if opcode == 0xA:  # Pong
                continue
            if opcode == 0x1:  # Text
                is_text = True
                fragments.extend(payload)
            elif opcode == 0x0:  # Continuation
                fragments.extend(payload)
            elif opcode == 0x2:  # Binary (e.g. ComfyUI preview images)
                is_text = False

            if fin:
                if is_text:
                    return fragments.decode("utf-8", errors="replace")
                return None

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def __enter__(self) -> "SimpleWebSocket":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
