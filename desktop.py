import socket
import threading
import time

import uvicorn
import webview

from app.main import app


def _wait_for_server(server: uvicorn.Server, thread: threading.Thread) -> None:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if server.started:
            return
        if not thread.is_alive():
            raise RuntimeError("The SimpFile local server stopped before it was ready")
        time.sleep(0.05)
    raise TimeoutError("The SimpFile local server did not start in time")


def main() -> None:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(128)
    port = listener.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    )
    server_thread = threading.Thread(
        target=server.run,
        kwargs={"sockets": [listener]},
        name="simpfile-api",
        daemon=True,
    )
    server_thread.start()

    try:
        _wait_for_server(server, server_thread)
        webview.create_window(
            "SimpFile",
            f"http://127.0.0.1:{port}/",
            width=1360,
            height=900,
            min_size=(800, 600),
        )
        webview.start()
    finally:
        server.should_exit = True
        server_thread.join(timeout=5)
        listener.close()


if __name__ == "__main__":
    main()
