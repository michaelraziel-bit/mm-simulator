"""Entry point.

    uv run main.py          # http://127.0.0.1:5001  (docs at /docs)

Port 5001, not 5000: macOS AirPlay Receiver binds 5000. `reload` is for
development only -- and never expose this to a network.
"""

from __future__ import annotations

import uvicorn


def main() -> None:
    uvicorn.run("api.app:app", host="127.0.0.1", port=5001, reload=True)


if __name__ == "__main__":
    main()
