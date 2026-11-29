"""`uv run python -m sysrev_search`: start the web interface on http://127.0.0.1:8000.

Settings such as OPENALEX_API_KEY are read from a `.env` file in the current directory
when present (see `.env.example`). Variables already set in the environment win.
"""

from collections.abc import Callable
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

APP = "sysrev_search.entrypoints.web.main:app"


def main(env_file: Path = Path(".env"), run: Callable[..., object] = uvicorn.run) -> None:
    load_dotenv(env_file, override=False)
    run(APP, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
