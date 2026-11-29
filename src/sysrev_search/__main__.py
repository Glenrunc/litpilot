"""`uv run python -m sysrev_search`: start the web interface on http://127.0.0.1:8000."""

import uvicorn

if __name__ == "__main__":
    uvicorn.run("sysrev_search.entrypoints.web.main:app", host="127.0.0.1", port=8000)
