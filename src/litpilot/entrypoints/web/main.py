"""Web app wiring: production sources and a thread pool for background searches.

Run: `uv run python -m litpilot` (or `uv run uvicorn litpilot.entrypoints.web.main:app`).
"""

from concurrent.futures import ThreadPoolExecutor

from litpilot.entrypoints.production import production_sources
from litpilot.entrypoints.web.app import create_app
from litpilot.services.review import ReviewStore

executor = ThreadPoolExecutor(max_workers=4)
app = create_app(ReviewStore(), production_sources, executor.submit)
