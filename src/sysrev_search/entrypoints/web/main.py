"""Web app wiring: production sources and a thread pool for background searches.

Run: `uv run python -m sysrev_search` (or `uv run uvicorn sysrev_search.entrypoints.web.main:app`).
"""

from concurrent.futures import ThreadPoolExecutor

from sysrev_search.entrypoints.production import production_chaser, production_searchers
from sysrev_search.entrypoints.web.app import create_app
from sysrev_search.services.review import ReviewStore

executor = ThreadPoolExecutor(max_workers=4)
app = create_app(ReviewStore(), production_searchers(), production_chaser(), executor.submit)
