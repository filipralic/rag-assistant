"""ASGI entrypoint: `uvicorn rag_assistant.main:app`."""

import logging

from rag_assistant.api.app import create_app

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = create_app()
