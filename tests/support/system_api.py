"""Uvicorn entry point used only by Playwright."""
from pytest import MonkeyPatch
from services.api.main import app
from tests.support.product import install

install(MonkeyPatch())
__all__ = ["app"]
