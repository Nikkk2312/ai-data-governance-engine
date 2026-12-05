"""Test setup: the whole suite runs offline.

No test may depend on the internet. Name lookups are made to fail at once, so
the engine takes its "DNS could not be reached" path, which is the path a
laptop on a plane or a locked-down CI runner takes. The optional local LLM is
switched off so results never depend on what is installed on the machine.
"""

from __future__ import annotations

import os
import socket
from pathlib import Path

import pytest

os.environ["FORGE_DISABLE_LLM"] = "1"


def _offline(*args, **kwargs):
    raise socket.gaierror("network is switched off for tests")


socket.getaddrinfo = _offline
socket.gethostbyname = _offline
socket.create_connection = _offline

try:
    import dns.resolver

    def _no_dns(*args, **kwargs):
        raise dns.resolver.NoNameservers("network is switched off for tests")

    dns.resolver.Resolver.resolve = _no_dns
    dns.resolver.resolve = _no_dns
except ImportError:  # the engine works without dnspython too
    pass

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def handmade_csv() -> Path:
    """A 13-row hand-made list with known duplicates, blanks and messy job titles."""
    return FIXTURES / "handmade_leads.csv"


@pytest.fixture()
def client():
    """A web client with its own cookie jar, talking to the app in-process."""
    from fastapi.testclient import TestClient

    from engine.web.app import app

    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client
