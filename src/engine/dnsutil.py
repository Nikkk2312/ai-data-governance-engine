"""One place for DNS lookups, tuned so a dead name server does not stall a run.

Laptops often list a name server that no longer answers (an old Wi-Fi router,
a VPN that is off). With stock settings every lookup would wait on it first.
Here each server gets a short turn, unusable entries are dropped, and the
server that answered last is tried first on the next lookup.
"""

from __future__ import annotations

import threading

try:
    import dns.exception
    import dns.resolver
    HAS_DNS = True
except ImportError:  # the engine still runs, with DNS checks reported as off
    HAS_DNS = False

PER_SERVER_SECONDS = 1.5   # how long one name server may take
LOOKUP_SECONDS = 5.0       # how long a whole lookup may take

_lock = threading.Lock()
_preferred: str | None = None  # the name server that answered last


class DNSUnavailable(Exception):
    """DNS could not be reached, so nothing is known about the name."""


class NoRecord(Exception):
    """The name does not exist, or has no record of the type asked for."""


def _resolver():
    resolver = dns.resolver.Resolver()
    servers = [ns for ns in resolver.nameservers if str(ns) not in ("0.0.0.0", "::")]
    if _preferred and _preferred in servers:
        servers.remove(_preferred)
        servers.insert(0, _preferred)
    if servers:
        resolver.nameservers = servers
    resolver.timeout = PER_SERVER_SECONDS
    resolver.lifetime = LOOKUP_SECONDS
    return resolver


def resolve(name: str, record_type: str):
    """Look up ``name``. Returns the dnspython answer.

    Raises ``NoRecord`` when the name or record type does not exist and
    ``DNSUnavailable`` when no name server could be reached.
    """
    global _preferred
    if not HAS_DNS:
        raise DNSUnavailable("the dnspython library is not installed")
    try:
        answer = _resolver().resolve(name, record_type)
    except (dns.resolver.NXDOMAIN, dns.resolver.NoAnswer) as exc:
        raise NoRecord(str(exc)) from None
    except Exception as exc:  # timeouts, no name servers, no network, bad names
        raise DNSUnavailable(str(exc)) from None
    server = getattr(answer, "nameserver", None)
    if server:
        with _lock:
            _preferred = str(server)
    return answer
