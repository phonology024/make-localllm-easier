"""HTTPS to the outside (llama.cpp, models, benchmark data, the update check) on Windows PCs whose certificate store
trips Python up.

Python also hands OpenSSL every certificate in Windows' intermediate ("CA") store. That store can hold an old
cross-signed copy of a root whose own issuer is missing; OpenSSL then follows the copy and fails with "unable to get
issuer certificate" on a good server (seen with github.com). `urlopen` then asks once more, building the chain from the
system's trusted ROOT certificates only. The certificate and the host name are checked both times: nothing is ever
fetched unverified."""
from __future__ import annotations

import contextlib
import ssl
import urllib.error
import urllib.request


def _roots_only() -> ssl.SSLContext | None:
    """A context that trusts the system's ROOT store and nothing else from it. None on other systems."""
    if not hasattr(ssl, "enum_certificates"):                # Windows only
        return None
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)           # certificate and host name are required
    for cert, encoding, trust in ssl.enum_certificates("ROOT"):
        if encoding == "x509_asn" and (trust is True or ssl.Purpose.SERVER_AUTH.oid in trust):
            with contextlib.suppress(ssl.SSLError):          # one unreadable entry must not lose the others
                ctx.load_verify_locations(cadata=cert)
    return ctx


def urlopen(url, *args, **kwargs):
    """urllib.request.urlopen. Only when the server's certificate fails the check, and only on Windows, it is checked
    once more against the ROOT store alone; every other failure, and a second failed check, is raised as usual."""
    try:
        return urllib.request.urlopen(url, *args, **kwargs)
    except urllib.error.URLError as e:
        if not isinstance(e.reason, ssl.SSLCertVerificationError) or "context" in kwargs:
            raise
        context = _roots_only()
        if context is None:
            raise
        return urllib.request.urlopen(url, *args, context=context, **kwargs)
