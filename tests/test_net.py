"""localllm/net.py: on Windows a certificate that fails the check is checked once more against the ROOT store alone.
It is still checked: these tests also run a real HTTPS server whose certificate nobody trusts."""
import ast
import ssl
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from localllm import bench, cli, net, runtime, updates

PACKAGE = Path(net.__file__).parent
BAD = urllib.error.URLError(ssl.SSLCertVerificationError(1, "certificate verify failed: unable to get issuer certificate"))


@pytest.fixture
def calls(monkeypatch):
    """urllib's urlopen replaced: each call takes the next outcome; an exception is raised, anything else returned."""
    seen, outcomes = [], []

    def fake(url, *args, **kwargs):
        seen.append((url, args, kwargs))
        out = outcomes.pop(0)
        if isinstance(out, BaseException):
            raise out
        return out
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    return seen, outcomes


def test_a_good_request_is_made_once_and_unchanged(calls):
    seen, outcomes = calls
    outcomes.append("response")
    assert net.urlopen("https://example.invalid/a", timeout=7) == "response"
    assert seen == [("https://example.invalid/a", (), {"timeout": 7})]


def test_a_failed_certificate_check_is_tried_once_more_with_the_root_store(calls, monkeypatch):
    seen, outcomes = calls
    roots = object()
    monkeypatch.setattr(net, "_roots_only", lambda: roots)
    outcomes += [BAD, "response"]
    assert net.urlopen("https://example.invalid/a", timeout=7) == "response"
    assert [k for _, _, k in seen] == [{"timeout": 7}, {"context": roots, "timeout": 7}]


def test_a_second_failure_is_raised_and_there_is_no_third_try(calls, monkeypatch):
    seen, outcomes = calls
    monkeypatch.setattr(net, "_roots_only", lambda: object())
    outcomes += [BAD, BAD, "never"]
    with pytest.raises(urllib.error.URLError, match="unable to get issuer"):
        net.urlopen("https://example.invalid/a")
    assert len(seen) == 2


@pytest.mark.parametrize("error", [urllib.error.URLError(OSError("getaddrinfo failed")),
                                   urllib.error.URLError(ssl.SSLError("tlsv1 alert")),
                                   urllib.error.HTTPError("u", 404, "Not Found", {}, None),
                                   TimeoutError("timed out"), ConnectionResetError("reset")],
                         ids=["offline", "other-tls", "404", "timeout", "reset"])
def test_every_other_failure_is_raised_at_once(calls, error):
    seen, outcomes = calls
    outcomes.append(error)
    with pytest.raises(type(error)):
        net.urlopen("https://example.invalid/a")
    assert len(seen) == 1


def test_other_systems_have_no_second_way(calls, monkeypatch):
    seen, outcomes = calls
    monkeypatch.setattr(net, "_roots_only", lambda: None)
    outcomes.append(BAD)
    with pytest.raises(urllib.error.URLError):
        net.urlopen("https://example.invalid/a")
    assert len(seen) == 1


def test_a_context_the_caller_chose_is_not_replaced(calls, monkeypatch):
    seen, outcomes = calls
    monkeypatch.setattr(net, "_roots_only", lambda: object())
    outcomes.append(BAD)
    with pytest.raises(urllib.error.URLError):
        net.urlopen("https://example.invalid/a", context=ssl.create_default_context())
    assert len(seen) == 1


@pytest.mark.skipif(not hasattr(ssl, "enum_certificates"), reason="the ROOT store is Windows'")
def test_the_second_context_still_requires_a_certificate_and_the_right_host_name():
    ctx = net._roots_only()
    assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname is True
    assert ctx.cert_store_stats()["x509_ca"] > 0


def test_a_certificate_nobody_trusts_is_refused_both_times(tmp_path, monkeypatch):
    """A real TLS server with a self-signed certificate: neither way may accept it."""
    import shutil
    import subprocess
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    openssl = shutil.which("openssl")
    if not openssl:
        pytest.skip("needs the openssl command to make a certificate")
    key, cert = tmp_path / "key.pem", tmp_path / "cert.pem"
    made = subprocess.run([openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj",
                           "/CN=localhost", "-keyout", str(key), "-out", str(cert)], capture_output=True)
    if made.returncode:
        pytest.skip("openssl could not make a certificate here")
    served = []

    class Page(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            served.append(self.path)
            self.send_response(200)
            self.end_headers()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Page)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(cert, key)
    server.socket = tls.wrap_socket(server.socket, server_side=True)
    server.handle_error = lambda *a: None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("no_proxy", "localhost,127.0.0.1")
    try:
        with pytest.raises(urllib.error.URLError) as e:
            net.urlopen(f"https://localhost:{server.server_port}/secret", timeout=10)
        assert isinstance(e.value.reason, ssl.SSLCertVerificationError) and served == []
    finally:
        server.shutdown()
        server.server_close()


def test_the_downloads_use_it(monkeypatch, tmp_path):
    assert updates.fetch.__defaults__[0] is net.urlopen, "the update check"
    asked = []

    class Stop(Exception):
        pass

    def spy(url, *a, **k):
        asked.append(getattr(url, "full_url", url))
        raise Stop
    monkeypatch.setattr(net, "urlopen", spy)
    monkeypatch.setattr(bench, "HOME", tmp_path)                     # nothing cached: the data is asked for
    for call in (lambda: runtime._releases("b1"), lambda: runtime._releases("latest"),
                 lambda: cli._download("https://example.invalid/m.gguf", tmp_path / "m.gguf", "m"),
                 lambda: bench._get_json("https://example.invalid/rows"), lambda: bench.load("regional", "th")):
        with pytest.raises(Stop):
            call()
    assert len(asked) == 5 and all(u.startswith("https://") for u in asked)


def test_the_llama_cpp_download_itself_uses_it(monkeypatch, tmp_path):
    asked = []

    def spy(url, *a, **k):
        asked.append(url)
        raise OSError("stop here")
    monkeypatch.setattr(net, "urlopen", spy)
    monkeypatch.setattr(runtime, "HOME", tmp_path)
    monkeypatch.setattr(runtime, "_asset", lambda: "bin-win-vulkan-x64")
    monkeypatch.setattr(runtime, "_releases", lambda build: [{"tag_name": "b1", "assets": [
        {"name": "llama-b1-bin-win-vulkan-x64.zip", "size": 1, "browser_download_url": "https://example.invalid/z.zip"}]}])
    with pytest.raises(OSError, match="stop here"):
        runtime.fetch_server()
    assert asked == ["https://example.invalid/z.zip"]


def test_no_request_to_the_outside_goes_around_it():
    """The files that only reach outside hosts have no direct urlopen; bench's two other outside requests neither."""
    def direct(path):
        return [n.lineno for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))) if isinstance(n, ast.Attribute)
                and n.attr == "urlopen" and isinstance(n.value, ast.Attribute) and n.value.attr == "request"]
    assert direct(PACKAGE / "runtime.py") == [] and direct(PACKAGE / "updates.py") == []
    lines = (PACKAGE / "bench.py").read_text(encoding="utf-8").splitlines()
    outside = [line for line in lines if "urlopen(" in line and ("THAIEXAM" in line or "image_url" in line)]
    assert len(outside) == 2 and all("net.urlopen(" in line for line in outside)
