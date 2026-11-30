"""`localllm import` (#110): Ollama / LM Studio / Jan models are matched by SHA-256, verified by reading their bytes,
and hard-linked (same drive) or used in place (other drive); the other apps' files never change; dry run by default."""
import contextlib
import hashlib
import io
import json
import os
from types import SimpleNamespace

import pytest

from localllm import catalog, importer

BODY = b"GGUF" + bytes(range(256)) * 64
SHA = hashlib.sha256(BODY).hexdigest()


@pytest.fixture
def cat(monkeypatch):
    monkeypatch.setattr(catalog, "MODELS", {"tiny": {"file": "tiny-Q4.gguf", "gb": len(BODY) / 2**30, "sha256": SHA}})


def _ollama(root, name="tiny", digest=SHA, data=BODY):
    (root / "blobs").mkdir(parents=True)
    (root / "blobs" / f"sha256-{digest}").write_bytes(data)
    man = root / "manifests" / "registry.ollama.ai" / "library" / name
    man.mkdir(parents=True)
    (man / "latest").write_text(json.dumps({"layers": [
        {"mediaType": "application/vnd.ollama.image.license", "digest": "sha256:" + "0" * 64},
        {"mediaType": "application/vnd.ollama.image.model", "digest": f"sha256:{digest}"}]}))


def test_ollama_blobs_are_matched_without_hashing(tmp_path, cat):
    _ollama(tmp_path / "ollama")
    found = importer.scan_ollama(tmp_path / "ollama")
    assert [(f.app, f.name, f.sha256) for f in found] == [("Ollama", "tiny:latest", SHA)]
    rows = importer.match(found, hash_file=lambda p: pytest.fail("hashed an Ollama blob"))
    assert rows[0][1] == "tiny"


def test_lm_studio_files_are_hashed_only_near_a_catalog_size(tmp_path, cat, monkeypatch):
    monkeypatch.setattr(importer, "SIZE_SLACK_GB", 0)
    d = tmp_path / "lms" / "pub" / "repo"
    d.mkdir(parents=True)
    (d / "renamed.gguf").write_bytes(BODY)
    (d / "big-other.gguf").write_bytes(b"x" * (len(BODY) * 3))
    (d / "mmproj-F16.gguf").write_bytes(BODY)                     # projectors are not models
    hashed = []
    rows = importer.match(importer.scan_folders([("LM Studio", tmp_path / "lms")]),
                          hash_file=lambda p: hashed.append(p.name) or importer.sha256_of(p))
    assert hashed == ["renamed.gguf"]
    assert {f.name: k for f, k in rows} == {"big-other.gguf": None, "renamed.gguf": "tiny"}


def test_dry_run_changes_nothing_and_apply_hard_links(tmp_path, cat):
    _ollama(tmp_path / "ollama")
    blob = tmp_path / "ollama" / "blobs" / f"sha256-{SHA}"
    before = (blob.stat().st_mtime, blob.read_bytes())
    models = tmp_path / "localllm" / "models"
    rows = importer.plan(importer.match(importer.scan_ollama(tmp_path / "ollama")), models)
    text = importer.describe(rows, applied=False)
    assert rows[0]["action"] == "link" and "would link" in text and "dry run: nothing changed" in text
    assert not models.exists()
    importer.apply(rows)
    dest = models / "tiny-Q4.gguf"
    assert rows[0]["action"] == "linked" and dest.read_bytes() == BODY
    assert os.stat(dest).st_ino == os.stat(blob).st_ino and os.stat(blob).st_nlink == 2      # a link, not a copy
    assert (blob.stat().st_mtime, blob.read_bytes()) == before                               # Ollama's file as it was
    again = importer.plan(importer.match(importer.scan_ollama(tmp_path / "ollama")), models)
    assert again[0]["action"] == "have"


def test_unknown_and_other_drive_rows(tmp_path, cat, monkeypatch):
    _ollama(tmp_path / "ollama", name="mystery", digest="ab" * 32, data=b"GGUF other")
    _ollama(tmp_path / "o2")
    rows = importer.plan(importer.match(importer.scan_ollama(tmp_path / "ollama") + importer.scan_ollama(tmp_path / "o2")),
                         tmp_path / "m")
    assert sorted(r["action"] for r in rows) == ["link", "unmeasured"]
    monkeypatch.setattr(importer, "_same_volume", lambda a, b: False)
    rows = importer.plan(importer.match(importer.scan_ollama(tmp_path / "o2")), tmp_path / "m")
    text = importer.describe(rows, applied=False)
    assert rows[0]["action"] == "reference" and "would use in place" in text and "nothing copied" in text


def test_the_same_model_in_two_apps_is_linked_once_from_the_same_drive(tmp_path, cat, monkeypatch):
    _ollama(tmp_path / "far")
    _ollama(tmp_path / "near")
    near = str(tmp_path / "near")
    monkeypatch.setattr(importer, "_same_volume", lambda a, b: str(a).startswith(near))
    found = importer.scan_ollama(tmp_path / "far") + importer.scan_ollama(tmp_path / "near")
    rows = importer.apply(importer.plan(importer.match(found), tmp_path / "m"))
    assert sorted(r["action"] for r in rows) == ["duplicate", "linked"]
    assert next(r for r in rows if r["action"] == "linked")["path"].startswith(near)


def test_hashing_says_what_it_is_doing(tmp_path, cat, monkeypatch):
    monkeypatch.setattr(importer, "SIZE_SLACK_GB", 0)
    d = tmp_path / "jan"
    d.mkdir()
    (d / "a.gguf").write_bytes(BODY)
    said = []
    importer.match(importer.scan_folders([("Jan", d)]), say=said.append)
    assert said and said[0].startswith("  hashing a.gguf (")


def test_nothing_found():
    assert importer.describe([], applied=False) == "No models from Ollama, LM Studio or Jan found on this PC."


# --- verification before trust ---------------------------------------------------------------------------------

def test_an_ollama_blob_whose_bytes_dont_match_its_name_is_not_used(tmp_path, cat):
    _ollama(tmp_path / "ollama", data=b"GGUF damaged or half-written")         # named SHA, other bytes
    blob = tmp_path / "ollama" / "blobs" / f"sha256-{SHA}"
    before = (blob.stat().st_mtime_ns, blob.read_bytes())
    models = tmp_path / "models"
    rows = importer.plan(importer.match(importer.scan_ollama(tmp_path / "ollama")), models)
    assert rows[0]["action"] == "link"                                          # the dry run trusts the name ...
    importer.apply(rows, say=lambda m: None)
    assert rows[0]["action"] == "bad-hash"                                      # ... --apply checks the bytes
    assert list(models.iterdir()) == []                                         # no file, no leftover temp link
    assert (blob.stat().st_mtime_ns, blob.read_bytes()) == before and os.stat(blob).st_nlink == 1
    assert "not the same file" in importer.describe(rows, applied=True)


def test_apply_hashes_the_link_not_just_the_name(tmp_path, cat):
    _ollama(tmp_path / "ollama")
    hashed, said = [], []
    rows = importer.plan(importer.match(importer.scan_ollama(tmp_path / "ollama")), tmp_path / "m")
    importer.apply(rows, hash_file=lambda p: hashed.append(p.name) or importer.sha256_of(p), say=said.append)
    assert rows[0]["action"] == "linked" and hashed == ["tiny-Q4.gguf.import"] and "checking tiny:latest" in said[0]


def test_files_hashed_while_matching_are_not_hashed_twice(tmp_path, cat, monkeypatch):
    monkeypatch.setattr(importer, "SIZE_SLACK_GB", 0)
    d = tmp_path / "lms"
    d.mkdir()
    (d / "x.gguf").write_bytes(BODY)
    rows = importer.plan(importer.match(importer.scan_folders([("LM Studio", d)]), say=lambda m: None), tmp_path / "m")
    importer.apply(rows, hash_file=lambda p: pytest.fail("hashed twice"), say=lambda m: None)
    assert rows[0]["action"] == "linked" and (tmp_path / "m" / "tiny-Q4.gguf").read_bytes() == BODY


def test_a_link_that_fails_leaves_nothing_behind(tmp_path, cat, monkeypatch):
    _ollama(tmp_path / "ollama")
    rows = importer.plan(importer.match(importer.scan_ollama(tmp_path / "ollama")), tmp_path / "m")

    def denied(src, dst):
        raise PermissionError(13, "Access is denied")
    monkeypatch.setattr(importer.os, "link", denied)
    importer.apply(rows, say=lambda m: None)
    assert rows[0]["action"] == "failed" and "denied" in rows[0]["error"]
    assert list((tmp_path / "m").iterdir()) == []
    assert "could not reuse" in importer.describe(rows, applied=True)


def test_a_bad_first_copy_falls_back_to_the_duplicate(tmp_path, cat, monkeypatch):
    _ollama(tmp_path / "bad", data=b"GGUF broken")
    _ollama(tmp_path / "good")
    monkeypatch.setattr(importer, "_same_volume", lambda a, b: True)
    found = importer.scan_ollama(tmp_path / "bad") + importer.scan_ollama(tmp_path / "good")
    rows = importer.apply(importer.plan(importer.match(found), tmp_path / "m"), say=lambda m: None)
    assert [r["action"] for r in rows] == ["bad-hash", "linked"]
    assert (tmp_path / "m" / "tiny-Q4.gguf").read_bytes() == BODY


def test_a_file_that_cant_be_read_is_reported_not_fatal(tmp_path, cat, monkeypatch):
    monkeypatch.setattr(importer, "SIZE_SLACK_GB", 0)
    d = tmp_path / "jan"
    d.mkdir()
    (d / "locked.gguf").write_bytes(BODY)

    def locked(p):
        raise PermissionError(13, "Permission denied")
    rows = importer.plan(importer.match(importer.scan_folders([("Jan", d)]), hash_file=locked, say=lambda m: None),
                         tmp_path / "m")
    assert rows[0]["action"] == "unreadable"
    assert "can't read" in importer.describe(importer.apply(rows), applied=True)


# --- other drive: a verified path reference ----------------------------------------------------------------------

def _other_drive(tmp_path, monkeypatch, data=BODY):
    _ollama(tmp_path / "ollama", data=data)
    monkeypatch.setattr(importer, "_same_volume", lambda a, b: False)
    return importer.plan(importer.match(importer.scan_ollama(tmp_path / "ollama")), tmp_path / "m")


def test_other_drive_is_used_in_place_after_its_hash_checks_out(tmp_path, cat, monkeypatch):
    from localllm import cli
    blob = tmp_path / "ollama" / "blobs" / f"sha256-{SHA}"
    rows = importer.apply(_other_drive(tmp_path, monkeypatch), say=lambda m: None)
    assert rows[0]["action"] == "referenced" and not (tmp_path / "m").exists()          # nothing linked or copied
    assert json.loads(importer.REFS.read_text())["tiny"]["path"] == str(blob)
    monkeypatch.setattr(cli.runtime, "HOME", tmp_path / "home")
    monkeypatch.delenv("LOCALLLM_MODELS", raising=False)
    assert cli._have_model("tiny") == blob and cli._model_path("tiny") == blob and not cli.first_run()
    text = importer.describe(rows, applied=True)
    assert "uses in place" in text and "import --forget" in text
    again = importer.plan(importer.match(importer.scan_ollama(tmp_path / "ollama")), tmp_path / "m")
    assert again[0]["action"] == "have"
    # the other app rewrites the file: the reference no longer counts, localllm offers its own download
    os.utime(blob, ns=(blob.stat().st_atime_ns, blob.stat().st_mtime_ns + 10**9))
    assert cli._have_model("tiny") is None and cli.first_run()
    blob.unlink()                                                                       # or deletes it
    assert importer.referenced("tiny") is None


def test_other_drive_with_a_bad_hash_is_not_referenced(tmp_path, cat, monkeypatch):
    rows = importer.apply(_other_drive(tmp_path, monkeypatch, data=b"GGUF not it"), say=lambda m: None)
    assert rows[0]["action"] == "bad-hash" and not importer.REFS.exists()


def test_other_drive_file_changing_while_hashed_is_not_referenced(tmp_path, cat, monkeypatch):
    rows = _other_drive(tmp_path, monkeypatch)

    def hash_and_touch(p):
        digest = importer.sha256_of(p)
        os.utime(p, ns=(p.stat().st_atime_ns, p.stat().st_mtime_ns + 10**9))
        return digest
    importer.apply(rows, hash_file=hash_and_touch, say=lambda m: None)
    assert rows[0]["action"] == "failed" and "changed" in rows[0]["error"] and not importer.REFS.exists()


def test_forget_removes_references_only(tmp_path, cat, monkeypatch):
    from localllm import cli
    importer.apply(_other_drive(tmp_path, monkeypatch), say=lambda m: None)
    blob = tmp_path / "ollama" / "blobs" / f"sha256-{SHA}"
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cli.cmd_import(SimpleNamespace(forget=True, apply=False))
    assert "removed 1 path reference" in out.getvalue() and not importer.REFS.exists() and blob.read_bytes() == BODY
    with contextlib.redirect_stdout(out):
        cli.cmd_import(SimpleNamespace(forget=True, apply=False))
    assert "no path references to remove" in out.getvalue()


@pytest.mark.parametrize("content", ["not json", "[]", '{"tiny": "x"}', '{"tiny": {"path": 3}}'])
def test_a_broken_references_file_is_ignored(cat, content):
    importer.REFS.write_text(content)
    assert importer.referenced("tiny") is None


# --- odd layouts ------------------------------------------------------------------------------------------------

def test_odd_ollama_layouts_are_skipped_not_fatal(tmp_path, cat):
    root = tmp_path / "ollama"
    _ollama(root)                                                               # one good model
    man = root / "manifests" / "registry.ollama.ai" / "library"
    layer = lambda digest: json.dumps({"layers": [{"mediaType": importer.MODEL_LAYER, "digest": digest}]})  # noqa: E731
    bad = {"list": "[]", "layers-not-list": '{"layers": 3}', "layer-not-dict": '{"layers": ["x"]}',
           "no-blob": layer("sha256:" + "c" * 64), "traversal": layer("sha256:../../x"), "md5": layer("md5:" + "a" * 32),
           "dirblob": layer("sha256:" + "d" * 64)}
    for name, text in bad.items():
        (man / name).mkdir()
        (man / name / "latest").write_text(text)
    (root / "blobs" / f"sha256-{'d' * 64}").mkdir()                             # a blob that is a folder
    (man / "binary").mkdir()
    (man / "binary" / "latest").write_bytes(b"\xff\xfe\x00garbage")
    deep = root / "manifests" / "hf.co" / "someone" / "Some-GGUF"               # hf.co/user/repo/tag
    deep.mkdir(parents=True)
    (deep / "Q4_K_M").write_text(layer(f"sha256:{SHA.upper()}"))
    assert sorted(f.name for f in importer.scan_ollama(root)) == ["Some-GGUF:Q4_K_M", "tiny:latest"]
    assert importer.scan_ollama(tmp_path / "nothing-here") == []
    (tmp_path / "only-blobs" / "blobs").mkdir(parents=True)
    assert importer.scan_ollama(tmp_path / "only-blobs") == []


@pytest.mark.skipif(os.name == "nt", reason="':' can't be in a Windows file name")
def test_old_ollama_blob_names_with_a_colon(tmp_path, cat):
    _ollama(tmp_path / "o")
    blobs = tmp_path / "o" / "blobs"
    (blobs / f"sha256-{SHA}").rename(blobs / f"sha256:{SHA}")
    assert [f.path.name for f in importer.scan_ollama(tmp_path / "o")] == [f"sha256:{SHA}"]


def test_broken_links_and_missing_folders_are_skipped(tmp_path, cat):
    d = tmp_path / "lms"
    d.mkdir()
    (d / "real.gguf").write_bytes(BODY)
    try:
        (d / "dangling.gguf").symlink_to(d / "gone.gguf")
        (d / "alias.gguf").symlink_to(d / "real.gguf")
    except (OSError, NotImplementedError):
        pytest.skip("this PC can't make symlinks")
    found = importer.scan_folders([("LM Studio", d), ("Jan", tmp_path / "missing")])
    assert [(f.name, f.path) for f in found] == [("alias.gguf", (d / "real.gguf").resolve())]   # once, by its target
