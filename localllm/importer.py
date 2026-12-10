"""`localllm import` (#110): reuse GGUF models another app already downloaded - Ollama, LM Studio, Jan - instead of
downloading them again.

Finding: Ollama names each blob by its SHA-256 (read from the manifests, no hashing); other files are hashed only when
their size is within 2% of a catalog model's. That is enough to list the candidates (the dry run).

Trusting: a name is not proof, so --apply reads every candidate's bytes and checks the SHA-256 against the catalog pin
before localllm uses it. A file that doesn't match (damaged, half-written, a different build) is reported and left
alone.

Reusing, never copying:
  same drive    hard link into ~/.localllm/models under the catalog's file name: a second name for the same bytes, no
                extra disk space. It is made under a temporary name, the link itself is hashed, and only a match gets
                the real name.
  other drive   a hard link can't cross drives, so localllm records a path reference in ~/.localllm/imported.json
                (path, size, modification time) and runs the file where it is. If the other app changes, moves or
                deletes it, the reference no longer matches and is ignored: localllm then offers its own download.
                `localllm import --forget` removes the references.
The other app's files are only read: never moved, renamed or changed. The same model in two apps is reused once
(the copy on the same drive first). GGUFs that match nothing are listed as unmeasured: we have no scores for them.
Missing folders, unreadable files, broken links and manifests in an unexpected shape are skipped, not fatal.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

from . import catalog, runtime

SIZE_SLACK_GB = 0.06    # catalog sizes are rounded to 0.1 GB
REFS = runtime.HOME / "imported.json"
HEX64 = re.compile(r"[0-9a-f]{64}")
MODEL_LAYER = "application/vnd.ollama.image.model"


@dataclass
class Found:
    app: str
    path: Path
    size: int
    sha256: str | None = None      # from Ollama's blob name, or from hashing the bytes
    name: str = ""                 # the other app's name for it (Ollama tag, file name)
    hashed: bool = False           # sha256 came from reading the bytes (not from a name)
    error: str = ""                # why it couldn't be read


def _home() -> Path:
    return Path(os.environ.get("USERPROFILE") or Path.home())


def ollama_dir() -> Path:
    return Path(os.environ.get("OLLAMA_MODELS") or _home() / ".ollama" / "models")


def _files(root: Path) -> list[Path]:
    """Every file under root; folders that can't be listed are skipped (os.walk ignores errors by default)."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        out += [Path(dirpath) / f for f in sorted(filenames)]
    return out


def _regular(path: Path) -> os.stat_result | None:
    try:
        st = path.stat()
    except (OSError, ValueError):
        return None
    return st if stat.S_ISREG(st.st_mode) else None


def scan_ollama(root: Path | None = None) -> list[Found]:
    """Models from Ollama manifests: the model layer's digest names its blob (sha256-<hex>; sha256:<hex> in old
    versions outside Windows). Manifests are read at any depth (registry/namespace/model/tag, hf.co/user/repo/tag)."""
    root = root or ollama_dir()
    out = []
    for man in _files(root / "manifests"):
        try:
            doc = json.loads(man.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        layers = doc.get("layers") if isinstance(doc, dict) else None
        for layer in layers if isinstance(layers, list) else []:
            if not isinstance(layer, dict) or layer.get("mediaType") != MODEL_LAYER:
                continue
            algo, _, hexd = str(layer.get("digest", "")).partition(":")
            hexd = hexd.lower()
            if algo != "sha256" or not HEX64.fullmatch(hexd):      # also keeps "../" out of the blob path
                continue
            names = [f"sha256-{hexd}"] + ([f"sha256:{hexd}"] if os.name != "nt" else [])
            for blob in (root / "blobs" / n for n in names):
                st = _regular(blob)
                if st:
                    out.append(Found("Ollama", blob, st.st_size, hexd, f"{man.parent.name}:{man.name}"))
                    break
    return out


def gguf_dirs() -> list[tuple[str, Path]]:
    h = _home()
    appdata = Path(os.environ.get("APPDATA") or h / "AppData" / "Roaming")
    return [("LM Studio", h / ".lmstudio" / "models"), ("LM Studio", h / ".cache" / "lm-studio" / "models"),
            ("Jan", h / "jan" / "models"), ("Jan", appdata / "Jan" / "data" / "models"),
            ("Jan", appdata / "Jan" / "data" / "llamacpp" / "models")]


def scan_folders(dirs: list[tuple[str, Path]] | None = None) -> list[Found]:
    """GGUF files in LM Studio / Jan folders. A symlinked file is followed to its target (that's what gets linked);
    broken links and files that can't be read are skipped."""
    out, seen = [], set()
    for app, d in dirs if dirs is not None else gguf_dirs():
        if not d.is_dir():
            continue
        for f in _files(d):
            if f.suffix.lower() != ".gguf" or "mmproj" in f.name.lower():
                continue
            st = _regular(f)
            if not st:
                continue
            try:
                real = f.resolve()
            except (OSError, RuntimeError):
                continue
            if real in seen:
                continue
            seen.add(real)
            out.append(Found(app, real, st.st_size, None, f.name))
    return out


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def match(found: list[Found], hash_file=sha256_of, say=print) -> list[tuple[Found, str | None]]:
    """(file, catalog key or None). Files are hashed only if their size is near a catalog model's."""
    by_sha = {m["sha256"]: k for k, m in catalog.MODELS.items() if m.get("sha256")}
    out = []
    for f in found:
        if f.sha256 is None and any(abs(f.size / 2**30 - m["gb"]) <= 0.02 * m["gb"] + SIZE_SLACK_GB
                                    for m in catalog.MODELS.values()):
            say(f"  hashing {f.name} ({f.size / 2**30:.1f} GB) to check it is the catalog's file ...")
            try:
                f.sha256, f.hashed = hash_file(f.path), True
            except OSError as e:
                f.error = str(e)
        out.append((f, by_sha.get(f.sha256) if f.sha256 else None))
    return out


# --- path references (other drive) -------------------------------------------------------------------------------

def _load_refs() -> dict:
    try:
        d = json.loads(REFS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def _save_refs(refs: dict) -> None:
    REFS.parent.mkdir(parents=True, exist_ok=True)
    tmp = REFS.with_name(REFS.name + ".tmp")
    tmp.write_text(json.dumps(refs, indent=1), encoding="utf-8")
    os.replace(tmp, REFS)


def referenced(key: str) -> Path | None:
    """The other app's file recorded for `key` by `import --apply`, if it is still the file that was verified (same
    size and modification time); else None, and localllm treats the model as not downloaded."""
    r = _load_refs().get(key)
    if not isinstance(r, dict) or not isinstance(r.get("path"), str):
        return None
    p = Path(r["path"])
    st = _regular(p)
    if not st or st.st_size != r.get("size") or st.st_mtime_ns != r.get("mtime_ns"):
        return None
    return p


def forget() -> int:
    """Remove every path reference (the other apps' files are untouched). Returns how many there were."""
    n = len(_load_refs())
    try:
        REFS.unlink()
    except FileNotFoundError:
        pass
    return n


# --- plan and apply ----------------------------------------------------------------------------------------------

def plan(matches: list[tuple[Found, str | None]], models_dir: Path | None = None) -> list[dict]:
    """What --apply would do, one row per file: link / reference / have / duplicate / unmeasured / unreadable."""
    models_dir = models_dir or runtime.HOME / "models"
    rows, used = [], set()
    # the same model in two apps: reuse it once, from a copy on the same drive if there is one
    matches = sorted(matches, key=lambda fk: not (fk[1] and _same_volume(fk[0].path, models_dir)))
    for f, key in matches:
        row = {"app": f.app, "name": f.name, "path": str(f.path), "gb": round(f.size / 2**30, 1), "key": key,
               "sha256": f.sha256, "verified": f.hashed}
        if f.error:
            row["action"], row["error"] = "unreadable", f.error
        elif not key:
            row["action"] = "unmeasured"
        else:
            dest = models_dir / catalog.MODELS[key]["file"]
            row["dest"] = str(dest)
            how = "link" if _same_volume(f.path, models_dir) else "reference"
            if dest.exists() or referenced(key):
                row["action"] = "have"
            elif key in used:
                row["action"], row["fallback"] = "duplicate", how     # used if the first copy fails its check
            else:
                row["action"] = how
                used.add(key)
        rows.append(row)
    return rows


def _same_volume(a: Path, b: Path) -> bool:
    while not b.exists() and b.parent != b:      # models dir not made yet: its nearest existing parent decides
        b = b.parent
    try:
        return os.stat(a).st_dev == os.stat(b).st_dev
    except OSError:
        return False


def _link(r: dict, want: str, hash_file, say) -> None:
    """Hard-link under a temporary name, hash the link (the same bytes), and only then give it the catalog name."""
    dest = Path(r["dest"])
    tmp = dest.with_name(dest.name + ".import")
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        if tmp.exists():
            tmp.unlink()                         # left over from an interrupted import: ours, in our folder
        os.link(r["path"], tmp)
        if not r["verified"]:
            say(f"  checking {r['name']} ({r['gb']} GB) against the catalog's SHA-256 ...")
        if (r["verified"] and r.get("sha256") == want) or hash_file(tmp) == want:
            os.link(tmp, dest)                   # fails if something appeared there meanwhile: nothing overwritten
            r["action"] = "linked"
        else:
            r["action"] = "bad-hash"
    except OSError as e:
        r["action"], r["error"] = "failed", str(e)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def _reference(r: dict, key: str, want: str, hash_file, say) -> None:
    src = Path(r["path"])
    try:
        before = src.stat()
        if not r["verified"]:
            say(f"  checking {r['name']} ({r['gb']} GB) against the catalog's SHA-256 ...")
        ok = (r["verified"] and r.get("sha256") == want) or hash_file(src) == want
        after = src.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            r["action"], r["error"] = "failed", "the file changed while it was being checked"
            return
        if not ok:
            r["action"] = "bad-hash"
            return
        refs = _load_refs()
        refs[key] = {"path": str(src), "size": after.st_size, "mtime_ns": after.st_mtime_ns, "app": r["app"],
                     "name": r["name"]}
        _save_refs(refs)
        r["action"] = "referenced"
    except OSError as e:
        r["action"], r["error"] = "failed", str(e)


def apply(rows: list[dict], hash_file=sha256_of, say=print) -> list[dict]:
    """Verify each candidate's SHA-256 against the catalog, then hard-link it (same drive) or record a path reference
    (other drive). Other apps' files are only read."""
    done = set()
    for r in rows:
        key = r["key"]
        if r["action"] == "duplicate" and key not in done:
            r["action"] = r["fallback"]          # the first copy failed its check: try this one
        if r["action"] not in ("link", "reference"):
            continue
        want = catalog.MODELS[key]["sha256"].lower()
        (_link(r, want, hash_file, say) if r["action"] == "link" else _reference(r, key, want, hash_file, say))
        if r["action"] in ("linked", "referenced"):
            done.add(key)
    return rows


def describe(rows: list[dict], applied: bool) -> str:
    if not rows:
        return "No models from Ollama, LM Studio or Jan found on this PC."
    lines = []
    verbs = {"link": "would link" if not applied else "link", "linked": "linked",
             "reference": "would use in place" if not applied else "use in place", "referenced": "uses in place",
             "have": "already have", "unmeasured": "unmeasured", "failed": "could not reuse",
             "duplicate": "duplicate", "bad-hash": "not the same file", "unreadable": "can't read"}
    pad = " " * 18
    for r in rows:
        what = f"{r['app']}: {r['name']} ({r['gb']} GB)"
        if r["key"]:
            what += f" = {r['key']}"
        line = f"  {verbs[r['action']]:15} {what}"
        if r["action"] in ("reference", "referenced"):
            line += (f"\n{pad}on another drive, so no hard link: localllm runs the file where it is (nothing copied). "
                     f"\n{pad}If the other app changes or deletes it, localllm notices and offers its own download.")
        if r["action"] == "duplicate":
            line += f"\n{pad}the same model as above; reused once"
        if r["action"] == "bad-hash":
            line += (f"\n{pad}its SHA-256 doesn't match the catalog's (damaged, unfinished or a different build): "
                     "not used, and left as it is")
        if r["action"] in ("failed", "unreadable"):
            line += f"\n{pad}{r['error']}"
        lines.append(line)
    if not applied and any(r["action"] in ("link", "reference") for r in rows):
        lines.append("dry run: nothing changed. `localllm import --apply` checks each file's SHA-256 against the "
                     "catalog, then hard-links it (same drive) or uses it in place (other drive): no copy, and the "
                     "other app's files stay as they are.")
    if any(r["action"] == "referenced" for r in rows):
        lines.append(f"path references are in {REFS}; `localllm import --forget` removes them.")
    if any(r["action"] == "unmeasured" for r in rows):
        lines.append("unmeasured: not in localllm's catalog, so there are no scores for them; `localllm list` shows "
                     "the measured models.")
    return "\n".join(lines)
