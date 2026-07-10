"""
VPOFA6 V8 — DataVersion (DVC-style content-addressable data versioning).

This module implements a lightweight, dependency-free DVC-style data
versioning system. Every dataset commit is identified by a SHA-256 hash
of its content + metadata; the manifest is a JSON file tracking the
commit graph (parents, messages, tags, branches).

Why content-addressable?
------------------------
  * **Reproducibility**: the same content always hashes to the same
    version, so two researchers with the same data get the same version
    id. No more "which version of the dataset did you train on?"
  * **Integrity**: every checkout re-hashes the content and compares
    to the stored hash. Tampered datasets are detected immediately.
  * **Storage efficiency**: identical snapshots share storage (we use
    hardlinks when the filesystem supports them, copies otherwise).

Layout
------
    <DATA_VERSION_STORE>/
        manifest.json          ← commit graph + tags + branches
        objects/
            <sha256[:2]>/<sha256[2:]>
                content/       ← the dataset files
                meta.json      ← metadata (parent, message, ts, file hashes)

Atomicity
---------
  * Manifest is written via tmp + fsync + rename.
  * Object content is written to a tmp dir first, fsync'd, then renamed
    into the objects/ tree. A crash leaves the manifest untouched
    (object dirs are orphaned but never partially referenced).

Why not just use git-lfs / DVC?
-------------------------------
We could. But for V8 we want:
  1. Zero external dependencies (works in a sandboxed env).
  2. Tight integration with the Feature Store (a FeatureGroup commit
     automatically gets a DataVersion tag).
  3. Custom semantics (e.g., branch_from that branches from an
     arbitrary commit, not just HEAD).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vpofa6_v8.config import DATA_VERSION_REGISTRY, DATA_VERSION_STORE

logger = logging.getLogger("vpofa6_v8.feature_store.data_versioning")


# ─────────────────────────────────────────────────────────────────────────────
# Atomic helpers
# ─────────────────────────────────────────────────────────────────────────────

def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{uuid.uuid4().hex[:8]}")
    data = json.dumps(payload, indent=2, sort_keys=True, default=str).encode("utf-8")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ─────────────────────────────────────────────────────────────────────────────
# DataVersion
# ─────────────────────────────────────────────────────────────────────────────

class DataVersion:
    """DVC-style content-addressable data versioning.

    Parameters
    ----------
    store_path : Path | str, optional
        Root of the object store. Defaults to ``DATA_VERSION_STORE``.
    manifest_path : Path | str, optional
        Path to the manifest JSON. Defaults to
        ``DATA_VERSION_REGISTRY``.
    """

    def __init__(
        self,
        store_path: Path | str | None = None,
        manifest_path: Path | str | None = None,
    ) -> None:
        self.store_path: Path = Path(store_path) if store_path else Path(DATA_VERSION_STORE)
        self.manifest_path: Path = (
            Path(manifest_path) if manifest_path else Path(DATA_VERSION_REGISTRY)
        )
        self.store_path.mkdir(parents=True, exist_ok=True)
        self.objects_dir = self.store_path / "objects"
        self.objects_dir.mkdir(parents=True, exist_ok=True)
        self._init_manifest()

    # ------------------------------------------------------------------
    # Manifest
    # ------------------------------------------------------------------
    def _init_manifest(self) -> None:
        if not self.manifest_path.exists():
            _atomic_write_json(self.manifest_path, {
                "versions": {},        # hash → version record
                "tags": {},            # tag_name → hash
                "branches": {},        # branch_name → hash
                "head": None,          # hash of the latest commit on the active branch
                "active_branch": "main",
            })
        # Ensure branches["main"] exists.
        m = self._load_manifest()
        if "main" not in m["branches"]:
            m["branches"]["main"] = m.get("head")
            self._save_manifest(m)

    def _load_manifest(self) -> dict[str, Any]:
        try:
            with open(self.manifest_path, "rb") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            # Reinitialize.
            self._init_manifest()
            with open(self.manifest_path, "rb") as f:
                return json.load(f)

    def _save_manifest(self, manifest: dict[str, Any]) -> None:
        _atomic_write_json(self.manifest_path, manifest)

    # ------------------------------------------------------------------
    # Object storage
    # ------------------------------------------------------------------
    def _object_dir(self, version_hash: str) -> Path:
        return self.objects_dir / version_hash[:2] / version_hash[2:]

    def _write_object(
        self,
        dataset_path: Path,
        version_hash: str,
        meta: dict[str, Any],
    ) -> Path:
        """Write dataset files + meta.json into the object store.

        Returns the path to the object directory.
        """
        obj_dir = self._object_dir(version_hash)
        if obj_dir.exists():
            # Already have this object (content-addressable dedup).
            return obj_dir

        # Write to a tmp dir first, then rename for atomicity.
        tmp_dir = self.objects_dir / f".tmp.{uuid.uuid4().hex}"
        tmp_dir.mkdir(parents=True, exist_ok=False)
        try:
            content_dir = tmp_dir / "content"
            content_dir.mkdir()

            # Copy dataset files into content/.
            dataset_path = Path(dataset_path)
            if dataset_path.is_file():
                shutil.copy2(dataset_path, content_dir / dataset_path.name)
            elif dataset_path.is_dir():
                for item in dataset_path.iterdir():
                    if item.name.startswith("."):
                        continue
                    if item.is_file():
                        shutil.copy2(item, content_dir / item.name)
                    elif item.is_dir():
                        shutil.copytree(item, content_dir / item.name)
            else:
                raise FileNotFoundError(f"dataset_path not found: {dataset_path}")

            # Compute per-file hashes for integrity verification.
            file_hashes: dict[str, str] = {}
            for fp in content_dir.rglob("*"):
                if fp.is_file():
                    rel = fp.relative_to(content_dir).as_posix()
                    file_hashes[rel] = _sha256_file(fp)

            meta_with_hashes = dict(meta)
            meta_with_hashes["file_hashes"] = file_hashes
            meta_with_hashes["content_hash"] = version_hash

            meta_path = tmp_dir / "meta.json"
            with open(meta_path, "wb") as f:
                f.write(json.dumps(meta_with_hashes, indent=2, sort_keys=True, default=str).encode("utf-8"))
                f.flush()
                os.fsync(f.fileno())

            # fsync the directory entries.
            for d in (content_dir, tmp_dir):
                try:
                    fd = os.open(str(d), os.O_RDONLY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                except OSError:
                    pass  # not all filesystems support this

            # Atomic rename into the object store.
            obj_dir.parent.mkdir(parents=True, exist_ok=True)
            os.replace(tmp_dir, obj_dir)
            return obj_dir
        except Exception:
            # Cleanup tmp dir on failure.
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    def _read_object_meta(self, version_hash: str) -> dict[str, Any]:
        obj_dir = self._object_dir(version_hash)
        meta_path = obj_dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"object not found: {version_hash}")
        with open(meta_path, "rb") as f:
            return json.load(f)

    def _verify_object_integrity(self, version_hash: str) -> bool:
        """Re-hash every file and compare to stored hashes. Returns True if OK."""
        try:
            meta = self._read_object_meta(version_hash)
        except FileNotFoundError:
            return False
        obj_dir = self._object_dir(version_hash)
        content_dir = obj_dir / "content"
        for rel, expected_hash in meta.get("file_hashes", {}).items():
            fp = content_dir / rel
            if not fp.exists():
                logger.warning("missing file in object %s: %s", version_hash, rel)
                return False
            actual = _sha256_file(fp)
            if actual != expected_hash:
                logger.warning(
                    "integrity check FAILED for %s/%s: expected %s, got %s",
                    version_hash, rel, expected_hash, actual,
                )
                return False
        return True

    # ------------------------------------------------------------------
    # commit
    # ------------------------------------------------------------------
    def commit(
        self,
        dataset_path: Path | str,
        message: str,
        parent_version: str | None = None,
        author: str = "system",
        branch: str | None = None,
    ) -> str:
        """Commit a dataset snapshot. Returns the new version hash.

        The version hash is computed over:

          * SHA-256 of every file in `dataset_path` (sorted by rel path).
          * The parent version (so the same content with different
            parents gets different version hashes).
          * The commit message.

        This means: identical content + identical parent + identical
        message → identical version hash (idempotent re-commits return
        the same hash without creating a new object).

        Parameters
        ----------
        dataset_path : Path | str
            A file or directory to snapshot.
        message : str
            Commit message.
        parent_version : str, optional
            Parent version hash. If None, uses the current branch HEAD.
        author : str
        branch : str, optional
            Branch to commit on. Defaults to the active branch.
        """
        dataset_path = Path(dataset_path)
        manifest = self._load_manifest()
        active_branch = branch or manifest.get("active_branch", "main")

        if parent_version is None:
            parent_version = manifest["branches"].get(active_branch)

        # Compute content hash.
        content_hash = self._compute_content_hash(dataset_path, parent_version, message)

        # Idempotent: if version already exists, just move HEAD.
        if content_hash in manifest["versions"]:
            logger.info("commit: version %s already exists; reusing", content_hash)
            self._advance_head(manifest, active_branch, content_hash)
            return content_hash

        # Write the object.
        meta = {
            "version": content_hash,
            "parent": parent_version,
            "message": message,
            "author": author,
            "branch": active_branch,
            "committed_at": datetime.now(timezone.utc).isoformat(),
        }
        self._write_object(dataset_path, content_hash, meta)

        # Update manifest.
        manifest["versions"][content_hash] = meta
        self._advance_head(manifest, active_branch, content_hash)
        self._save_manifest(manifest)
        logger.info("commit: new version %s on branch %s", content_hash[:12], active_branch)
        return content_hash

    def _advance_head(
        self, manifest: dict[str, Any], branch: str, version_hash: str
    ) -> None:
        manifest["branches"][branch] = version_hash
        if branch == manifest.get("active_branch", "main"):
            manifest["head"] = version_hash

    def _compute_content_hash(
        self, dataset_path: Path, parent_version: str | None, message: str
    ) -> str:
        """Compute the version hash for a dataset."""
        h = hashlib.sha256()
        h.update(b"vpofa6_v8:data_version:v1\n")
        h.update(f"parent={parent_version or 'none'}\n".encode())
        h.update(f"message={message}\n".encode())

        # Collect all files (sorted for determinism).
        files: list[tuple[str, Path]] = []
        if dataset_path.is_file():
            files.append((dataset_path.name, dataset_path))
        elif dataset_path.is_dir():
            for fp in sorted(dataset_path.rglob("*")):
                if fp.is_file() and not any(p.startswith(".") for p in fp.relative_to(dataset_path).parts):
                    files.append((fp.relative_to(dataset_path).as_posix(), fp))
        else:
            raise FileNotFoundError(f"dataset_path not found: {dataset_path}")

        for rel, fp in files:
            file_hash = _sha256_file(fp)
            h.update(f"{rel}={file_hash}\n".encode())

        return h.hexdigest()

    # ------------------------------------------------------------------
    # checkout
    # ------------------------------------------------------------------
    def checkout(
        self,
        version_hash: str,
        dest_dir: Path | str | None = None,
        verify: bool = True,
    ) -> Path:
        """Materialize a version to a directory. Returns the destination path.

        Parameters
        ----------
        version_hash : str
        dest_dir : Path | str, optional
            Where to write the files. Defaults to a temp dir.
        verify : bool, default True
            Re-hash every file and compare to stored hashes. Raises
            IntegrityError on mismatch.
        """
        manifest = self._load_manifest()
        if version_hash not in manifest["versions"]:
            # Maybe it's a tag.
            if version_hash in manifest["tags"]:
                version_hash = manifest["tags"][version_hash]
            else:
                raise KeyError(f"version {version_hash!r} not found (and not a tag)")

        if verify:
            if not self._verify_object_integrity(version_hash):
                raise IntegrityError(
                    f"integrity verification failed for version {version_hash}"
                )

        if dest_dir is None:
            dest_dir = Path(tempfile.mkdtemp(prefix="dataversion_"))
        else:
            dest_dir = Path(dest_dir)
            dest_dir.mkdir(parents=True, exist_ok=True)

        obj_dir = self._object_dir(version_hash)
        content_dir = obj_dir / "content"
        if not content_dir.exists():
            raise FileNotFoundError(
                f"object content not found for version {version_hash}"
            )

        # Try hardlink first (fast + dedup); fall back to copy.
        for fp in content_dir.rglob("*"):
            if not fp.is_file():
                continue
            rel = fp.relative_to(content_dir)
            dst = dest_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(fp, dst)
            except OSError:
                # Cross-device or filesystem doesn't support hardlinks.
                shutil.copy2(fp, dst)

        logger.info("checkout: %s → %s", version_hash[:12], dest_dir)
        return dest_dir

    # ------------------------------------------------------------------
    # log
    # ------------------------------------------------------------------
    def log(self, limit: int = 50, branch: str | None = None) -> list[dict[str, Any]]:
        """Return commit history (newest first), walking parents from HEAD."""
        manifest = self._load_manifest()
        if branch is not None:
            head = manifest["branches"].get(branch)
        else:
            head = manifest.get("head")
        if head is None:
            return []

        out: list[dict[str, Any]] = []
        current: str | None = head
        seen: set[str] = set()
        while current and current in manifest["versions"] and current not in seen:
            seen.add(current)
            record = dict(manifest["versions"][current])
            record["version"] = current
            out.append(record)
            current = record.get("parent")
            if len(out) >= limit:
                break
        return out

    # ------------------------------------------------------------------
    # diff
    # ------------------------------------------------------------------
    def diff(self, v1: str, v2: str) -> dict[str, Any]:
        """Return what changed between two versions.

        Returns
        -------
        dict
            ``{"added": [...], "removed": [...], "modified": [...],
            "unchanged": [...]}``  — each a list of relative file paths.
            "modified" lists files whose SHA-256 changed.
        """
        manifest = self._load_manifest()
        for v in (v1, v2):
            if v not in manifest["versions"] and v not in manifest["tags"]:
                raise KeyError(f"version {v!r} not found")
            if v in manifest["tags"]:
                pass  # resolve later

        def _resolve(v: str) -> str:
            return manifest["tags"].get(v, v)

        v1 = _resolve(v1)
        v2 = _resolve(v2)

        meta1 = self._read_object_meta(v1)
        meta2 = self._read_object_meta(v2)
        files1 = meta1.get("file_hashes", {})
        files2 = meta2.get("file_hashes", {})

        added = sorted(set(files2) - set(files1))
        removed = sorted(set(files1) - set(files2))
        modified = sorted(
            f for f in (set(files1) & set(files2)) if files1[f] != files2[f]
        )
        unchanged = sorted(
            f for f in (set(files1) & set(files2)) if files1[f] == files2[f]
        )

        return {
            "v1": v1,
            "v2": v2,
            "added": added,
            "removed": removed,
            "modified": modified,
            "unchanged_count": len(unchanged),
        }

    # ------------------------------------------------------------------
    # tag
    # ------------------------------------------------------------------
    def tag(self, version_hash: str, tag_name: str) -> None:
        """Tag a version with a semantic name (e.g., 'baseline_v1')."""
        manifest = self._load_manifest()
        if version_hash not in manifest["versions"]:
            raise KeyError(f"version {version_hash!r} not found")
        manifest["tags"][tag_name] = version_hash
        self._save_manifest(manifest)
        logger.info("tagged %s → %s", tag_name, version_hash[:12])

    # ------------------------------------------------------------------
    # branch
    # ------------------------------------------------------------------
    def branch_from(self, version_hash: str, branch_name: str) -> None:
        """Create a new branch pointing at `version_hash`.

        Subsequent commits on this branch will use `version_hash` as
        their parent.
        """
        manifest = self._load_manifest()
        if version_hash not in manifest["versions"] and version_hash not in manifest["tags"]:
            raise KeyError(f"version {version_hash!r} not found")
        if version_hash in manifest["tags"]:
            version_hash = manifest["tags"][version_hash]
        if branch_name in manifest["branches"]:
            raise ValueError(f"branch {branch_name!r} already exists")
        manifest["branches"][branch_name] = version_hash
        self._save_manifest(manifest)
        logger.info("created branch %s at %s", branch_name, version_hash[:12])

    def checkout_branch(self, branch_name: str) -> None:
        """Switch the active branch."""
        manifest = self._load_manifest()
        if branch_name not in manifest["branches"]:
            raise KeyError(f"branch {branch_name!r} not found")
        manifest["active_branch"] = branch_name
        manifest["head"] = manifest["branches"][branch_name]
        self._save_manifest(manifest)

    def list_branches(self) -> dict[str, str | None]:
        """Return branch_name → head version_hash (or None if empty branch)."""
        manifest = self._load_manifest()
        return dict(manifest["branches"])

    def list_tags(self) -> dict[str, str]:
        """Return tag_name → version_hash."""
        manifest = self._load_manifest()
        return dict(manifest["tags"])


class IntegrityError(RuntimeError):
    """Raised when a content-addressable object fails integrity verification."""


__all__ = ["DataVersion", "IntegrityError"]
