"""Copy-on-write index snapshots over an immutable archive of encoded passages."""

import hashlib
import uuid

import torch

from rag_diag.retrieval.exact import ExactIndex


def _archive(store, snapshot):
    root = store.path.resolve().parent
    path = (root / snapshot["vector_file"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Vector archive must be inside the trace directory")
    with path.open("rb") as handle:
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
        if snapshot.get("vectors_sha256", checksum) != checksum:
            raise ValueError("Vector archive checksum mismatch")
        handle.seek(0)
        archive = torch.load(handle, map_location="cpu", weights_only=True)
    ids = archive["passage_ids"]
    if len(ids) != len(set(ids)) or len(ids) != len(archive["documents"]):
        raise ValueError("Invalid archive row count or duplicate passage IDs")
    return archive, checksum


def _materialize(snapshot, archive):
    rows = snapshot["vector_rows"]
    if any(type(i) is not int or not 0 <= i < len(archive["passage_ids"]) for i in rows):
        raise ValueError("Invalid vector row")
    if [archive["passage_ids"][i] for i in rows] != [p["id"] for p in snapshot["passages"]]:
        raise ValueError("Index passages differ from vector rows")
    return ExactIndex(archive["documents"][rows], snapshot["passages"])


def load_index(store, index_version):
    snapshot = store.get(index_version)
    archive, _ = _archive(store, snapshot)
    return _materialize(snapshot, archive)


def partial_rebuild_index(store, index_version, doc_id, *, catalog_id="catalog", run_id=None):
    parent = store.get(index_version)
    archive, checksum = _archive(store, parent)
    _materialize(parent, archive)
    positions = {pid: i for i, pid in enumerate(archive["passage_ids"])}
    replacement = [p for p in store.get(catalog_id)["passages"] if p["doc_id"] == doc_id]
    if not replacement or any(p["id"] not in positions for p in replacement):
        raise ValueError("Missing document passages or encoded replacement rows")
    retained = [(p, row) for p, row in zip(parent["passages"], parent["vector_rows"], strict=True)
                if p["doc_id"] != doc_id]
    rows = retained + [(p, positions[p["id"]]) for p in replacement]
    version = "index-" + uuid.uuid4().hex
    snapshot = {**parent, "name": version, "index_version": version, "catalog_id": catalog_id,
                "doc_id": doc_id, "parent_index_version": index_version, "rollback_index_version": index_version,
                "passages": [p for p, _ in rows], "vector_rows": [i for _, i in rows],
                "vectors_sha256": checksum}
    _materialize(snapshot, archive)
    store.put(version, "index", snapshot, index_version)
    action = {"action": "partial_rebuild_index", "doc_id": doc_id, "index_version": version,
              "parent_index_version": index_version, "rollback_index_version": index_version,
              "repair_id": "repair-" + version}
    store.put(action["repair_id"], "repair", action, run_id)
    return action


def rollback_index(store, index_version, *, run_id=None):
    snapshot = store.get(index_version)
    previous = snapshot["rollback_index_version"]
    load_index(store, previous)
    action = {"action": "rollback_index", "doc_id": snapshot["doc_id"], "from_index": index_version,
              "index_version": previous, "rollback_index_version": index_version,
              "rollback_id": "rollback-" + uuid.uuid4().hex}
    store.put(action["rollback_id"], "rollback", action, run_id or "repair-" + index_version)
    return action
