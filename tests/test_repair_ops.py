import hashlib
import json

import pytest

torch = pytest.importorskip("torch")

from rag_diag.faults.replay import replay_case
from rag_diag.generation.client import build_messages
from rag_diag.generation.prompts import PROMPT_VERSION, STALE_BIAS, instruction_for
from rag_diag.repair.index_ops import load_index, partial_rebuild_index, rollback_index
from rag_diag.repair.prompt import rollback_prompt
from test_operations import CURRENT, NEW, OLD, OTHER, RUN, db


def vectors(path):
    torch.save({"passage_ids": ["a", "b", "c"], "documents": torch.tensor([[1., 0.], [2., 0.], [0., 1.]]),
                "question_ids": ["q", "stable"], "queries": torch.eye(2)}, path / "vectors.pt")


@pytest.mark.parametrize("use_file_digest", [True, False])
def test_rebuild_and_restore(db, tmp_path, monkeypatch, use_file_digest):
    if not use_file_digest:
        monkeypatch.delattr(hashlib, "file_digest", raising=False)
    vectors(tmp_path)
    before = load_index(db, "old")
    action = partial_rebuild_index(db, "old", "d", run_id="r")
    version = action["index_version"]
    assert db.get(version)["vectors_sha256"] == hashlib.sha256((tmp_path / "vectors.pt").read_bytes()).hexdigest()
    assert db.get(version)["parent_index_version"] == action["rollback_index_version"] == "old"
    after = load_index(db, version)
    assert torch.equal(before.vectors[1], after.vectors[2])
    assert after.passages == [OLD, NEW, OTHER]
    assert after.search(torch.tensor([[1., 0.]]), [None], 1, device="cpu").candidates[0][0]["id"] == "b"
    rollback = rollback_index(db, version)
    assert db.get(rollback["rollback_id"])["index_version"] == "old"
    assert torch.equal(before.vectors, load_index(db, "old").vectors)
    with pytest.raises(ValueError):
        partial_rebuild_index(db, "old", "absent")
    (tmp_path / "vectors.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        load_index(db, version)


def test_prompt_rollback(db):
    with pytest.raises(ValueError):
        instruction_for("missing")
    with pytest.raises(ValueError):
        instruction_for(STALE_BIAS)
    db.put("biased", "run", {**CURRENT, "prompt_version": STALE_BIAS})
    result = rollback_prompt(db, "biased")
    assert db.get(result["rollback_id"])["prompt_version"] == PROMPT_VERSION
    assert db.get("biased")["prompt_version"] == STALE_BIAS
    with pytest.raises(ValueError):
        rollback_prompt(db, "r")


class FakeGenerator:
    def answer(self, question, context, mode, prompt_version=PROMPT_VERSION, previous=None):
        messages, mapping = build_messages(question, context, mode, prompt_version=prompt_version,
                                           previous=previous)
        label = next(iter(mapping))
        value = "10" if "Earlier archive entry" in messages[0]["content"] or label != "b" else "20"
        return {"answer": f"{value} [{label}]", "prompt_version": prompt_version, "messages": messages,
                "citation_map": mapping, "citations": [label], "cited_passage_ids": [label]}

    def generate_messages(self, messages, context):
        return {"answer": "20 [b]"}


@pytest.mark.parametrize("mode", ["simulated", "prompt-regression"])
def test_replay_both_modes(db, tmp_path, mode):
    vectors(tmp_path)
    sample = tmp_path / "sample.json"
    questions = [RUN["question"], {**RUN["question"], "id": "stable", "doc_id": "other"}]
    sample.write_text(json.dumps({"passages": [OLD, NEW, OTHER], "questions": questions, "dataset": "test"}))
    (tmp_path / "manifest.json").write_text(json.dumps({"git_commit": "test", "k": 3, "embedding_model": "test",
        "sample_sha256": hashlib.sha256(sample.read_bytes()).hexdigest()}))
    case = {"sample": str(sample), "source": str(tmp_path), "question_id": "q", "support_id": "b",
            "control_id": "stable"}
    stages, _ = replay_case(db, FakeGenerator(), case, generation_fault_mode=mode, device="cpu")
    run = db.get(stages["generation_fault"]["run_id"])
    assert run["answer"] == "10 [b]"
    if mode == "simulated":
        assert run["injection_mode"] == "simulated_output_replacement"
        assert run["actual_model_answer"] == "20 [b]"
    else:
        assert run["prompt_version"] == STALE_BIAS
        assert run["actual_model_answer"] == run["answer"]
        assert db.get(stages["generation_replay"]["run_id"])["prompt_version"] == PROMPT_VERSION
    assert stages["generation_replay"]["answer"] == "20 [b]"
    assert stages["index_fix_index_fault"]["index_version"] != stages["normal"]["index_version"]
    assert stages["rollback"]["index_version"] == stages["index_fault"]["index_version"]
