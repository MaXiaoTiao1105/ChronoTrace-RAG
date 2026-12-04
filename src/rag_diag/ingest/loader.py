"""Prepare a small document-grouped sample without changing the raw corpus."""

import hashlib
import json
import random
import re
from pathlib import Path

import pyarrow.parquet as pq


def prepare(raw: Path, output: Path, count: int, seed: int) -> dict:
    if count < 1:
        raise ValueError("count must be positive")
    manifest = json.loads(raw.with_name("manifest.json").read_text())
    checksum = hashlib.sha256(raw.read_bytes()).hexdigest()
    if checksum != manifest["sha256"]:
        raise ValueError("Raw dataset checksum does not match manifest")
    rows = pq.read_table(raw).to_pylist()
    random.Random(seed).shuffle(rows)
    # A documented example with two short, independently checkable facts.
    rows.sort(key=lambda row: row["document"]["id"] != "10056215")
    passages, questions, references, seen = [], [], {}, set()
    for row in rows:
        doc = row["document"]
        if doc["id"] in seen:
            continue
        history = sorted(row["outdated_infos"], key=lambda x: x["last_modified_time"])
        if not history:
            continue
        old = history[0]
        new_date = row["last_modified_time"].date().isoformat()
        if (str(old["answer"]).strip() == str(row["answer"]).strip()
                or old["last_modified_time"] >= new_date):
            continue
        # Keep short, explicit facts for the first end-to-end run.
        if max(len(str(old["answer"])), len(str(row["answer"]))) > 60:
            continue
        if any(str(v["answer"]).casefold() not in v["evidence"].casefold()
               for v in (old, row)):
            continue
        seen.add(doc["id"])
        ids = []
        for version, date in ((old, old["last_modified_time"]), (row, new_date)):
            pid = f'{doc["id"]}@{date}'
            ids.append(pid)
            passages.append({"id": pid, "doc_id": doc["id"], "title": doc["title"],
                             "snapshot_date": date, "text": version["evidence"],
                             "source": f'https://en.wikipedia.org/?curid={doc["id"]}'})
        qid = f'{doc["id"]}-changed'
        questions.append({"id": qid, "doc_id": doc["id"], "text": row["question"],
                          "as_of": new_date})
        references[qid] = {"answer": row["answer"], "old_answer": old["answer"],
                           "support": ids[1], "old_support": ids[0]}
        if doc["id"] == "10056215" and all(
                "single-elimination" in v["evidence"].casefold() for v in (old, row)):
            stable_id = f'{doc["id"]}-stable'
            questions.append({"id": stable_id, "doc_id": doc["id"],
                              "text": "What format does the SEC men's basketball tournament use?",
                              "as_of": new_date})
            references[stable_id] = {"answer": "single-elimination", "old_answer": "single-elimination",
                                     "support": ids[1], "old_support": ids[0],
                                     "derived_control": True}
        if len(seen) == count:
            break
    if len(seen) != count:
        raise ValueError("Not enough eligible document groups")
    output.mkdir(parents=True, exist_ok=True)
    sample = {"dataset": manifest, "seed": seed, "passages": passages,
              "questions": questions,
              "date_policy": "latest observed snapshot at or before question date"}
    (output / "sample.json").write_text(json.dumps(sample, indent=2) + "\n")
    # Gold answers stay separate from the operational evidence read by diagnosis.
    (output / "references.json").write_text(json.dumps(references, indent=2) + "\n")
    return {"documents": count, "questions": len(questions), "passages": len(passages)}


def prepare_benchmark(raw: Path, output: Path, count: int = 200,
                      stable_count: int = 40, seed: int = 42,
                      excluded_doc_ids: list[str] | None = None,
                      embedding_model: str | None = None) -> dict:
    """Freeze disjoint document groups and keep holdout content in separate files.

    This short-answer subset requires literal support in both snapshots. These
    checks establish extractive support, not independent factual correctness.
    """
    if count < 10 or not 5 <= stable_count <= count - 5:
        raise ValueError("Require at least five stable and five changed groups")
    if output.exists():
        raise FileExistsError("Use a new benchmark directory; frozen splits are never overwritten")
    if embedding_model is None:
        raise ValueError("An embedding tokenizer is required for benchmark length checks")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(embedding_model, local_files_only=True)
    manifest = json.loads(raw.with_name("manifest.json").read_text())
    if hashlib.sha256(raw.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("Raw dataset checksum does not match manifest")
    rows = pq.read_table(raw).to_pylist()
    rng = random.Random(seed)
    rng.shuffle(rows)
    pools = {"changed": [], "stable": []}
    targets = {"changed": count - stable_count, "stable": stable_count}
    seen = set(excluded_doc_ids or [])
    for row in rows:
        doc = row["document"]
        if doc["id"] in seen or not row["question"].strip():
            continue
        new_date = row["last_modified_time"].date().isoformat()
        history = sorted(row["outdated_infos"], key=lambda v: v["last_modified_time"])
        for old in history:
            if old["last_modified_time"] >= new_date:
                continue
            versions = (old, row)
            answers = [str(v["answer"]).strip() for v in versions]
            if any(not a or len(a) > 60 or a.casefold() in {"unknown", "n/a", "none"}
                   for a in answers):
                continue
            if any(a.casefold() not in v["evidence"].casefold()
                   for a, v in zip(answers, versions)):
                continue
            # Retain the small, explicit evidence setting, without encoder truncation.
            if any(not v["evidence"].strip() or len(v["evidence"]) > 1200 for v in versions):
                continue
            texts = [v["evidence"] for v in versions] + [
                "Represent this sentence for searching relevant passages: " + row["question"]]
            if any(len(ids) > 512 for ids in tokenizer(texts, truncation=False)["input_ids"]):
                continue
            kind = "stable" if answers[0].casefold() == answers[1].casefold() else "changed"
            if kind == "stable" and old["evidence"] != row["evidence"]:
                continue
            if kind == "changed":
                # Exclude obvious reformulations such as duration -> start date.
                skeletons = [re.sub(r"\d+", "#", a.casefold()) for a in answers]
                if skeletons[0] != skeletons[1] or not all(re.search(r"\d", a) for a in answers):
                    continue
                # A numeric change alone must explain the evidence difference.
                if re.sub(r"\d+", "#", old["evidence"]) != re.sub(r"\d+", "#", row["evidence"]):
                    continue
            if len(pools[kind]) == targets[kind]:
                continue
            pools[kind].append((row, old, new_date))
            seen.add(doc["id"])
            break
        if all(len(pools[k]) == targets[k] for k in pools):
            break
    if any(len(pools[k]) != targets[k] for k in pools):
        raise ValueError("Not enough eligible document groups")
    artifacts = {}
    summary = {}
    for split in ("development", "holdout"):
        passages, questions, references = [], [], {}
        counts = {}
        for kind, selected in pools.items():
            boundary = int(len(selected) * 0.8)
            subset = selected[:boundary] if split == "development" else selected[boundary:]
            counts[kind] = len(subset)
            for row, old, new_date in subset:
                doc = row["document"]
                ids = []
                for version, date in ((old, old["last_modified_time"]), (row, new_date)):
                    pid = f'{doc["id"]}@{date}'
                    ids.append(pid)
                    passages.append({"id": pid, "doc_id": doc["id"], "title": doc["title"],
                                     "snapshot_date": date, "text": version["evidence"],
                                     "source": f'https://en.wikipedia.org/?curid={doc["id"]}'})
                qid = f'{doc["id"]}-qa'
                questions.append({"id": qid, "doc_id": doc["id"], "text": row["question"],
                                  "as_of": new_date})
                references[qid] = {"answer": row["answer"], "old_answer": old["answer"],
                                   "support": ids[1], "old_support": ids[0], "kind": kind}
        random.Random(seed).shuffle(questions)
        # Labels and gold answers never enter operational samples.
        sample = {"dataset": manifest, "seed": seed, "split": split,
                  "passages": passages, "questions": questions,
                  "date_policy": "latest observed snapshot at or before question date"}
        artifacts[f"{split}/sample.json"] = sample
        artifacts[f"{split}/references.json"] = references
        summary[split] = {"documents": len(questions), "questions": len(questions),
                          "passages": len(passages), **counts}
    encoded = {name: json.dumps(value, indent=2) + "\n" for name, value in artifacts.items()}
    frozen = {"policy": "document_grouped_stratified_80_20_v1", "seed": seed,
              "excluded_doc_ids": sorted(excluded_doc_ids or []),
              "embedding_tokenizer_sha256": hashlib.sha256(
                  (Path(embedding_model) / "tokenizer.json").read_bytes()).hexdigest(),
              "dataset": manifest, "counts": summary,
              "files": {name: hashlib.sha256(text.encode()).hexdigest()
                        for name, text in encoded.items()},
              "documents": {split: sorted({p["doc_id"] for p in artifacts[f"{split}/sample.json"]["passages"]})
                            for split in summary}}
    output.mkdir(parents=True, exist_ok=False)
    for name, text in encoded.items():
        path = output / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
    (output / "split.json").write_text(json.dumps(frozen, indent=2) + "\n")
    return summary
