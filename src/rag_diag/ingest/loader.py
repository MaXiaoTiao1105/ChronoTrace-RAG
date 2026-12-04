"""Prepare a small document-grouped sample without changing the raw corpus."""

import hashlib
import json
import random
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
