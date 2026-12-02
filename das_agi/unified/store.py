"""Layer 7: Immutable Evidence Ledger and Human-Gated Controlled Knowledge Store."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .contracts import EvidenceLevel, EvidenceRecord, KnowledgeProposal


class EvidenceStore:
    """Append-only JSONL ledger of all executed tasks, metrics, verifications, and counterexamples."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: EvidenceRecord) -> EvidenceRecord:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        return record

    def load_all(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        rows: List[Dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    def get(self, run_id: str) -> Optional[Dict[str, Any]]:
        for row in self.load_all():
            if row.get("run_id") == run_id:
                return row
        return None

    def query(
        self,
        *,
        task_id: Optional[str] = None,
        module: Optional[str] = None,
        dataset_hash: Optional[str] = None,
        verification_status: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        out = []
        for row in self.load_all():
            if task_id is not None and row.get("task_id") != task_id:
                continue
            if module is not None and row.get("module") != module:
                continue
            if dataset_hash is not None and row.get("dataset_hash") != dataset_hash:
                continue
            if verification_status is not None and row.get("verification_status") != verification_status:
                continue
            out.append(row)
        return out

    def counterexamples(self) -> List[Dict[str, Any]]:
        return [r for r in self.load_all() if r.get("counterexample") is not None]


class ControlledKnowledgeBase:
    """Human-approved knowledge repository backed by mandatory EvidenceStore references.

    Enforces Strategic Master Plan §2.2 Layer 7 & §5.1:
      - No knowledge entry may be proposed without existing EvidenceRecord run_ids.
      - Pure L0 conjectures cannot be promoted into verified knowledge.
      - Every proposal stays PENDING_APPROVAL until an explicit human approve()/reject() call.
    """

    def __init__(self, path: Path, evidence_store: EvidenceStore) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.evidence_store = evidence_store

    def _load(self) -> Dict[str, Dict[str, Any]]:
        if not self.path.exists():
            return {}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self, data: Dict[str, Dict[str, Any]]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def propose(
        self,
        *,
        claim: str,
        scope: str,
        evidence_level: EvidenceLevel | str,
        evidence_run_ids: List[str],
        limitations: Optional[List[str]] = None,
    ) -> KnowledgeProposal:
        lvl = evidence_level.value if isinstance(evidence_level, EvidenceLevel) else str(evidence_level)
        if lvl == EvidenceLevel.L0.value:
            raise ValueError("Cannot promote an L0 conjecture to controlled knowledge without experimental or formal evidence")
        if lvl not in {e.value for e in EvidenceLevel}:
            raise ValueError(f"Unknown evidence_level={lvl!r}")
        if not evidence_run_ids:
            raise ValueError("Knowledge proposal requires at least one EvidenceRecord run_id")

        missing = [rid for rid in evidence_run_ids if self.evidence_store.get(rid) is None]
        if missing:
            raise ValueError(f"Referenced evidence_run_ids not found in EvidenceStore: {missing}")

        entry = KnowledgeProposal(
            entry_id=f"kb_{uuid.uuid4().hex[:10]}",
            created_utc=datetime.now(timezone.utc).isoformat(),
            claim=claim,
            scope=scope,
            evidence_level=lvl,
            evidence_run_ids=list(evidence_run_ids),
            status="PENDING_APPROVAL",
            limitations=list(limitations or []),
        )
        data = self._load()
        data[entry.entry_id] = entry.to_dict()
        self._save(data)
        return entry

    def approve(self, entry_id: str, reviewer: str, note: str = "") -> Dict[str, Any]:
        if not reviewer or not reviewer.strip():
            raise ValueError("Human reviewer identifier is required to approve knowledge updates")
        data = self._load()
        if entry_id not in data:
            raise KeyError(f"Unknown knowledge entry_id={entry_id!r}")
        entry = data[entry_id]
        entry["status"] = "APPROVED"
        entry["reviewer"] = reviewer.strip()
        entry["reviewed_utc"] = datetime.now(timezone.utc).isoformat()
        entry["review_note"] = note
        self._save(data)
        return entry

    def reject(self, entry_id: str, reviewer: str, note: str = "", falsified: bool = False) -> Dict[str, Any]:
        if not reviewer or not reviewer.strip():
            raise ValueError("Human reviewer identifier is required to reject knowledge updates")
        data = self._load()
        if entry_id not in data:
            raise KeyError(f"Unknown knowledge entry_id={entry_id!r}")
        entry = data[entry_id]
        entry["status"] = "FALSIFIED" if falsified else "REJECTED"
        entry["reviewer"] = reviewer.strip()
        entry["reviewed_utc"] = datetime.now(timezone.utc).isoformat()
        entry["review_note"] = note
        self._save(data)
        return entry

    def list_entries(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        entries = list(self._load().values())
        if status is not None:
            entries = [e for e in entries if e.get("status") == status]
        return entries
