"""
MongoDB Shared State Manager for the Hierarchical Multi-Agent HR Automation Pipeline.
Supports:
- Live MongoDB Atlas / local MongoDB server via `pymongo` (`MONGODB_URI` from `.env` or UI)
- Thread-safe JSON-backed Local Document Store (`data/mongodb_shared_state.json`) fallback
- Full Session Persistence (`pipeline_runs` collection) for instant reload & incremental CV runs
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Tuple

from src.config import get_settings
from src.logger import get_logger

try:
    from pymongo import MongoClient
    PYMONGO_AVAILABLE = True
except ImportError:
    PYMONGO_AVAILABLE = False

logger = get_logger("MongoDB")


def _strip_mongo_id(doc: Dict[str, Any]) -> Dict[str, Any]:
    cleaned = dict(doc)
    cleaned.pop("_id", None)
    return cleaned


class SharedMongoState:
    """
    Thread-safe shared state store across Manager, JD_Analyzer, 3x Parallel CV_Screeners,
    Interviewer, Quality_Judge, and Ranker agents.
    """

    DEFAULT_COLLECTIONS = (
        "pipeline_runs",
        "jd_analyses",
        "cv_screenings",
        "interviews",
        "rankings",
        "agent_logs",
    )

    def __init__(
        self,
        db_path: Optional[Path] = None,
        mongo_uri: Optional[str] = None,
        db_name: Optional[str] = None,
        auto_flush: bool = True,
    ) -> None:
        settings = get_settings()
        self._lock = threading.Lock()
        base_dir = Path(__file__).resolve().parents[2] / "data"
        self.db_path = db_path or (base_dir / "mongodb_shared_state.json")
        self.mongo_uri = (mongo_uri if mongo_uri is not None else settings.mongodb_uri).strip()
        self.db_name = (db_name or settings.mongodb_db_name or "hr_automation_crewai").strip()
        self.auto_flush = auto_flush

        self.using_live_mongo = False
        self.connection_error: Optional[str] = None
        self._mongo_client = None
        self._mongo_db = None

        self._collections: Dict[str, List[Dict[str, Any]]] = {
            name: [] for name in self.DEFAULT_COLLECTIONS
        }
        self._load_local_state()
        self._connect_mongo()

    def _connect_mongo(self) -> None:
        if not self.mongo_uri:
            self.using_live_mongo = False
            self.connection_error = None
            logger.info("MONGODB_URI is empty -> using local JSON document store (%s).", self.db_path.name)
            return
        if not PYMONGO_AVAILABLE:
            self.using_live_mongo = False
            self.connection_error = "Chưa cài thư viện pymongo."
            logger.warning("pymongo is not installed -> falling back to local JSON.")
            return

        try:
            client = MongoClient(self.mongo_uri, serverSelectionTimeoutMS=4000)
            client.admin.command("ping")
            self._mongo_client = client
            self._mongo_db = client[self.db_name]
            self.using_live_mongo = True
            self.connection_error = None
            logger.info("Connected to live MongoDB Atlas (db=%s).", self.db_name)
            self._sync_runs_from_live_mongo()
        except Exception as exc:
            self.using_live_mongo = False
            self.connection_error = f"Không kết nối được MongoDB Atlas: {exc}"
            logger.exception("MongoDB Atlas connection failed -> falling back to local JSON: %s", exc)

    def _sync_runs_from_live_mongo(self) -> None:
        """Pulls persisted `pipeline_runs` from MongoDB Atlas into local cache if present."""
        if not self.using_live_mongo or self._mongo_db is None:
            return
        try:
            remote_runs = [
                _strip_mongo_id(doc)
                for doc in self._mongo_db["pipeline_runs"].find({}).sort("updated_at", -1).limit(30)
            ]
            if not remote_runs:
                return
            local_by_id = {
                r.get("run_id"): r
                for r in self._collections.get("pipeline_runs", [])
                if r.get("run_id")
            }
            for r in remote_runs:
                rid = r.get("run_id")
                if not rid:
                    continue
                if rid not in local_by_id or str(r.get("updated_at", "")) >= str(
                    local_by_id[rid].get("updated_at", "")
                ):
                    local_by_id[rid] = r
            merged = sorted(
                local_by_id.values(),
                key=lambda x: str(x.get("updated_at") or x.get("created_at") or ""),
                reverse=True,
            )
            self._collections["pipeline_runs"] = merged
            if self.auto_flush:
                self._persist_local_state()
        except Exception as exc:
            logger.warning("Failed to sync pipeline_runs from MongoDB Atlas: %s", exc)

    def _load_local_state(self) -> None:
        if self.db_path.exists():
            try:
                data = json.loads(self.db_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    for k, v in data.items():
                        if isinstance(v, list):
                            self._collections[k] = v
            except Exception as exc:
                logger.exception("Failed reading local JSON state %s: %s", self.db_path, exc)

    def _persist_local_state(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path.write_text(
            json.dumps(self._collections, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def flush(self) -> None:
        with self._lock:
            self._persist_local_state()

    def reset_run(self, jd_id: Optional[str] = None, preserve_saved_runs: bool = True) -> None:
        with self._lock:
            for k in list(self._collections.keys()):
                if preserve_saved_runs and k == "pipeline_runs":
                    continue
                if jd_id is None:
                    self._collections[k] = []
                else:
                    self._collections[k] = [
                        doc for doc in self._collections[k] if doc.get("jd_id") != jd_id
                    ]
            if self.auto_flush:
                self._persist_local_state()

    def insert_document(self, collection: str, document: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            doc_copy = _strip_mongo_id(document)
            doc_copy.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
            if collection not in self._collections:
                self._collections[collection] = []
            self._collections[collection].append(doc_copy)
            if self.auto_flush:
                self._persist_local_state()

            if self.using_live_mongo and self._mongo_db is not None:
                try:
                    self._mongo_db[collection].insert_one(dict(doc_copy))
                except Exception as exc:
                    logger.warning("MongoDB insert_one failed (%s): %s", collection, exc)
            return doc_copy

    def save_pipeline_run(self, run_snapshot: Dict[str, Any]) -> Dict[str, Any]:
        """Upserts a complete pipeline run snapshot by `run_id` into local JSON & MongoDB Atlas."""
        with self._lock:
            now_iso = datetime.now(timezone.utc).isoformat()
            doc = _strip_mongo_id(run_snapshot)
            run_id = doc.get("run_id") or f"RUN-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
            doc["run_id"] = run_id
            doc.setdefault("created_at", now_iso)
            doc["updated_at"] = now_iso

            runs = self._collections.setdefault("pipeline_runs", [])
            replaced = False
            for idx, existing in enumerate(runs):
                if existing.get("run_id") == run_id:
                    runs[idx] = doc
                    replaced = True
                    break
            if not replaced:
                runs.insert(0, doc)

            runs.sort(
                key=lambda x: str(x.get("updated_at") or x.get("created_at") or ""),
                reverse=True,
            )
            if self.auto_flush:
                self._persist_local_state()

            if self.using_live_mongo and self._mongo_db is not None:
                try:
                    self._mongo_db["pipeline_runs"].replace_one(
                        {"run_id": run_id},
                        dict(doc),
                        upsert=True,
                    )
                except Exception as exc:
                    logger.warning("MongoDB replace_one failed for run %s: %s", run_id, exc)
            logger.info(
                "Saved pipeline run `%s` (%d CVs) -> %s",
                run_id,
                len(doc.get("candidate_pool", [])),
                "MongoDB Atlas + JSON" if self.using_live_mongo else "Local JSON",
            )
            return doc

    def list_pipeline_runs(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock:
            runs = list(self._collections.get("pipeline_runs", []))
            runs.sort(
                key=lambda x: str(x.get("updated_at") or x.get("created_at") or ""),
                reverse=True,
            )
            return [_strip_mongo_id(r) for r in runs[:limit]]

    def get_pipeline_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            for r in self._collections.get("pipeline_runs", []):
                if r.get("run_id") == run_id:
                    return _strip_mongo_id(r)
        if self.using_live_mongo and self._mongo_db is not None:
            try:
                found = self._mongo_db["pipeline_runs"].find_one({"run_id": run_id})
                if found:
                    return _strip_mongo_id(found)
            except Exception as exc:
                logger.warning("MongoDB find_one failed for run %s: %s", run_id, exc)
        return None

    def delete_pipeline_run(self, run_id: str) -> bool:
        with self._lock:
            before = len(self._collections.get("pipeline_runs", []))
            self._collections["pipeline_runs"] = [
                r for r in self._collections.get("pipeline_runs", []) if r.get("run_id") != run_id
            ]
            removed = len(self._collections["pipeline_runs"]) < before
            if removed and self.auto_flush:
                self._persist_local_state()
            if self.using_live_mongo and self._mongo_db is not None:
                try:
                    self._mongo_db["pipeline_runs"].delete_one({"run_id": run_id})
                except Exception as exc:
                    logger.warning("MongoDB delete_one failed for run %s: %s", run_id, exc)
            return removed

    def find_documents(
        self, collection: str, filter_query: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        with self._lock:
            docs = self._collections.get(collection, [])
            if not filter_query:
                return [_strip_mongo_id(d) for d in docs]
            matched = []
            for doc in docs:
                if all(doc.get(k) == v for k, v in filter_query.items()):
                    matched.append(_strip_mongo_id(doc))
            return matched

    def log_agent_event(
        self,
        jd_id: str,
        agent_name: str,
        role: str,
        action: str,
        details: Dict[str, Any],
        worker_id: str = "main",
    ) -> None:
        self.insert_document(
            "agent_logs",
            {
                "jd_id": jd_id,
                "agent_name": agent_name,
                "role": role,
                "worker_id": worker_id,
                "action": action,
                "details": details,
            },
        )

    def test_connection(self) -> Tuple[bool, str]:
        if self.using_live_mongo and self._mongo_client is not None:
            try:
                self._mongo_client.admin.command("ping")
                return True, f"Đã kết nối MongoDB Atlas (DB: `{self.db_name}`)"
            except Exception as exc:
                self.using_live_mongo = False
                self.connection_error = str(exc)
                logger.exception("MongoDB ping failed: %s", exc)
                return False, f"Mất kết nối MongoDB Atlas: {exc}"
        if not self.mongo_uri:
            return True, f"JSON Local Document Store đang hoạt động (`{self.db_path.name}`)"
        return False, self.connection_error or "Đang chạy chế độ JSON local fallback."

    def get_summary_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "backend_mode": f"MongoDB Atlas ({self.db_name})"
                if self.using_live_mongo
                else "JSON Local Store",
                "using_live_mongo": self.using_live_mongo,
                "connection_error": self.connection_error,
                "storage_file": str(self.db_path),
                "collection_counts": {k: len(v) for k, v in self._collections.items()},
            }
