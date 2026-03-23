from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4


STATUS_ACTIVE = "active"
STATUS_INACTIVE = "inactive"

STATUS_PENDING = "pending"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"

MESSAGE_TYPE_REQUIREMENTS_ANSWER = "requirements_answer"
MESSAGE_TYPE_SPECS = "specs"
MESSAGE_TYPE_CODE = "code"
MESSAGE_TYPE_REVIEW_FEEDBACK = "review_feedback"
MESSAGE_TYPE_REVIEW_APPROVED = "review_approved"
MESSAGE_TYPE_FINAL_CODE_DELIVERY = "final_code_delivery"

TASK_STATE_GATHERING_REQUIREMENTS = "gathering_requirements"
TASK_STATE_CODING = "coding"
TASK_STATE_IN_REVIEW = "in_review"
TASK_STATE_REWORK = "rework"
TASK_STATE_APPROVED = "approved"
TASK_STATE_DELIVERED = "delivered"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass(frozen=True)
class AgentType:
    agent_type_id: int
    role_name: str
    created_at: str


@dataclass(frozen=True)
class Agent:
    agent_id: int
    agent_type_id: int
    role_name: str
    display_name: str
    status: str
    created_at: str
    last_heartbeat: str


@dataclass(frozen=True)
class Task:
    task_id: str
    title: str
    created_at: str
    updated_at: str
    state: str


@dataclass(frozen=True)
class Message:
    message_id: int
    task_id: str
    sender_agent_id: int
    sender_role: str
    recipient_agent_id: int
    recipient_role: str
    created_at: str
    read_at: Optional[str]
    status: str
    priority: int
    message_type: str
    content_json: str
    reply_to_message_id: Optional[int]

    @property
    def content(self) -> dict[str, Any]:
        return json.loads(self.content_json)


class MessagingError(Exception):
    pass


class NotFoundError(MessagingError):
    pass


class ValidationError(MessagingError):
    pass


class AgentMessagingDB:
    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        return conn

    def initialize(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS agent_types (
                    agent_type_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role_name TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agents (
                    agent_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_type_id INTEGER NOT NULL,
                    display_name TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    last_heartbeat TEXT NOT NULL,
                    FOREIGN KEY (agent_type_id) REFERENCES agent_types(agent_type_id)
                );

                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    state TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS task_chat_messages (
                    chat_message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    speaker TEXT NOT NULL,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (task_id) REFERENCES tasks(task_id)
                );

                CREATE TABLE IF NOT EXISTS messages (
                    message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    sender_agent_id INTEGER NOT NULL,
                    sender_role TEXT NOT NULL,
                    recipient_agent_id INTEGER NOT NULL,
                    recipient_role TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    read_at TEXT,
                    status TEXT NOT NULL,
                    priority INTEGER NOT NULL DEFAULT 100,
                    message_type TEXT NOT NULL,
                    content_json TEXT NOT NULL,
                    reply_to_message_id INTEGER,
                    FOREIGN KEY (task_id) REFERENCES tasks(task_id),
                    FOREIGN KEY (sender_agent_id) REFERENCES agents(agent_id),
                    FOREIGN KEY (recipient_agent_id) REFERENCES agents(agent_id),
                    FOREIGN KEY (reply_to_message_id) REFERENCES messages(message_id)
                );

                CREATE TABLE IF NOT EXISTS message_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    event_at TEXT NOT NULL,
                    agent_id INTEGER,
                    details_json TEXT,
                    FOREIGN KEY (message_id) REFERENCES messages(message_id),
                    FOREIGN KEY (agent_id) REFERENCES agents(agent_id)
                );

                CREATE INDEX IF NOT EXISTS idx_agents_type_id
                    ON agents(agent_type_id);

                CREATE INDEX IF NOT EXISTS idx_tasks_updated_at
                    ON tasks(updated_at);

                CREATE INDEX IF NOT EXISTS idx_task_chat_messages_task_id
                    ON task_chat_messages(task_id, chat_message_id);

                CREATE INDEX IF NOT EXISTS idx_messages_task_id
                    ON messages(task_id, message_id);

                CREATE INDEX IF NOT EXISTS idx_messages_recipient_status_fifo
                    ON messages(recipient_agent_id, status, message_id);

                CREATE INDEX IF NOT EXISTS idx_messages_type
                    ON messages(message_type);

                CREATE INDEX IF NOT EXISTS idx_message_events_message_id
                    ON message_events(message_id);
                """
            )

    # ------------------------------------------------------------------
    # Agent types / agents
    # ------------------------------------------------------------------
    def register_agent_type(self, role_name: str) -> AgentType:
        role_name = role_name.strip()
        if not role_name:
            raise ValidationError("role_name cannot be empty")

        created_at = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO agent_types(role_name, created_at)
                VALUES (?, ?)
                """,
                (role_name, created_at),
            )
            if cur.rowcount == 0:
                row = conn.execute(
                    "SELECT * FROM agent_types WHERE role_name = ?",
                    (role_name,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM agent_types WHERE agent_type_id = last_insert_rowid()"
                ).fetchone()
            return self._row_to_agent_type(row)

    def register_agent(self, role_name: str, status: str = STATUS_ACTIVE) -> Agent:
        agent_type = self.register_agent_type(role_name)
        now = utc_now_iso()

        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO agents(agent_type_id, display_name, status, created_at, last_heartbeat)
                VALUES (?, ?, ?, ?, ?)
                """,
                (agent_type.agent_type_id, "", status, now, now),
            )
            agent_id = cur.lastrowid
            display_name = f"{role_name}#{agent_id}"
            conn.execute(
                "UPDATE agents SET display_name = ? WHERE agent_id = ?",
                (display_name, agent_id),
            )
            row = conn.execute(
                """
                SELECT a.agent_id, a.agent_type_id, t.role_name, a.display_name,
                       a.status, a.created_at, a.last_heartbeat
                FROM agents a
                JOIN agent_types t ON t.agent_type_id = a.agent_type_id
                WHERE a.agent_id = ?
                """,
                (agent_id,),
            ).fetchone()
            return self._row_to_agent(row)

    def find_agents_by_role(self, role_name: str) -> list[Agent]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT a.agent_id, a.agent_type_id, t.role_name, a.display_name,
                       a.status, a.created_at, a.last_heartbeat
                FROM agents a
                JOIN agent_types t ON t.agent_type_id = a.agent_type_id
                WHERE t.role_name = ?
                ORDER BY a.agent_id ASC
                """,
                (role_name,),
            ).fetchall()
            return [self._row_to_agent(r) for r in rows]

    def get_or_create_default_agents(self) -> dict[str, Agent]:
        result: dict[str, Agent] = {}
        for role_name in ["Product Manager", "Coder", "Code Reviewer"]:
            existing = self.find_agents_by_role(role_name)
            result[role_name] = existing[0] if existing else self.register_agent(role_name)
        return result

    def get_agent(self, agent_id: int) -> Agent:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT a.agent_id, a.agent_type_id, t.role_name, a.display_name,
                       a.status, a.created_at, a.last_heartbeat
                FROM agents a
                JOIN agent_types t ON t.agent_type_id = a.agent_type_id
                WHERE a.agent_id = ?
                """,
                (agent_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Unknown agent_id: {agent_id}")
            return self._row_to_agent(row)

    def heartbeat(self, agent_id: int) -> None:
        with self.connect() as conn:
            cur = conn.execute(
                "UPDATE agents SET last_heartbeat = ? WHERE agent_id = ?",
                (utc_now_iso(), agent_id),
            )
            if cur.rowcount == 0:
                raise NotFoundError(f"Unknown agent_id: {agent_id}")

    # ------------------------------------------------------------------
    # Tasks
    # ------------------------------------------------------------------
    def create_task(self, title: str, task_id: Optional[str] = None) -> Task:
        title = title.strip()
        if not title:
            raise ValidationError("title cannot be empty")

        task_id = task_id or str(uuid4())
        now = utc_now_iso()

        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO tasks(task_id, title, created_at, updated_at, state)
                VALUES (?, ?, ?, ?, ?)
                """,
                (task_id, title, now, now, TASK_STATE_GATHERING_REQUIREMENTS),
            )
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            return self._row_to_task(row)

    def create_user_request(self, user_request: str, title: Optional[str] = None) -> Task:
        cleaned = user_request.strip()
        if not cleaned:
            raise ValidationError("user_request cannot be empty")
        return self.create_task(title=title or self._make_task_title(cleaned))

    def get_task(self, task_id: str) -> Task:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError(f"Unknown task_id: {task_id}")
            return self._row_to_task(row)

    def update_task_state(self, task_id: str, state: str) -> None:
        with self.connect() as conn:
            cur = conn.execute(
                "UPDATE tasks SET state = ?, updated_at = ? WHERE task_id = ?",
                (state, utc_now_iso(), task_id),
            )
            if cur.rowcount == 0:
                raise NotFoundError(f"Unknown task_id: {task_id}")

    # ------------------------------------------------------------------
    # User/PM chat
    # ------------------------------------------------------------------
    def add_chat_message(self, task_id: str, speaker: str, text: str) -> None:
        if speaker not in {"user", "product_manager"}:
            raise ValidationError("speaker must be 'user' or 'product_manager'")
        text = text.strip()
        if not text:
            raise ValidationError("text cannot be empty")

        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO task_chat_messages(task_id, speaker, text, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (task_id, speaker, text, utc_now_iso()),
            )
            self._touch_task(conn, task_id)

    def list_chat_messages(self, task_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT chat_message_id, task_id, speaker, text, created_at
                FROM task_chat_messages
                WHERE task_id = ?
                ORDER BY chat_message_id ASC
                """,
                (task_id,),
            ).fetchall()
            return [
                {
                    "chat_message_id": row["chat_message_id"],
                    "task_id": row["task_id"],
                    "speaker": row["speaker"],
                    "text": row["text"],
                    "created_at": row["created_at"],
                }
                for row in rows
            ]

    # ------------------------------------------------------------------
    # Agent messages
    # ------------------------------------------------------------------
    def send_message(
        self,
        task_id: str,
        sender_agent_id: int,
        recipient_agent_id: int,
        message_type: str,
        payload: dict[str, Any],
        meta: Optional[dict[str, Any]] = None,
        reply_to_message_id: Optional[int] = None,
        priority: int = 100,
    ) -> Message:
        if priority != 100:
            raise ValidationError("Phase-1 supports only priority 100")

        self.get_task(task_id)
        sender = self.get_agent(sender_agent_id)
        recipient = self.get_agent(recipient_agent_id)

        envelope = self._build_envelope(
            sender_role=sender.role_name,
            message_type=message_type,
            payload=payload,
            meta=meta or {},
        )
        content_json = json.dumps(envelope, ensure_ascii=False, sort_keys=True)
        created_at = utc_now_iso()

        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages(
                    task_id,
                    sender_agent_id,
                    sender_role,
                    recipient_agent_id,
                    recipient_role,
                    created_at,
                    read_at,
                    status,
                    priority,
                    message_type,
                    content_json,
                    reply_to_message_id
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    sender.agent_id,
                    sender.role_name,
                    recipient.agent_id,
                    recipient.role_name,
                    created_at,
                    STATUS_PENDING,
                    priority,
                    message_type,
                    content_json,
                    reply_to_message_id,
                ),
            )
            message_id = cur.lastrowid

            self._insert_event(
                conn,
                message_id=message_id,
                event_type="sent",
                agent_id=sender.agent_id,
                details={"recipient_agent_id": recipient.agent_id, "task_id": task_id},
            )
            self._touch_task(conn, task_id)

            row = conn.execute(
                "SELECT * FROM messages WHERE message_id = ?",
                (message_id,),
            ).fetchone()
            return self._row_to_message(row)

    def read_next_message(self, recipient_agent_id: int) -> Optional[Message]:
        self.get_agent(recipient_agent_id)

        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT *
                FROM messages
                WHERE recipient_agent_id = ?
                  AND status = ?
                ORDER BY message_id ASC
                LIMIT 1
                """,
                (recipient_agent_id, STATUS_PENDING),
            ).fetchone()

            if row is None:
                return None

            message_id = row["message_id"]
            task_id = row["task_id"]

            conn.execute(
                """
                UPDATE messages
                SET status = ?, read_at = ?
                WHERE message_id = ?
                """,
                (STATUS_COMPLETED, utc_now_iso(), message_id),
            )

            self._insert_event(
                conn,
                message_id=message_id,
                event_type="read_completed",
                agent_id=recipient_agent_id,
                details=None,
            )
            self._touch_task(conn, task_id)

            updated = conn.execute(
                "SELECT * FROM messages WHERE message_id = ?",
                (message_id,),
            ).fetchone()
            return self._row_to_message(updated)

    def list_messages(self, task_id: Optional[str] = None, limit: int = 200) -> list[Message]:
        with self.connect() as conn:
            if task_id:
                rows = conn.execute(
                    """
                    SELECT *
                    FROM messages
                    WHERE task_id = ?
                    ORDER BY message_id ASC
                    LIMIT ?
                    """,
                    (task_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT *
                    FROM messages
                    ORDER BY message_id ASC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            return [self._row_to_message(r) for r in rows]

    def list_message_events(self, message_id: int) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT event_id, message_id, event_type, event_at, agent_id, details_json
                FROM message_events
                WHERE message_id = ?
                ORDER BY event_id ASC
                """,
                (message_id,),
            ).fetchall()

            result: list[dict[str, Any]] = []
            for row in rows:
                result.append(
                    {
                        "event_id": row["event_id"],
                        "message_id": row["message_id"],
                        "event_type": row["event_type"],
                        "event_at": row["event_at"],
                        "agent_id": row["agent_id"],
                        "details": json.loads(row["details_json"]) if row["details_json"] else None,
                    }
                )
            return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _make_task_title(self, text: str) -> str:
        compact = " ".join(text.split())
        return compact[:80] if len(compact) > 80 else compact

    def _touch_task(self, conn: sqlite3.Connection, task_id: str) -> None:
        conn.execute(
            "UPDATE tasks SET updated_at = ? WHERE task_id = ?",
            (utc_now_iso(), task_id),
        )

    def _build_envelope(
        self,
        sender_role: str,
        message_type: str,
        payload: dict[str, Any],
        meta: dict[str, Any],
    ) -> dict[str, Any]:
        if not message_type.strip():
            raise ValidationError("message_type cannot be empty")
        if not isinstance(payload, dict):
            raise ValidationError("payload must be a dict")
        if not isinstance(meta, dict):
            raise ValidationError("meta must be a dict")

        return {
            "schema_version": 1,
            "message_type": message_type,
            "payload": payload,
            "meta": {
                "created_by_role": sender_role,
                **meta,
            },
        }

    def _insert_event(
        self,
        conn: sqlite3.Connection,
        message_id: int,
        event_type: str,
        agent_id: Optional[int],
        details: Optional[dict[str, Any]],
    ) -> None:
        conn.execute(
            """
            INSERT INTO message_events(message_id, event_type, event_at, agent_id, details_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                message_id,
                event_type,
                utc_now_iso(),
                agent_id,
                None if details is None else json.dumps(details, ensure_ascii=False, sort_keys=True),
            ),
        )

    @staticmethod
    def _row_to_agent_type(row: sqlite3.Row) -> AgentType:
        return AgentType(
            agent_type_id=row["agent_type_id"],
            role_name=row["role_name"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_agent(row: sqlite3.Row) -> Agent:
        return Agent(
            agent_id=row["agent_id"],
            agent_type_id=row["agent_type_id"],
            role_name=row["role_name"],
            display_name=row["display_name"],
            status=row["status"],
            created_at=row["created_at"],
            last_heartbeat=row["last_heartbeat"],
        )

    @staticmethod
    def _row_to_task(row: sqlite3.Row) -> Task:
        return Task(
            task_id=row["task_id"],
            title=row["title"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            state=row["state"],
        )

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> Message:
        return Message(
            message_id=row["message_id"],
            task_id=row["task_id"],
            sender_agent_id=row["sender_agent_id"],
            sender_role=row["sender_role"],
            recipient_agent_id=row["recipient_agent_id"],
            recipient_role=row["recipient_role"],
            created_at=row["created_at"],
            read_at=row["read_at"],
            status=row["status"],
            priority=row["priority"],
            message_type=row["message_type"],
            content_json=row["content_json"],
            reply_to_message_id=row["reply_to_message_id"],
        )