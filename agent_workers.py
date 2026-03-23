#filename: agent_workers.py
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

from agent_messaging_sqlite import (
    AgentMessagingDB,
    MESSAGE_TYPE_CODE,
    MESSAGE_TYPE_REQUIREMENTS_ANSWER,
    MESSAGE_TYPE_REVIEW_APPROVED,
    MESSAGE_TYPE_REVIEW_FEEDBACK,
    MESSAGE_TYPE_SPECS,
)
from product_manager_agent import ProductManagerAgent
from coder_agent import CoderAgent
from code_reviewer_agent import CodeReviewerAgent


@dataclass
class WorkerConfig:
    poll_interval_seconds: float = 1.0
    idle_sleep_seconds: float = 0.25


class AgentWorker(threading.Thread):
    def __init__(
        self,
        name: str,
        db: AgentMessagingDB,
        agent_id: int,
        handler: Callable[[str], str],
        should_process: Callable[[object], bool],
        config: WorkerConfig,
    ):
        super().__init__(name=name, daemon=True)
        self.db = db
        self.agent_id = agent_id
        self.handler = handler
        self.should_process = should_process
        self.config = config
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        last_heartbeat = 0.0

        while not self._stop_event.is_set():
            now = time.time()
            if now - last_heartbeat >= self.config.poll_interval_seconds:
                self.db.heartbeat(self.agent_id)
                last_heartbeat = now

            message = self.db.read_next_message(self.agent_id)
            if message is None:
                time.sleep(self.config.idle_sleep_seconds)
                continue

            if not self.should_process(message):
                continue

            try:
                self.handler(message.task_id)
            except Exception as exc:
                print(f"[{self.name}] handler error for task {message.task_id}: {exc}")


class WorkerManager:
    def __init__(
        self,
        db: AgentMessagingDB,
        product_manager: ProductManagerAgent,
        coder: CoderAgent,
        reviewer: CodeReviewerAgent,
        config: Optional[WorkerConfig] = None,
    ):
        self.db = db
        self.product_manager = product_manager
        self.coder = coder
        self.reviewer = reviewer
        self.config = config or WorkerConfig()
        self._workers: list[AgentWorker] = []
        self._started = False

    def start(self) -> None:
        if self._started:
            return

        self._workers = [
            AgentWorker(
                name="product-manager-worker",
                db=self.db,
                agent_id=self.product_manager.agent_id,
                handler=self.product_manager.process_task,
                should_process=lambda m: m.message_type == MESSAGE_TYPE_REQUIREMENTS_ANSWER,
                config=self.config,
            ),
            AgentWorker(
                name="coder-worker",
                db=self.db,
                agent_id=self.coder.agent_id,
                handler=self.coder.process_task,
                should_process=lambda m: m.message_type in (
                    MESSAGE_TYPE_SPECS,
                    MESSAGE_TYPE_REVIEW_FEEDBACK,
                    MESSAGE_TYPE_REVIEW_APPROVED,
                ),
                config=self.config,
            ),
            AgentWorker(
                name="code-reviewer-worker",
                db=self.db,
                agent_id=self.reviewer.agent_id,
                handler=self.reviewer.process_task,
                should_process=lambda m: m.message_type == MESSAGE_TYPE_CODE,
                config=self.config,
            ),
        ]

        for worker in self._workers:
            worker.start()

        self._started = True

    def stop(self, join_timeout: float = 2.0) -> None:
        for worker in self._workers:
            worker.stop()
        for worker in self._workers:
            worker.join(timeout=join_timeout)
        self._started = False