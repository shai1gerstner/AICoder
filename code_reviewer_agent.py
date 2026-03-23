from __future__ import annotations

import os

from dotenv import load_dotenv
from openai import OpenAI

from agent_messaging_sqlite import (
    AgentMessagingDB,
    MESSAGE_TYPE_CODE,
    MESSAGE_TYPE_REVIEW_APPROVED,
    MESSAGE_TYPE_REVIEW_FEEDBACK,
    TASK_STATE_APPROVED,
    TASK_STATE_REWORK,
)


CODE_REVIEWER_SYSTEM_PROMPT = """You are the Code Reviewer agent in a local multi-agent coding system.
Your job is to audit the code against the specification, identify missing requirements, defects, and inconsistencies, and approve only when the code satisfies the specification.
Be strict, concrete, and actionable.
If changes are needed, return feedback that is specific and testable.
If the code is acceptable, return exactly APPROVED on a single line.
Return plain text only.
"""


class CodeReviewerAgent:
    def __init__(self, db: AgentMessagingDB, agent_id: int, model: str = "gpt-4.1"):
        load_dotenv()
        self.db = db
        self.agent_id = agent_id
        self.model = model
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def process_task(self, task_id: str) -> str:
        messages = self.db.list_messages(task_id=task_id)
        coder = self.db.find_agents_by_role("Coder")[0]
        latest_code_message = self._latest_code_message(messages)
        if latest_code_message is None:
            return "No code available yet."

        payload = latest_code_message.content.get("payload", {})
        specs = payload.get("specs", "")
        code = payload.get("code", "")
        previous_feedback = payload.get("review_feedback", "")

        prompt = self._build_prompt(specs=specs, code=code, previous_feedback=previous_feedback)
        response = self.client.responses.create(
            model=self.model,
            input=[
                {"role": "system", "content": CODE_REVIEWER_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        review_text = response.output_text.strip()

        if review_text == "APPROVED":
            self.db.send_message(
                task_id=task_id,
                sender_agent_id=self.agent_id,
                recipient_agent_id=coder.agent_id,
                message_type=MESSAGE_TYPE_REVIEW_APPROVED,
                payload={
                    "decision": "approved",
                    "summary": "Code approved",
                    "text": "APPROVED",
                },
                meta={"review_result": "approved"},
                reply_to_message_id=latest_code_message.message_id,
            )
            self.db.update_task_state(task_id, TASK_STATE_APPROVED)
            return review_text

        self.db.send_message(
            task_id=task_id,
            sender_agent_id=self.agent_id,
            recipient_agent_id=coder.agent_id,
            message_type=MESSAGE_TYPE_REVIEW_FEEDBACK,
            payload={
                "summary": "Review feedback issued",
                "feedback": review_text,
                "text": review_text,
            },
            meta={"review_result": "changes_requested"},
            reply_to_message_id=latest_code_message.message_id,
        )
        self.db.update_task_state(task_id, TASK_STATE_REWORK)
        return review_text

    def _latest_code_message(self, messages):
        filtered = [m for m in messages if m.message_type == MESSAGE_TYPE_CODE]
        return filtered[-1] if filtered else None

    def _build_prompt(self, specs: str, code: str, previous_feedback: str) -> str:
        return f"""
Review the code against the specification.

Specification:
{specs}

Code:
{code}

Previous feedback already known:
{previous_feedback or 'None'}

Rules:
- If the code fully satisfies the specification, return exactly APPROVED
- Otherwise provide a concrete issue list the coder can act on
- Return plain text only
""".strip()
