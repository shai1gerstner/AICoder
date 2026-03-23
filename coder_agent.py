#filename:  code_agent.py
from __future__ import annotations

import os

from dotenv import load_dotenv
from openai import OpenAI

from agent_messaging_sqlite import (
    AgentMessagingDB,
    MESSAGE_TYPE_CODE,
    MESSAGE_TYPE_FINAL_CODE_DELIVERY,
    MESSAGE_TYPE_REVIEW_APPROVED,
    MESSAGE_TYPE_REVIEW_FEEDBACK,
    MESSAGE_TYPE_SPECS,
    TASK_STATE_DELIVERED,
    TASK_STATE_IN_REVIEW,
    TASK_STATE_REWORK,
)


CODER_SYSTEM_PROMPT = """You are the Coder agent in a local multi-agent coding system.
Your job is to implement the specification exactly, produce complete working code, and revise the code based on reviewer feedback.

Important behavior rules:
- If the task already has code, and the new spec is a modification request, update the existing code rather than restarting from scratch unless the spec clearly says to redesign it.
- When reviewer feedback exists for the current coding cycle, address every issue explicitly.
- Return implementation content only.
- Return plain text only.
"""


class CoderAgent:
    def __init__(self, db: AgentMessagingDB, agent_id: int, model: str = "gpt-4.1"):
        load_dotenv()
        self.db = db
        self.agent_id = agent_id
        self.model = model
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def process_task(self, task_id: str) -> str:
        messages = self.db.list_messages(task_id=task_id)
        reviewer = self.db.find_agents_by_role("Code Reviewer")[0]
        pm = self.db.find_agents_by_role("Product Manager")[0]

        latest_specs_msg = self._latest_message(messages, MESSAGE_TYPE_SPECS)
        if latest_specs_msg is None:
            return "No specs available yet."

        latest_code_msg = self._latest_message(messages, MESSAGE_TYPE_CODE)
        latest_feedback_msg = self._latest_message(messages, MESSAGE_TYPE_REVIEW_FEEDBACK)
        latest_approved_msg = self._latest_message(messages, MESSAGE_TYPE_REVIEW_APPROVED)
        latest_delivery_msg = self._latest_message(messages, MESSAGE_TYPE_FINAL_CODE_DELIVERY)

        specs_payload = latest_specs_msg.content.get("payload", {})
        latest_specs = specs_payload.get("text") or specs_payload.get("summary") or ""

        baseline_code = ""
        if latest_delivery_msg is not None:
            payload = latest_delivery_msg.content.get("payload", {})
            baseline_code = payload.get("code") or payload.get("text") or ""

        if latest_code_msg is not None:
            payload = latest_code_msg.content.get("payload", {})
            baseline_code = payload.get("code") or payload.get("text") or baseline_code

        # Deliver only when approval is newer than the last delivery.
        if latest_approved_msg is not None:
            approved_id = latest_approved_msg.message_id
            delivered_id = latest_delivery_msg.message_id if latest_delivery_msg else -1
            if approved_id > delivered_id and latest_code_msg is not None:
                code_payload = latest_code_msg.content.get("payload", {})
                final_code = code_payload.get("code") or code_payload.get("text") or ""
                self.db.send_message(
                    task_id=task_id,
                    sender_agent_id=self.agent_id,
                    recipient_agent_id=pm.agent_id,
                    message_type=MESSAGE_TYPE_FINAL_CODE_DELIVERY,
                    payload={
                        "summary": "Approved code delivered to Product Manager",
                        "code": final_code,
                        "text": final_code,
                        "filename": "generated_code.txt",
                    },
                    meta={"approved": True},
                )
                self.db.update_task_state(task_id, TASK_STATE_DELIVERED)
                return final_code

        latest_feedback = ""
        if latest_feedback_msg is not None and latest_code_msg is not None:
            if latest_feedback_msg.message_id > latest_code_msg.message_id:
                feedback_payload = latest_feedback_msg.content.get("payload", {})
                latest_feedback = (
                    feedback_payload.get("feedback")
                    or feedback_payload.get("text")
                    or feedback_payload.get("summary")
                    or ""
                )

        prompt = self._build_prompt(
            specs=latest_specs,
            baseline_code=baseline_code,
            reviewer_feedback=latest_feedback,
        )

        response = self.client.responses.create(
            model=self.model,
            input=[
                {"role": "system", "content": CODER_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        code_text = response.output_text.strip()

        self.db.send_message(
            task_id=task_id,
            sender_agent_id=self.agent_id,
            recipient_agent_id=reviewer.agent_id,
            message_type=MESSAGE_TYPE_CODE,
            payload={
                "summary": "Implementation submitted for review",
                "specs": latest_specs,
                "review_feedback": latest_feedback,
                "code": code_text,
                "text": code_text,
            },
            meta={"stage": "review_submission"},
        )
        self.db.update_task_state(
            task_id,
            TASK_STATE_REWORK if latest_feedback else TASK_STATE_IN_REVIEW,
        )
        return code_text

    def _latest_message(self, messages, message_type: str):
        filtered = [m for m in messages if m.message_type == message_type]
        return filtered[-1] if filtered else None

    def _build_prompt(self, specs: str, baseline_code: str, reviewer_feedback: str) -> str:
        return f"""
Implement the requested code.

Latest specification:
{specs}

Existing code baseline, if any:
{baseline_code}

Reviewer feedback for the current revision, if any:
{reviewer_feedback or 'None'}

Requirements:
- If there is existing code, update it carefully instead of restarting unless the specification clearly requires a redesign.
- If reviewer feedback exists, address all issues.
- Return the full updated code.
- Return plain text only.
""".strip()