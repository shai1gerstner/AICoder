from __future__ import annotations

import os
import re

from dotenv import load_dotenv
from openai import OpenAI

from agent_messaging_sqlite import (
    AgentMessagingDB,
    MESSAGE_TYPE_REQUIREMENTS_ANSWER,
    MESSAGE_TYPE_SPECS,
    TASK_STATE_CODING,
    TASK_STATE_GATHERING_REQUIREMENTS,
)


PRODUCT_MANAGER_SYSTEM_PROMPT = """You are the Product Manager agent in a local multi-agent coding system.
Your job is to interact with the user, clarify requirements, identify missing information, and produce a structured implementation spec for the Coder.

Important behavior rules:
- Continue helping even after code was previously delivered.
- A user may ask for corrections, refinements, or modifications to an existing task.
- Treat new user messages as either:
  1. clarification for the current task, or
  2. a modification request for the current code/project.
- Ask follow-up questions only when information is genuinely missing.
- If clarification is needed, ask exactly one question only.
- Do not combine multiple questions.
- Do not ask a numbered list.
- When requirements are sufficient, produce an actionable implementation spec for the Coder.
- Never claim code is written. Never review code quality. That belongs to other agents.
- Return plain text only.
"""


class ProductManagerAgent:
    def __init__(self, db: AgentMessagingDB, agent_id: int, model: str = "gpt-4.1"):
        load_dotenv()
        self.db = db
        self.agent_id = agent_id
        self.model = model
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def accept_user_input(self, task_id: str, user_text: str) -> None:
        self.db.add_chat_message(task_id, "user", user_text)
        self.db.send_message(
            task_id=task_id,
            sender_agent_id=self.agent_id,
            recipient_agent_id=self.agent_id,
            message_type=MESSAGE_TYPE_REQUIREMENTS_ANSWER,
            payload={"text": user_text},
            meta={"source": "user"},
        )
        self.db.update_task_state(task_id, TASK_STATE_GATHERING_REQUIREMENTS)

    def process_task(self, task_id: str) -> str:
        chat_messages = self.db.list_chat_messages(task_id)
        agent_messages = self.db.list_messages(task_id=task_id)

        user_answers = [m["text"] for m in chat_messages if m["speaker"] == "user"]
        prior_questions = [m["text"] for m in chat_messages if m["speaker"] == "product_manager"]

        latest_chat = chat_messages[-1] if chat_messages else None
        waiting_for_user = latest_chat is not None and latest_chat["speaker"] == "product_manager"
        if waiting_for_user:
            return latest_chat["text"]

        latest_delivered_code = ""
        final_deliveries = [m for m in agent_messages if m.message_type == "final_code_delivery"]
        if final_deliveries:
            payload = final_deliveries[-1].content.get("payload", {})
            latest_delivered_code = payload.get("code") or payload.get("text") or ""

        prompt = self._build_prompt(
            user_answers=user_answers,
            prior_questions=prior_questions,
            latest_delivered_code=latest_delivered_code,
        )

        response = self.client.responses.create(
            model=self.model,
            input=[
                {"role": "system", "content": PRODUCT_MANAGER_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        text = response.output_text.strip()

        coder = self.db.find_agents_by_role("Coder")[0]

        if text.upper().startswith("QUESTION:"):
            raw_question = text.split(":", 1)[1].strip()
            question = self._sanitize_single_question(raw_question)
            self.db.add_chat_message(task_id, "product_manager", question)
            return question

        self.db.send_message(
            task_id=task_id,
            sender_agent_id=self.agent_id,
            recipient_agent_id=coder.agent_id,
            message_type=MESSAGE_TYPE_SPECS,
            payload={
                "summary": text,
                "text": text,
                "is_revision": bool(latest_delivered_code),
            },
            meta={"stage": "implementation_spec"},
        )
        self.db.update_task_state(task_id, TASK_STATE_CODING)
        return text

    def _sanitize_single_question(self, text: str) -> str:
        cleaned = " ".join(text.split())
        cleaned = re.sub(r"^\d+[\.)]\s*", "", cleaned)

        numbered_split = re.split(r"\s+\d+[\.)]\s+", cleaned)
        if numbered_split:
            cleaned = numbered_split[0].strip()

        multi_q_split = cleaned.split("?")
        if len(multi_q_split) > 1:
            cleaned = multi_q_split[0].strip() + "?"
        else:
            sentence_split = re.split(r"(?<=[.!])\s+", cleaned)
            cleaned = sentence_split[0].strip()
            if cleaned and not cleaned.endswith("?"):
                cleaned = cleaned.rstrip(".") + "?"

        return cleaned or "What is the first missing requirement I should clarify?"

    def _build_prompt(
        self,
        user_answers: list[str],
        prior_questions: list[str],
        latest_delivered_code: str,
    ) -> str:
        return f"""
You are deciding whether the user's request is ready for implementation.

Rules:
- Ask at most one new question.
- If requirements are still missing, respond with exactly one line starting with QUESTION:
- After QUESTION:, include exactly one question sentence.
- Do not ask follow-up subquestions.
- Do not ask a numbered list.
- If requirements are sufficient, respond with a complete implementation spec.
- If code was previously delivered, treat the new user input as a possible modification request to the existing codebase.
- Do not use markdown fences.
- Do not mention internal chain of thought.

Prior Product Manager questions:
{prior_questions}

User messages:
{user_answers}

Latest delivered code, if any:
{latest_delivered_code[:12000]}
""".strip()