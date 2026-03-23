from __future__ import annotations

from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template_string, request

from agent_messaging_sqlite import AgentMessagingDB, ValidationError
from product_manager_agent import ProductManagerAgent
from coder_agent import CoderAgent
from code_reviewer_agent import CodeReviewerAgent
from agent_workers import WorkerManager


DB_PATH = Path("agent_messaging.db")

app = Flask(__name__)

db = AgentMessagingDB(DB_PATH)
db.initialize()
agents = db.get_or_create_default_agents()

product_manager = ProductManagerAgent(
    db=db,
    agent_id=agents["Product Manager"].agent_id,
)
coder = CoderAgent(
    db=db,
    agent_id=agents["Coder"].agent_id,
)
reviewer = CodeReviewerAgent(
    db=db,
    agent_id=agents["Code Reviewer"].agent_id,
)

workers = WorkerManager(
    db=db,
    product_manager=product_manager,
    coder=coder,
    reviewer=reviewer,
)


PAGE_HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Local Multi-Agent Coding UI</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    :root {
      --bg: #f5f6f8;
      --panel: #ffffff;
      --border: #d9dde4;
      --muted: #667085;
      --shadow: 0 1px 4px rgba(0,0,0,0.08);
      --user-bg: #eef6ff;
      --pm-bg: #f3f1ff;
      --code-bg: #111827;
      --code-fg: #e5e7eb;
    }

    * { box-sizing: border-box; }

    html, body {
      margin: 0;
      height: 100%;
      font-family: Arial, sans-serif;
      background: var(--bg);
    }

    body {
      overflow: hidden;
    }

    .page {
      display: grid;
      grid-template-columns: 1.05fr 1fr;
      gap: 16px;
      padding: 16px;
      height: 100vh;
      min-height: 0;
    }

    .column {
      display: grid;
      gap: 16px;
      min-height: 0;
    }

    .left-column {
      grid-template-rows: auto 1fr auto;
      min-height: 0;
    }

    .right-column {
      grid-template-rows: 220px 1fr 1fr auto;
      min-height: 0;
    }

    .panel {
      background: var(--panel);
      border-radius: 12px;
      padding: 16px;
      box-shadow: var(--shadow);
      min-height: 0;
      min-width: 0;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }

    .dashboard {
      flex: 0 0 auto;
    }

    .fixed-workflow-panel {
      height: 220px;
    }

    .panel-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 12px;
      flex: 0 0 auto;
      min-width: 0;
    }

    .panel-header h2,
    .panel-header h3 {
      margin: 0;
    }

    .meta-line {
      color: var(--muted);
      font-size: 12px;
      margin-top: 4px;
    }

    .scroll-box {
      overflow-y: auto;
      overflow-x: hidden;
      min-height: 0;
      min-width: 0;
      flex: 1 1 auto;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px;
      background: #fcfcfd;
    }

    .fixed-workflow-box {
      height: 100%;
      overflow-y: auto;
      overflow-x: hidden;
    }

    .chat-log {
      display: grid;
      gap: 8px;
      align-content: start;
      scroll-behavior: smooth;
    }

    .chat-item {
      padding: 10px;
      border-radius: 10px;
    }

    .user { background: var(--user-bg); }
    .pm { background: var(--pm-bg); }

    .small {
      color: var(--muted);
      font-size: 12px;
    }

    .composer {
      display: grid;
      gap: 10px;
    }

    textarea, button {
      font: inherit;
    }

    textarea {
      width: 100%;
      min-height: 96px;
      resize: vertical;
      padding: 10px;
      border: 1px solid var(--border);
      border-radius: 10px;
      background: white;
    }

    button {
      padding: 8px 12px;
      cursor: pointer;
      border: 1px solid var(--border);
      background: white;
      border-radius: 8px;
    }

    .button-row {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }

    .status-pill {
      display: inline-block;
      padding: 7px 10px;
      border-radius: 999px;
      background: #eef2ff;
      font-size: 13px;
      white-space: nowrap;
    }

    .list {
      display: grid;
      gap: 8px;
      align-content: start;
    }

    .event-card,
    .message-card {
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px;
      background: white;
    }

    .event-time,
    .message-time {
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 4px;
    }

    .event-main,
    .message-main {
      font-size: 14px;
      line-height: 1.35;
      word-break: break-word;
    }

    .message-main strong {
      font-weight: 600;
    }

    .final-answer-box {
      background: var(--code-bg);
      color: var(--code-fg);
      border-radius: 10px;
      padding: 12px;
      white-space: pre-wrap;
      overflow: auto;
      min-height: 0;
      border: 1px solid #000;
      font-family: Consolas, Monaco, monospace;
      font-size: 13px;
      line-height: 1.4;
      flex: 1 1 auto;
    }

    .muted-box {
      color: var(--muted);
    }

    .modal-backdrop {
      position: fixed;
      inset: 0;
      background: rgba(15, 23, 42, 0.45);
      display: none;
      align-items: center;
      justify-content: center;
      padding: 24px;
      z-index: 999;
    }

    .modal-backdrop.open {
      display: flex;
    }

    .modal {
      width: min(1000px, 95vw);
      height: min(80vh, 900px);
      background: white;
      border-radius: 14px;
      box-shadow: 0 10px 30px rgba(0,0,0,0.2);
      display: grid;
      grid-template-rows: auto 1fr;
      overflow: hidden;
    }
    .modal-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 14px 16px;
      border-bottom: 1px solid var(--border);
    }

    .modal-header h3 {
      margin: 0;
    }

    .modal-body {
      padding: 16px;
      overflow: auto;
      background: #fafafa;
      min-height: 0;
    }

    .modal-body pre {
      margin: 0;
      white-space: pre-wrap;
      word-break: break-word;
      background: var(--code-bg);
      color: var(--code-fg);
      border-radius: 10px;
      padding: 12px;
      min-height: 100%;
    }
  </style>
</head>
<body>
  <div class="page">
    <section class="column left-column">
      <div class="panel dashboard">
        <div class="panel-header">
          <div>
            <h2>User ↔ Product Manager</h2>
            <div class="meta-line">Task title: <span id="task-title">None</span></div>
            <div class="meta-line">Task state: <span id="task-state">None</span></div>
          </div>
          <div class="status-pill" id="workflow-state">No active task</div>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <h3>Discussion</h3>
          <div class="small">Shows recent PM/user messages</div>
        </div>
        <div id="chat-log" class="scroll-box chat-log"></div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <h3>Send message</h3>
        </div>
        <div class="composer">
          <textarea id="user-input" placeholder="Describe what you want coded, or ask for a correction/modification..."></textarea>
          <div class="button-row">
            <button onclick="submitUserRequest()">Send to Product Manager</button>
            <button onclick="startNewProject()">Start New Project</button>
            <button onclick="refreshAll()">Refresh</button>
          </div>
          <div class="small">Press Enter to send. Use Shift+Enter for a new line.</div>
        </div>
      </div>
    </section>

    <section class="column right-column">
      <div class="panel fixed-workflow-panel">
        <div class="panel-header">
          <h3>Workflow</h3>
          <div class="small">Recent workflow states</div>
        </div>
        <div id="workflow-log" class="scroll-box list fixed-workflow-box"></div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <h3>Agent Messages</h3>
          <div class="small">Recent internal agent traffic</div>
        </div>
        <div id="message-list" class="scroll-box list"></div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <h3>Final answer to user</h3>
          <div class="button-row">
            <button onclick="copyFinalCode()">Copy Code</button>
            <button onclick="downloadFinalCode()">Download File</button>
          </div>
        </div>
        <div id="final-answer" class="final-answer-box">No final answer yet.</div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <h3>Selected message details</h3>
          <div class="small">Opens in popup</div>
        </div>
        <div class="small muted-box">Click any agent message to inspect details.</div>
      </div>
    </section>
  </div>

  <div id="message-modal" class="modal-backdrop" onclick="closeMessageModal(event)">
    <div class="modal" onclick="event.stopPropagation()">
      <div class="modal-header">
        <h3>Selected message details</h3>
        <button onclick="forceCloseMessageModal()">Close</button>
      </div>
      <div class="modal-body">
        <pre id="message-details">Select a message row.</pre>
      </div>
    </div>
  </div>

<script>
let currentTaskId = null;
let currentMessages = [];
let currentFinalCode = '';
let workflowHistory = [];
let lastWorkflowSignature = '';

function escapeHtml(text) {
  return String(text ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#039;');
}

function scrollToBottom(element) {
  element.scrollTop = element.scrollHeight;
}

function clearUiForNewProject() {
  currentTaskId = null;
  currentMessages = [];
  currentFinalCode = '';
  workflowHistory = [];
  lastWorkflowSignature = '';

  document.getElementById('task-title').textContent = 'None';
  document.getElementById('task-state').textContent = 'None';
  document.getElementById('workflow-state').textContent = 'No active task';
  document.getElementById('chat-log').innerHTML = '';
  document.getElementById('workflow-log').innerHTML = '';
  document.getElementById('message-list').innerHTML = '';
  document.getElementById('final-answer').textContent = 'No final answer yet.';
  document.getElementById('message-details').textContent = 'Select a message row.';
  document.getElementById('user-input').value = '';
  forceCloseMessageModal();
}

function startNewProject() {
  clearUiForNewProject();
  document.getElementById('user-input').focus();
}

function renderChat(chatMessages) {
  const log = document.getElementById('chat-log');
  log.innerHTML = '';

  chatMessages.forEach(msg => {
    const item = document.createElement('div');
    item.className = 'chat-item ' + (msg.speaker === 'product_manager' ? 'pm' : 'user');
    item.innerHTML =
      `<div><strong>${escapeHtml(msg.speaker === 'product_manager' ? 'Product Manager' : 'User')}</strong></div>` +
      `<div>${escapeHtml(msg.text)}</div>` +
      `<div class="small">${escapeHtml(msg.created_at)}</div>`;
    log.appendChild(item);
  });

  scrollToBottom(log);
}

function updateWorkflowHistory(task, messages) {
  const latestMessage = messages.length ? messages[messages.length - 1] : null;
  const signature = JSON.stringify({
    taskState: task.state,
    messageId: latestMessage ? latestMessage.message_id : null
  });

  if (signature === lastWorkflowSignature) {
    return;
  }

  lastWorkflowSignature = signature;

  let description = `State changed to ${task.state}`;
  if (latestMessage) {
    description = `${task.state} · ${latestMessage.sender_role} → ${latestMessage.recipient_role} · ${latestMessage.message_type}`;
  }

  workflowHistory.push({
    timestamp: latestMessage ? latestMessage.created_at : new Date().toISOString(),
    state: task.state,
    description: description
  });

  if (workflowHistory.length > 200) {
    workflowHistory = workflowHistory.slice(-200);
  }
}

function renderWorkflow(task, messages) {
  updateWorkflowHistory(task, messages);

  const box = document.getElementById('workflow-log');
  box.innerHTML = '';

  workflowHistory.forEach(entry => {
    const card = document.createElement('div');
    card.className = 'event-card';
    card.innerHTML =
      `<div class="event-time">${escapeHtml(entry.timestamp)}</div>` +
      `<div class="event-main"><strong>${escapeHtml(entry.state)}</strong><br>${escapeHtml(entry.description)}</div>`;
    box.appendChild(card);
  });

  scrollToBottom(box);
}

function renderMessages(messages) {
  currentMessages = messages;
  const box = document.getElementById('message-list');
  box.innerHTML = '';

  messages.forEach(msg => {
    const card = document.createElement('div');
    card.className = 'message-card';
    card.innerHTML =
      `<div class="message-time">${escapeHtml(msg.created_at)}</div>` +
      `<div class="message-main"><strong>${escapeHtml(msg.sender_role)}</strong> → <strong>${escapeHtml(msg.recipient_role)}</strong><br>${escapeHtml(msg.message_type)}</div>`;
    card.onclick = () => showMessageDetails(msg.message_id);
    box.appendChild(card);
  });

  scrollToBottom(box);
}

function showMessageDetails(messageId) {
  const msg = currentMessages.find(x => x.message_id === messageId);
  if (!msg) return;
  document.getElementById('message-details').textContent = JSON.stringify(msg, null, 2);
  document.getElementById('message-modal').classList.add('open');
}

function closeMessageModal(event) {
  if (event.target.id === 'message-modal') {
    forceCloseMessageModal();
  }
}

function forceCloseMessageModal() {
  document.getElementById('message-modal').classList.remove('open');
}

function renderFinalAnswer(messages) {
  const finalMessage = [...messages].reverse().find(
    msg => msg.message_type === 'final_code_delivery'
  );
  const output = document.getElementById('final-answer');

  // always clear first
  output.textContent = '';
  currentFinalCode = '';

  if (!finalMessage) {
    output.textContent = 'No final answer yet.';
    return;
  }

  const payload = finalMessage.content?.payload || {};
  currentFinalCode = payload.code || payload.text || payload.summary || '';
  output.textContent = currentFinalCode || 'No final answer yet.';

  output.scrollTop = 0;
}

async function copyFinalCode() {
  if (!currentFinalCode) {
    alert('No final code available yet.');
    return;
  }

  try {
    await navigator.clipboard.writeText(currentFinalCode);
    alert('Code copied to clipboard.');
  } catch (err) {
    alert('Failed to copy code.');
  }
}

function guessDownloadFilename() {
  const message = [...currentMessages].reverse().find(
    msg => msg.message_type === 'final_code_delivery'
  );

  if (!message) {
    return 'generated_code.txt';
  }

  const payload = message.content?.payload || {};
  return payload.filename || 'generated_code.txt';
}

function downloadFinalCode() {
  if (!currentFinalCode) {
    alert('No final code available yet.');
    return;
  }

  const blob = new Blob([currentFinalCode], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = guessDownloadFilename();
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

async function submitUserRequest() {
  const text = document.getElementById('user-input').value.trim();
  if (!text) return;

  const response = await fetch('/api/user_request', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      user_text: text,
      title: 'Request for code',
      task_id: currentTaskId
    })
  });

  const data = await response.json();

  if (!response.ok) {
    alert(data.error || 'Request failed');
    return;
  }

  currentTaskId = data.task.task_id;
  document.getElementById('user-input').value = '';
  document.getElementById('task-title').textContent = data.task.title;
  document.getElementById('task-state').textContent = data.task.state;
  document.getElementById('workflow-state').textContent = data.task.state;

  await loadTask();
}

async function loadTask() {
  if (!currentTaskId) return;

  const response = await fetch(`/api/task/${currentTaskId}`);
  const data = await response.json();

  if (!response.ok) {
    alert(data.error || 'Load failed');
    return;
  }

  document.getElementById('task-title').textContent = data.task.title;
  document.getElementById('task-state').textContent = data.task.state;
  document.getElementById('workflow-state').textContent = data.task.state;

  renderChat(data.chat_messages);
  renderWorkflow(data.task, data.messages);
  renderMessages(data.messages);
  renderFinalAnswer(data.messages);
}

async function refreshAll() {
  await loadTask();
}

document.addEventListener('DOMContentLoaded', () => {
  const userInput = document.getElementById('user-input');

  userInput.addEventListener('keydown', async (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      await submitUserRequest();
    }
  });

  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') {
      forceCloseMessageModal();
    }
  });
});

setInterval(() => {
  if (currentTaskId) {
    loadTask();
  }
}, 2000);
</script>
</body>
</html>
"""


def message_to_summary(message: Any) -> dict[str, Any]:
    content = message.content
    payload = content.get("payload", {})

    preview = (
        payload.get("text")
        or payload.get("summary")
        or payload.get("question")
        or payload.get("answer")
        or payload.get("decision")
        or payload.get("status")
        or payload.get("feedback")
        or ""
    )

    return {
        "message_id": message.message_id,
        "task_id": message.task_id,
        "sender_agent_id": message.sender_agent_id,
        "sender_role": message.sender_role,
        "recipient_agent_id": message.recipient_agent_id,
        "recipient_role": message.recipient_role,
        "created_at": message.created_at,
        "read_at": message.read_at,
        "status": message.status,
        "message_type": message.message_type,
        "reply_to_message_id": message.reply_to_message_id,
        "preview": preview,
        "content": content,
    }


@app.get("/")
def index():
    return render_template_string(PAGE_HTML)


@app.post("/api/user_request")
def api_user_request():
    body = request.get_json(force=True)
    user_text = (body.get("user_text") or "").strip()
    title = body.get("title") or "Request for code"
    task_id = body.get("task_id")

    if not user_text:
        return jsonify({"error": "user_text is required"}), 400

    try:
        if task_id:
            task = db.get_task(task_id)
        else:
            task = db.create_user_request(user_request=user_text, title=title)

        product_manager.accept_user_input(task.task_id, user_text)

        task = db.get_task(task.task_id)
        return jsonify({"task": task.__dict__})

    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.get("/api/task/<task_id>")
def api_task(task_id: str):
    try:
        task = db.get_task(task_id)
        chat_messages = db.list_chat_messages(task_id)
        messages = [message_to_summary(m) for m in db.list_messages(task_id=task_id)]
        return jsonify({
            "task": task.__dict__,
            "chat_messages": chat_messages,
            "messages": messages,
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 404


if __name__ == "__main__":
    workers.start()
    app.run(debug=False, port=5000, threaded=True)