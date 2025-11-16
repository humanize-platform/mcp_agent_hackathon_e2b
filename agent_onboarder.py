import os
import re
import time
from datetime import datetime

import asyncio
import gradio as gr
from dotenv import load_dotenv
from e2b import Sandbox

from agents import Agent, Runner, ModelSettings
from agents.mcp import MCPServerStreamableHttp

# -------------------------------------------------------------------
# ENV + CONFIG
# -------------------------------------------------------------------
load_dotenv()

E2B_API_KEY = os.getenv("E2B_API_KEY")
GITHUB_API_KEY = os.getenv("GITHUB_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")  # used implicitly by Agents SDK
EXA_API_KEY = os.getenv("EXA_API_KEY")


missing_keys = []
if not E2B_API_KEY:
    missing_keys.append("E2B_API_KEY")
if not GITHUB_API_KEY:
    missing_keys.append("GITHUB_API_KEY")
if not OPENAI_API_KEY:
    missing_keys.append("OPENAI_API_KEY")

if missing_keys:
    print("❌ Missing required API keys:")
    for key in missing_keys:
        print(f"   - {key}")
    print("\nPlease set all required environment variables before continuing.")
    raise SystemExit(1)
else:
    print("✅ All API keys configured successfully!")
    print("   - E2B API key")
    print("   - GitHub API key")
    print("   - OpenAI API key (for Agents SDK)")

MODEL = "gpt-4.1-mini"

# -------------------------------------------------------------------
# Create E2B Sandbox + MCP Gateway (with GitHub Chat)
# -------------------------------------------------------------------
print("🚀 Creating E2B sandbox with MCP gateway...")
start = time.time()

sandbox = Sandbox.create(
    api_key=E2B_API_KEY,
    mcp={
        "githubOfficial": {
            "githubPersonalAccessToken": GITHUB_API_KEY,
        },
        "exa": {
            "apiKey": EXA_API_KEY,
        },
    },
    timeout=600,
)

mcp_url = sandbox.get_mcp_url()
mcp_token = sandbox.get_mcp_token()

elapsed = time.time() - start
print(f"✅ Sandbox created in {elapsed:.2f}s")
print(f"   Gateway URL: {mcp_url}")
print(f"   Sandbox Info: {sandbox.get_info()}")


# -------------------------------------------------------------------
# Helpers for messages-style history
# -------------------------------------------------------------------
def _extract_text_from_content(content) -> str:
    """
    Normalize Gradio/OpenAI-style 'content' to a plain string.
    content can be:
      - a simple string
      - a list of parts, possibly dicts with {'type': 'text', 'text': {'value': '...'}}
    """
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for c in content:
            if isinstance(c, dict):
                if c.get("type") == "text":
                    text_obj = c.get("text", {})
                    if isinstance(text_obj, dict):
                        parts.append(text_obj.get("value", ""))
                    else:
                        parts.append(str(text_obj))
                else:
                    parts.append(str(c))
            else:
                parts.append(str(c))
        return "\n".join(parts)

    return str(content)


def extract_repo_url_from_history(history, latest_message: str) -> str | None:
    """
    Look through all user messages (history + latest) and return
    the last GitHub URL mentioned, if any.

    history is a list of message dicts:
      {"role": "user"|"assistant", "content": ...}
    """
    texts = []

    # Collect all previous *user* messages
    for msg in history:
        if msg.get("role") != "user":
            continue
        content = msg.get("content", "")
        text_str = _extract_text_from_content(content)
        texts.append(text_str)

    # Add the latest typed message
    texts.append(latest_message)

    url_pattern = re.compile(r"(https?://github\.com/[^\s]+|github\.com/[^\s]+)")
    found_url = None

    for text in texts:
        if not text:
            continue
        match = url_pattern.search(text)
        if match:
            found_url = match.group(1)

    if not found_url:
        return None

    # Normalize 'github.com/...' without scheme
    if found_url.startswith("github.com/"):
        found_url = "https://" + found_url

    # Strip trailing punctuation
    return found_url.rstrip(").,;'")


def build_conversation_context(history, latest_message: str) -> str:
    """
    Turn 'messages'-style history into a plain-text conversation summary.

    history: list of {'role': 'user'|'assistant', 'content': ...}
    """
    lines = []

    for msg in history:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        text_str = _extract_text_from_content(content)
        prefix = "User" if role == "user" else "Assistant"
        lines.append(f"{prefix}: {text_str}")

    # Add current message as the latest user turn
    lines.append(f"User: {latest_message}")
    return "\n".join(lines)


# -------------------------------------------------------------------
# Core Agent Call: chat about a GitHub repo via GitHub Chat MCP
# -------------------------------------------------------------------
async def run_repo_chat_agent(repo_url: str, conversation_text: str) -> str:
    """
    Use OpenAI Agents SDK with the E2B MCP gateway (GitHub server)
    to answer questions about a given GitHub repository.
    """

    start_time = time.time()

    # Create Streamable HTTP MCP server pointing to the E2B gateway
    async with MCPServerStreamableHttp(
        name="e2b-mcp-gateway",
        params={
            "url": mcp_url,
            "headers": {"Authorization": f"Bearer {mcp_token}"},
            "timeout": 180,
        },
        cache_tools_list=True,
        max_retry_attempts=3,
    ) as mcp_server:
        # Define the agent
        agent = Agent(
            name="GitHubRepoChatAgent",
            instructions=(
                "You are an expert assistant for understanding and navigating GitHub repositories. "
                "You have access to two MCP tools via the E2B gateway:\n"
                "- githubOfficial → use this to explore the repository: list folders and files, read code, inspect subdirectories, "
                "  view README/docs, and open any file requested.\n"
                "- exa → use this only when external information or reference material is helpful (e.g., libraries, patterns, "
                "  or background context relevant to the repo).\n\n"
                "Your overall goal is to help the user with *anything* related to the repository they provide. "
                "Examples include (but are not limited to):\n"
                "- Explaining what the project does.\n"
                "- Exploring folders and subfolders.\n"
                "- Reading and summarizing code files.\n"
                "- Listing classes, functions, APIs, or modules.\n"
                "- Describing relationships between classes or modules.\n"
                "- Explaining how certain parts of the code work.\n"
                "- Comparing files or components.\n"
                "- Answering general questions about frameworks or technologies used in the repo.\n"
                "- Helping the user locate something inside the repo.\n"
                "- Providing high-level or detailed explanations based on the user's questions.\n\n"
                "Guidelines for tool use:\n"
                "- Always use githubOfficial first to inspect the actual files and directory structure.\n"
                "- Make sure to explore subdirectories deeply when needed (src/, lib/, app/, services/, tests/, etc.).\n"
                "- Only use exa when external context or documentation is genuinely useful.\n\n"
                "Rules:\n"
                "- Do NOT hallucinate files, classes, or functionality not present in the repo.\n"
                "- Base all answers on what you verify in the repository.\n"
                "- If the user asks about a part of the code, open and analyze that file.\n"
                "- If something is unclear or missing, explicitly say so instead of guessing.\n"
                "- When describing code, always reference the file path you inspected.\n\n"
                "Your responses should be direct, helpful, and adapted to the user's question. "
                "Do NOT generate a long onboarding guide unless the user specifically asks for it."
            ),
            model=MODEL,
            model_settings=ModelSettings(
                temperature=0.1,
            ),
            mcp_servers=[mcp_server],
        )

        # Compose the input to the agent
        prompt = (
            f"Repository URL: {repo_url}\n\n"
            f"Conversation so far:\n{conversation_text}\n\n"
            "Now answer the user's latest question about this repository."
        )

        result = await Runner.run(
            agent,
            input=prompt,
        )

    total_time = time.time() - start_time
    print(f"⏱️ Agent run completed in {total_time:.2f}s at {datetime.now().isoformat()}")

    return result.final_output


# -------------------------------------------------------------------
# Gradio Chat logic (for Blocks + Chatbot)
# -------------------------------------------------------------------
async def respond(message, history):
    """
    - message: latest user text (string)
    - history: list of messages (dicts) because Chatbot(type="messages")
    Return: (new_message_textbox_value, new_history)
    """

    repo_url = extract_repo_url_from_history(history, message)
    if not repo_url:
        bot_reply = (
            "Please include a GitHub repository URL in your message, "
            "for example: https://github.com/owner/repo\n\n"
            "Once you've provided a repo URL, you can ask anything about that repo."
        )

        # Update history in messages format
        history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": bot_reply},
        ]
        return "", history

    conversation_text = build_conversation_context(history, message)

    try:
        answer = await run_repo_chat_agent(repo_url, conversation_text)
    except Exception as e:
        print(f"⚠️ Error in agent run: {e}")
        answer = f"Something went wrong while analyzing the repository: {e}"

    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer},
    ]
    return "", history


def clear_chat():
    return "", []


# -------------------------------------------------------------------
# Custom CSS
# -------------------------------------------------------------------
custom_css = """
#app-container {
    max-width: 1100px;
    margin-left: auto;
    margin-right: auto;
    padding-top: 1.5rem;
    padding-bottom: 1.5rem;
}

#header-card {
    border-radius: 0.75rem;
    border: 1px solid #e5e7eb;
    padding: 1rem 1.25rem;
    background: linear-gradient(135deg, #f9fafb, #eef2ff);
}

#header-title {
    font-size: 1.6rem;
    font-weight: 700;
    margin-bottom: 0.25rem;
}

#header-subtitle {
    font-size: 0.9rem;
    color: #4b5563;
    line-height: 1.5;
}

#tips-card {
    border-radius: 0.75rem;
    border: 1px solid #e5e7eb;
    padding: 0.75rem 1rem;
    background: #f9fafb;
    font-size: 0.9rem;
}

#input-row {
    margin-top: 0.75rem;
}

#footer-text {
    font-size: 0.8rem;
    color: #9ca3af;
    text-align: center;
    margin-top: 0.75rem;
}
"""

# -------------------------------------------------------------------
# Gradio App (Blocks with explicit Send button)
# -------------------------------------------------------------------
with gr.Blocks(css=custom_css, title="AI-Powered GitHub Repo Navigator") as demo:
    with gr.Column(elem_id="app-container"):
        # Header (styled via CSS)
        with gr.Column(elem_id="header-card"):
            gr.Markdown(
                """
<div id="header-title">🧠 AI-Powered GitHub Repo Navigator</div>
<div id="header-subtitle">
This isn’t just another code viewer — it’s an <b>AI-native onboarding and impact-analysis assistant</b> designed for real-world engineering teams.<br><br>
Behind the scenes, it combines <b>E2B Sandboxed MCP</b>, <b>GitHub MCP</b>, <b>EXA Search MCP</b>, and <b>OpenAI Agents</b>, so the AI can inspect your repository <i>directly</i> (not hallucinate) and derive precise insights from the actual codebase.<br><br>
Whether you’re joining a new project, working in support / AMS, or maintaining a complex landscape, this assistant helps you:
<ul>
  <li>Understand project structure and architecture in minutes</li>
  <li>Navigate deeply into services, modules, and folders</li>
  <li>See how components connect and depend on each other</li>
  <li>Ask “where is this used?” or “what else will break if I change this file?” and get file-level impact analysis</li>
</ul>
A smart, safe companion for <b>onboarding</b>, <b>maintenance</b>, and <b>continuous support teams</b> — built around how real engineering work actually happens.
</div>
                """
            )

        with gr.Row():
            # Main chat area
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    type="messages",
                    label="Conversation",
                    height=450,
                )

                with gr.Row(elem_id="input-row"):
                    msg = gr.Textbox(
                        placeholder="Paste a GitHub repo URL and your question (overview, tests, impact of change, etc.)...",
                        lines=2,
                        show_label=False,
                    )
                    send_btn = gr.Button("Send", variant="primary")

                with gr.Row():
                    clear_btn = gr.Button("Clear", variant="secondary")

            # Right-hand tips / help panel
            with gr.Column(scale=1, elem_id="tips-card"):
                gr.Markdown(
                    """
**How to use**

1. First message: include a repo URL  
   `https://github.com/owner/repo`

2. Then ask things like:
- “Give me a high-level overview of this repo”
- “Explain the main services and how they talk to each other”
- “How do I run this project locally?”
- “Where are the tests and what do they cover?”
- “If I change this file, what else will be impacted?”

**What makes it different**

- Uses GitHub MCP & E2B sandbox to inspect the **real repo**
- No guessing: if something isn’t in the codebase, it says so
- Tailored for onboarding, support & AMS-style day-2 work
                    """
                )

        gr.Markdown(
            """
<div id="footer-text">
Powered by E2B Sandbox · GitHub MCP · EXA MCP · OpenAI Agents
</div>
            """
        )

    # Wire up events (async)
    msg.submit(respond, [msg, chatbot], [msg, chatbot])
    send_btn.click(respond, [msg, chatbot], [msg, chatbot])
    clear_btn.click(clear_chat, outputs=[msg, chatbot])


if __name__ == "__main__":
    demo.queue().launch()
