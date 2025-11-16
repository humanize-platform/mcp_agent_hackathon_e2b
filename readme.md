# 🧠 AI-Powered GitHub Repo Navigator

An AI-native onboarding and impact-analysis assistant for GitHub repositories.

Instead of guessing based on static embeddings, this tool uses a full **MCP (Model Context Protocol)** toolchain — running inside an **E2B sandbox** — to inspect your repository directly. It can:

- Explore folders and files
- Read and summarize code
- Explain architecture and dependencies
- Help you reason about impact when changing a file

All of this happens through a simple **Gradio** web UI.

---

## 🚀 What This Agent Does

Given a GitHub repository URL and your questions, the agent:

1. Spins up an **E2B sandbox** configured with:
   - `githubOfficial` MCP (GitHub Chat)
   - `exa` MCP (for external documentation / background)
2. Connects to that sandbox via an **MCP HTTP gateway**.
3. Uses the **OpenAI Agents SDK** to:
   - List and explore directories in the repo
   - Open and analyze source files
   - Summarize behavior of modules and services
   - Answer questions about where functions are used and how components connect
4. Returns answers in a chat-style Gradio interface using `Chatbot(type="messages")`.

> 🔍 **No hallucinated files or APIs** – everything is grounded in what the MCP GitHub tool actually sees in the repository.

---

## 💡 Why This Is Useful (Especially for Support / AMS)

This agent is designed for **real-world engineering teams**, particularly:

- **New joiners / onboarding**: Understand project structure, key modules, and how things fit together in minutes.
- **Support & AMS teams**:
  - Quickly trace where a function or service is used.
  - See dependencies and cross-file impact.
  - Ask, “If I change this file, what else might break?” and get file-level, code-based insight.
- **Maintainers of large systems**: Navigate complex repositories without manually digging through dozens of files and directories.

Think of it as a **virtual senior engineer** who:

- Knows the repo structure,
- Can open and read any file on demand,
- And answers questions based on the **actual code**, not memory.

---

## 🧱 Tech Stack

- **Python**
- **Gradio** – Web UI / chat interface
- **E2B Sandbox** – Isolated, programmatic sandbox environment
- **MCP (Model Context Protocol)**:
  - `githubOfficial` – Browses and reads GitHub repos
  - `exa` – External knowledge / docs search (optional but supported)
- **OpenAI Agents SDK** – Core reasoning / orchestration
- **dotenv** – For environment variable management

---

## ⚙️ Environment Variables

The script expects these environment variables (e.g., via a `.env` file):

```bash
E2B_API_KEY=your_e2b_api_key
GITHUB_API_KEY=your_github_personal_access_token
OPENAI_API_KEY=your_openai_api_key
EXA_API_KEY=your_exa_api_key   # optional, but recommended if you want EXA MCP
```
