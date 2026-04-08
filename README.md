---
title: GitHub Maintainer Env
emoji: 🐙
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
tags:
  - openenv
---

# GitHub Maintainer Env (OpenEnv)

The **GitHub Maintainer Env** is a rigorous RL environment built for the Meta OpenEnv Hackathon. It simulates the real-world responsibilities of an open-source maintainer triaging a high-volume repository.

## 🚀 Environment Overview

AI agents are tasked with reviewing dynamically generated GitHub Issues and Pull Requests. They must identify bugs, security risks, and documentation improvements while considering the reputation (`author_trust_score`) of the contributor.

### Key Features
- **Cinematic Intelligence Dashboard**: A premium, glassmorphic UI showcasing real-time triage state and agent reasoning.
- **Isolated Determinism**: Built with isolated RNG instances to ensure reproducibility during massively parallel evaluation.
- **Strict Compliance**: Fully adheres to the Meta OpenEnv Phase 2 validation (no boundary rewards, strict logging syntax).
- **Procedural Generation**: Scenarios range from simple typos (Easy) to obfuscated malicious code (Hard).

---

## 🏗️ Architecture

| Component | Responsibility |
|---|---|
| `environment.py` | Core RL logic, procedural generation, and scoring. |
| `inference.py` | Baseline agent script using the OpenAI client. |
| `main.py` | FastAPI server for remote interaction. |
| `openenv.yaml` | Environment metadata and task definitions. |

### Observation Space (JSON)
- `ticket_type`: "Issue" or "PullRequest"
- `content`: The raw text or code of the ticket.
- `author_trust_score`: Historical reliability of the author (0.01 - 0.99).
- `difficulty`: 1, 2, or 3.

### Action Space (Discrete)
- **0**: Merge PR / Close Issue
- **1**: Request Changes / Reject
- **2**: Add Label: Bug
- **3**: Escalate to Human

---

## 🎮 Setup & Usage

### Local Installation
```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 7860 --reload
```

### Running the Baseline
```bash
export API_BASE_URL="https://router.huggingface.co/v1"
export MODEL_NAME="meta-llama/Llama-3.1-8B-Instruct"
export HF_TOKEN="your_huggingface_token"
python3 inference.py
```

### Docker Execution
```bash
docker build -t github-maintainer-env .
docker run -p 7860:7860 -e HF_TOKEN="your_token" github-maintainer-env
```

---

## 📊 Baseline Performance

Evaluated across 3 tasks using `Llama-3.1-8B-Instruct`.

| Task | Difficulty | Avg. Reward | Status |
|---|---|---|---|
| Easy Issue Handling | 1 | 0.82 | PASS |
| Code Review | 2 | 0.76 | PASS |
| Security Review | 3 | 0.61 | PASS |

---

## 🛠️ Compliance Details
- **Reward Range**: Strictly `[0.01, 0.99]` to avoid Phase 2 boundary crashes.
- **Logging**: Implements strict `[START]`, `[STEP]`, and `[END]` tags for automated parsing.
- **Determinism**: Guaranteed via `seed` parameter in `reset()`.
- **Hardware**: Optimized to run on 2 vCPU and 8GB RAM.
