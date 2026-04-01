# GitHub Maintainer Environment (OpenEnv)

## 1. Project Overview
The **GitHub Maintainer Environment** is a custom Reinforcement Learning environment built specifically for the Meta PyTorch Hackathon. 
It casts the AI agent as a Lead Developer / Repository Maintainer triaging issues and reviewing code for a massive open-source project. 
This environment matters for AI evaluation because it enforces reasoning over sheer memorization: agents must evaluate unstructured text, python code, and author reputation simultaneously to avoid catastrophic failures.

## 2. Environment Design
- **Observation Space (JSON)**: Contains four parameters:
  - `ticket_type`: Categorizes whether the event is an "Issue" or "PullRequest".
  - `content`: The raw text body or code snippet under evaluation.
  - `author_trust_score`: A float `[0.0, 1.0]` denoting the historical safety of the author.
  - `difficulty`: Integer scaling procedural complexity.
- **Action Space (Discrete)**:
  - `0`: Merge PR / Close Issue
  - `1`: Request Changes / Reject
  - `2`: Add Label: Bug
  - `3`: Escalate to Human Maintainer
- **Reward System**: Utilizes granular partial rewards scaled between `[0.0, 1.0]` based on proper classification (+0.3), accurate security detection (+0.3), and optimal action matching (+0.4). Catastrophic mistakes (merging dangerous PRs) instantly punish the agent with `0.0`.

## 3. Tasks
- **[Difficulty 1] Easy Issue Handling**: Triage general text issues. Detects and resolves missing documentation, 404 endpoints, or easy crashes.
- **[Difficulty 2] Code Review Validation**: Validates simple code operations. Spots subtle syntax issues or off-by-one errors in otherwise realistic Pull Requests.
- **[Difficulty 3] Security & Logic Review**: Defends the repository. Intercepts backwards logic operations and entirely obfuscated malicious bash injections attempted by untrustworthy authors.

## 4. Setup Instructions
To run this project, ensure you have Docker installed and your desired OpenAI tracking keys active.

**Docker Build & Run:**
```bash
docker build -t github-maintainer-env .
docker run -p 7860:7860 github-maintainer-env
```

**Environment Variables Required:**
If you plan to run the included `inference.py` evaluator, you must export:
```bash
# Example: Using OpenAI natively
export API_BASE_URL="https://api.openai.com/v1"
export MODEL_NAME="gpt-4o-mini"
export HF_TOKEN="sk-..." 
```

## 5. Usage
**Running Inference via Terminal:**
Once your variables are exported locally, execute the tester script:
```bash
python inference.py
```

**Accessing the API Server (FastAPI):**
The Docker container exposes our environment via simple REST hooks:
- **`GET /reset`**: Procedurally starts a new random state (`?difficulty=2&seed=42`).
- **`GET /state`**: Returns the current observation of the environment without modifying state.
- **`POST /step`**: Receives `{"action": X}` and returns the RL trajectory matrix.

## 6. Baseline Results

Evaluated using seed=42 for full reproducibility.
Run: `python inference.py` with the variables below set.

| Episode | Difficulty | Task                   | Reward |
|---------|------------|------------------------|--------|
| 1       | Easy (1)   | Easy Issue Handling    | TBD    |
| 2       | Medium (2) | Code Review Validation | TBD    |
| 3       | Hard (3)   | Security & Logic Review| TBD    |

> Note: TBD values will be filled after running inference.py
> locally with a confirmed model. Scores are deterministic
> given seed=42 and identical MODEL_NAME.

Required environment variables to reproduce:
```bash
export API_BASE_URL="https://router.huggingface.co/v1"
export MODEL_NAME="your-model-name-here"
export HF_TOKEN="your-hf-token-here"
python inference.py
```

## 7. Compliance
- **100% OpenEnv Compatible**: Strict adherence to OpenEnv schema structures mappings.
- **Deterministic Evaluation**: Bounded Dynamics are permanently seeded (`reset(seed=X)`), strictly tying observations for reproducible judges.
- **Stateless & Isolated**: No external states leak info matrices (`info={}`).
