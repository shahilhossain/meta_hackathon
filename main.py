from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from environment import GitHubMaintainerEnv
import json
import os
from typing import Optional

app = FastAPI(
    title="GitHub Maintainer Env API",
    description="OpenEnv environment for autonomous OS maintainer triage",
    version="1.0.0"
)

# Instantiate environment
env = GitHubMaintainerEnv()

class ActionRequest(BaseModel):
    action: int

@app.get("/", response_class=HTMLResponse)
def demo_ui():
    """Serve the cinematic interactive dashboard."""
    static_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "static", "index.html"
    )
    try:
        with open(static_path, "r") as f:
            return f.read()
    except FileNotFoundError:
        return "UI Source Not Found. Please ensure static/index.html exists."

@app.get("/reset")
@app.post("/reset")
async def reset_env(request: Request, difficulty: Optional[int] = None, seed: Optional[int] = None):
    """Resets the environment. Supports both GET and POST for validator flexibility."""
    try:
        # Check if there is a JSON body
        body = await request.json()
        if isinstance(body, dict):
            difficulty = body.get("difficulty", difficulty)
            seed = body.get("seed", seed)
    except Exception:
        # If no JSON body, difficulty and seed come from query params
        pass
        
    obs_str = env.reset(difficulty=difficulty, seed=seed)
    return {"observation": json.loads(obs_str)}

@app.get("/state")
def state_env():
    """Returns the current state without advancing the episode."""
    return {"observation": json.loads(env.state())}

@app.post("/step")
def step_env(payload: ActionRequest):
    """Executes a maintainer action and returns the reward."""
    next_obs_str, reward, done, info = env.step(payload.action)
    return {
        "observation": json.loads(next_obs_str),
        "reward": reward,
        "done": done,
        "info": info
    }

@app.get("/health")
def health():
    return {"status": "ok", "env": "GitHubMaintainerEnv"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
