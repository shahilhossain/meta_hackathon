from fastapi import FastAPI
from pydantic import BaseModel
from environment import GitHubMaintainerEnv
import json
from typing import Optional

app = FastAPI(title="GitHub Maintainer Env API")
env = GitHubMaintainerEnv()

class ActionRequest(BaseModel):
    action: int

@app.get("/reset")
def reset_env(difficulty: Optional[int] = None, seed: Optional[int] = None):
    # Triggers OpenEnv Bounded Dynamics 
    obs_str = env.reset(difficulty=difficulty, seed=seed)
    return {"observation": json.loads(obs_str)}

@app.get("/state")
def state_env():
    return {"observation": json.loads(env.state())}

@app.post("/step")
def step_env(payload: ActionRequest):
    # Pipes integers to OpenEnv grading system
    next_obs_str, reward, done, info = env.step(payload.action)
    return {
        "observation": json.loads(next_obs_str),
        "reward": reward,
        "done": done,
        "info": info
    }
