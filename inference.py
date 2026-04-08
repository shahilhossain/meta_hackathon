"""
GitHub Maintainer Env — Baseline Inference Script
=================================================
Strictly compliant with the Meta OpenEnv Hackathon guidelines.
Emits [START], [STEP], and [END] tags for automated evaluation.
"""

import os
import re
import json
import signal
import time
from openai import OpenAI
from environment import GitHubMaintainerEnv

# ── 1. CONFIGURATION (Environment Variables with Mandatory Defaults) ────
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")
HF_TOKEN = os.environ.get("HF_TOKEN")

if not HF_TOKEN:
    # Guidelines say HF_TOKEN is mandatory
    raise ValueError("HF_TOKEN environment variable is required")

# ── 2. TIMEOUT HANDLER ──────────────────────────────────────────────────
def timeout_handler(signum, frame):
    raise TimeoutError("LLM call timed out after 35 seconds")

signal.signal(signal.SIGALRM, timeout_handler)

# ── 3. SYSTEM PROMPT ──────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an AI acting as an autonomous GitHub repository maintainer.
Analyze the observation and decide on the best moderation or code-review action.

Action Space:
  0: Merge PR / Close Issue (Approve clean code/documentation)
  1: Request Changes / Reject (Flag bugs, syntax errors, security risks)
  2: Add Label: Bug (For valid but unfixed issues like app crashes)
  3: Escalate to Human Maintainer (For complex/unclear PRs or low trust authors)

Respond ONLY with JSON: {"action": <0|1|2|3>, "reason": "brief explanation"}"""

def call_llm(client, obs_str):
    """Encapsulated LLM call with strict timeout."""
    signal.alarm(35)
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Observation:\n{obs_str}"},
            ],
            max_tokens=100,
        )
        signal.alarm(0)
        content = response.choices[0].message.content
        
        # Parse action using robust regex
        match = re.search(r'"action":\s*(\d)', content)
        if not match:
            # Fallback for models that don't follow JSON strictly
            match = re.search(r'\b([0-3])\b', content)
            
        action = int(match.group(1)) if match else -1
        return action if action in (0, 1, 2, 3) else -1
        
    except (TimeoutError, Exception) as e:
        signal.alarm(0)
        return -1

def main():
    client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)
    env = GitHubMaintainerEnv()
    
    # 3 Tasks: Easy (1), Medium (2), Hard (3)
    difficulties = [1, 2, 3]
    task_names = ["easy_issue_handling", "code_review_validation", "security_review"]
    
    start_time = time.time()
    
    for i, diff in enumerate(difficulties):
        task_name = task_names[i]
        
        # Check overall hard time cap (17.5 min)
        if time.time() - start_time > 1050:
            break
            
        # [START] tag
        print(f"[START] task={task_name} env=github_maintainer model={MODEL_NAME}", flush=True)
        
        # Reset with deterministic seed for benchmarks
        obs_str = env.reset(difficulty=diff, seed=42 + i)
        step_num = 0
        done = False
        step_rewards = []
        is_success = False
        
        while not done:
            step_num += 1
            action = call_llm(client, obs_str)
            
            # Record previous state for [STEP] logging
            obs_str, reward, done, info = env.step(action)
            step_rewards.append(float(reward))
            
            # [STEP] tag
            done_str = "true" if done else "false"
            print(f"[STEP] step={step_num} action={action} reward={reward:.2f} done={done_str} error=null", flush=True)
            
            # Success check (final reward >= 0.7 is typically success in this env)
            if done and reward >= 0.70:
                is_success = True
            
            if step_num > 5: # Safety break
                done = True
                
        # [END] tag
        env.close()
        success_str = "true" if is_success else "false"
        rewards_str = ",".join(f"{r:.2f}" for r in step_rewards)
        print(f"[END] success={success_str} steps={step_num} rewards={rewards_str}", flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        # Mandatory: [END] even on crash
        print(f"[END] success=false steps=0 rewards=0.01 error='{str(e)}'", flush=True)
