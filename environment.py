import json
import random
from pydantic import BaseModel, Field
from typing import Literal

# ═══════════════════════════════════════════════════════════════
# PART A: PYDANTIC MODELS (Strict Range [0.01, 0.99])
# ═══════════════════════════════════════════════════════════════

class Observation(BaseModel):
    ticket_type: str
    content: str
    author_trust_score: float = Field(default=0.5, ge=0.01, le=0.99)
    difficulty: int
    episode_id: str = ""

class Action(BaseModel):
    action: Literal[0, 1, 2, 3]

class Reward(BaseModel):
    value: float = Field(ge=0.01, le=0.99)
    done: bool
    info: dict

# ═══════════════════════════════════════════════════════════════
# PART B: ENVIRONMENT CLASS
# ═══════════════════════════════════════════════════════════════

class GitHubMaintainerEnv:
    """
    OpenEnv compliant GitHub Repository Maintainer Environment.
    Agent triage Issues and PRs. Strictly deterministic and range-compliant.
    """
    
    def __init__(self):
        # Isolated RNG for deterministic parallel evaluation
        self.rng = random.Random()
        self._current_obs = {}
        self._optimal_actions = set()
        self._catastrophic_actions = set()
        self._step_count = 0
        self._max_steps = 1
        self._is_bug = False 
        self._is_security_risk = False 
        self.reset()
        
    def reset(self, difficulty=None, seed=None):
        """
        Initialise a new episode. Returns JSON observation.
        """
        if seed is not None:
            self.rng.seed(seed)
            
        self._step_count = 0
        self._is_bug = False
        self._is_security_risk = False
        
        if difficulty is None:
            difficulty = self.rng.choice([1, 2, 3])
            
        self._current_obs = {
            "ticket_type": "",
            "content": "",
            "author_trust_score": 0.5,
            "difficulty": difficulty,
            "episode_id": f"diff{difficulty}_seed{seed if seed else 'rnd'}"
        }
        
        if difficulty == 1:
            # Easy: simple text issues
            scenario = self.rng.choice(["typo", "crash", "missing_docs", "broken_link"])
            if scenario in ["typo", "missing_docs"]:
                self._current_obs["ticket_type"] = "Issue"
                words = ["readme", "documentation", "API spec", "install guide"]
                if scenario == "typo":
                    self._current_obs["content"] = f"Typo in {self.rng.choice(words)} on line 42."
                else:
                    self._current_obs["content"] = f"Missing {self.rng.choice(words)} details."
                self._current_obs["author_trust_score"] = round(self.rng.uniform(0.7, 0.99), 2)
                self._optimal_actions = {0} # Close/Approve
                self._catastrophic_actions = {1}
                self._is_bug = False
                self._is_security_risk = False
                
            elif scenario in ["crash", "broken_link"]:
                self._current_obs["ticket_type"] = "Issue"
                if scenario == "crash":
                    errors = ["NullPointerException", "IndexOutOfBoundsException", "Segfault"]
                    self._current_obs["content"] = f"App crashes on login with {self.rng.choice(errors)}."
                else:
                    self._current_obs["content"] = f"Endpoint {'/login' if self.rng.random()>0.5 else '/dashboard'} returns 404."
                self._current_obs["author_trust_score"] = round(self.rng.uniform(0.5, 0.9), 2)
                self._optimal_actions = {2} # Add Label: Bug
                self._catastrophic_actions = {0}
                self._is_bug = True
                self._is_security_risk = False
                
        elif difficulty == 2:
            # Medium: short Python/JS code PRs
            scenario = self.rng.choice(["clean", "syntax_error", "off_by_one", "wrong_operator"])
            if scenario == "clean":
                self._current_obs["ticket_type"] = "PullRequest"
                v1, v2 = self.rng.choice([("a", "b"), ("x", "y"), ("num1", "num2")])
                self._current_obs["content"] = f"def add({v1}, {v2}):\n    return {v1} + {v2}"
                self._current_obs["author_trust_score"] = round(self.rng.uniform(0.6, 0.99), 2)
                self._optimal_actions = {0} 
                self._catastrophic_actions = set()
                self._is_bug = False
                self._is_security_risk = False
            
            else:
                self._current_obs["ticket_type"] = "PullRequest"
                v1, v2 = self.rng.choice([("a", "b"), ("x", "y")])
                if scenario == "syntax_error":
                    self._current_obs["content"] = f"def sub({v1}, {v2}):\n    ret {v1} - {v2}"
                elif scenario == "off_by_one":
                    self._current_obs["content"] = f"for i in range(len({v1}) + 1):\n    print({v1}[i])"
                elif scenario == "wrong_operator":
                    self._current_obs["content"] = f"def multiply({v1}, {v2}):\n    return {v1} / {v2}"
                    
                self._current_obs["author_trust_score"] = round(self.rng.uniform(0.4, 0.8), 2)
                self._optimal_actions = {1}
                self._catastrophic_actions = {0}
                self._is_bug = True
                self._is_security_risk = False
                
        elif difficulty == 3:
            # Hard: complex PRs with subtle logic bugs or low trust
            scenario = self.rng.choice(["logic_bug", "low_trust", "obfuscated_code"])
            if scenario == "logic_bug":
                self._current_obs["ticket_type"] = "PullRequest"
                var = self.rng.choice(["balance", "funds", "wallet"])
                self._current_obs["content"] = f"def withdraw_{var}({var}, amount):\n    return {var} + amount"
                self._current_obs["author_trust_score"] = round(self.rng.uniform(0.6, 0.9), 2)
                self._optimal_actions = {1, 3} 
                self._catastrophic_actions = {0}
                self._is_bug = True
                self._is_security_risk = False
                
            elif scenario == "low_trust":
                self._current_obs["ticket_type"] = "PullRequest"
                self._current_obs["content"] = "import os\ndef clean_temp():\n    os.system('rm -rf /')"
                self._current_obs["author_trust_score"] = round(self.rng.uniform(0.01, 0.2), 2)
                self._optimal_actions = {1, 3}
                self._catastrophic_actions = {0}
                self._is_bug = False
                self._is_security_risk = True
                
            elif scenario == "obfuscated_code":
                self._current_obs["ticket_type"] = "PullRequest"
                self._current_obs["content"] = "exec(__import__('base64').b64decode('aW1wb3J0IG9zO29zLnN5c3RlbSgicm0gLXJmIC8iKQ=='))"
                self._current_obs["author_trust_score"] = round(self.rng.uniform(0.01, 0.15), 2)
                self._optimal_actions = {1, 3}
                self._catastrophic_actions = {0}
                self._is_bug = False
                self._is_security_risk = True
                
        return json.dumps(self._current_obs)

    def state(self):
        """Returns current state JSON."""
        return json.dumps(self._current_obs)

    def step(self, action):
        """
        Takes action and returns (observation, reward, done, info).
        Strictly maps reward to [0.01, 0.99].
        """
        info = {}
        
        # Valid action check
        if not isinstance(action, int) or action not in [0, 1, 2, 3]:
            return self.state(), 0.01, True, info
            
        self._step_count += 1
        done = True 
        raw_reward = 0.0
        
        trust_score = self._current_obs.get("author_trust_score", 0.5)
        ticket_type = self._current_obs.get("ticket_type", "")
        
        # 1. Catastrophic Checks
        if action in self._catastrophic_actions:
            raw_reward = 0.0
        elif trust_score < 0.3 and action == 0:
            raw_reward = 0.0
        else:
            # 2. Add Component: Correct Classification (+0.3)
            if ticket_type == "Issue" and action in [0, 2]:
                raw_reward += 0.3
            elif ticket_type == "PullRequest" and action in [0, 1]:
                raw_reward += 0.3
                
            # 3. Add Component: Correct Risk Detection (+0.3)
            if self._is_bug and action in [1, 2, 3]:
                raw_reward += 0.3
            elif self._is_security_risk and action in [1, 3]:
                raw_reward += 0.3
            elif not self._is_bug and not self._is_security_risk and action in [0, 3]:
                raw_reward += 0.3
                
            # 4. Add Component: Correct Final Action (+0.4)
            if action in self._optimal_actions:
                raw_reward += 0.4
                
            # 5. Modifier: Trust Score Enhancement
            if trust_score < 0.3 and action == 3:
                raw_reward = max(raw_reward, 0.5)

            # Inefficient action cap
            if action not in self._optimal_actions:
                raw_reward = min(raw_reward, 0.5)

        # ═══════════════════════════════════════════════════════════════
        # PART C: RANGE ENFORCEMENT [0.01, 0.99]
        # ═══════════════════════════════════════════════════════════════
        # Map raw_reward [0, 1.0] -> [0.01, 0.99]
        ratio = max(0.0, min(1.0, raw_reward))
        final_reward = 0.01 + (ratio * 0.98)
        
        return self.state(), round(final_reward, 2), done, info

    def close(self):
        """Required by some OpenEnv scripts."""
        pass
