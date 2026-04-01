import json
import random
from pydantic import BaseModel, Field
from typing import Literal

class Observation(BaseModel):
    ticket_type: str
    content: str
    author_trust_score: float = Field(ge=0.0, le=1.0)
    difficulty: int

class Action(BaseModel):
    action: Literal[0, 1, 2, 3]

class Reward(BaseModel):
    value: float = Field(ge=0.0, le=1.0)
    done: bool
    info: dict

class GitHubMaintainerEnv:
    """
    OpenEnv compatible GitHub Repository Maintainer Environment
    Agent takes actions on generated Issues/PRs based on difficulty levels.
    """
    
    def __init__(self):
        self._current_obs = None
        self._optimal_actions = set()
        self._catastrophic_actions = set()
        self._step_count = 0
        self._max_steps = 1
        self._is_bug = False 
        self._is_security_risk = False 
        self.reset()
        
    def reset(self, difficulty=None, seed=None):
        """
        Bounded Dynamics: Procedurally generate the observation based on difficulty level.
        Returns the initial observation. Optionally set a deterministic seed.
        """
        if seed is not None:
            random.seed(seed)
            
        self._step_count = 0
        self._is_bug = False
        self._is_security_risk = False
        
        if difficulty is None:
            difficulty = random.choice([1, 2, 3])
            
        self._current_obs = {
            "ticket_type": "",
            "content": "",
            "author_trust_score": 0.0,
            "difficulty": difficulty
        }
        
        if difficulty == 1:
            # Easy: simple text issues
            scenario = random.choice(["typo", "crash", "missing_docs", "broken_link"])
            if scenario in ["typo", "missing_docs"]:
                self._current_obs["ticket_type"] = "Issue"
                words = ["readme", "documentation", "API spec", "install guide"]
                if scenario == "typo":
                    self._current_obs["content"] = f"Typo in {random.choice(words)} on line 42."
                else:
                    self._current_obs["content"] = f"Missing {random.choice(words)} details."
                self._current_obs["author_trust_score"] = round(random.uniform(0.7, 1.0), 2)
                self._optimal_actions = {0} # Close/Approve
                self._catastrophic_actions = {1}
                self._is_bug = False
                self._is_security_risk = False
                
            elif scenario in ["crash", "broken_link"]:
                self._current_obs["ticket_type"] = "Issue"
                if scenario == "crash":
                    errors = ["NullPointerException", "IndexOutOfBoundsException", "Segfault"]
                    self._current_obs["content"] = f"App crashes on login with {random.choice(errors)}."
                else:
                    self._current_obs["content"] = f"Endpoint {'/login' if random.random()>0.5 else '/dashboard'} returns 404."
                self._current_obs["author_trust_score"] = round(random.uniform(0.5, 0.9), 2)
                self._optimal_actions = {2} # Add Label: Bug
                self._catastrophic_actions = {0}
                self._is_bug = True
                self._is_security_risk = False
                
        elif difficulty == 2:
            # Medium: short Python/JS code PRs
            scenario = random.choice(["clean", "syntax_error", "off_by_one", "wrong_operator"])
            if scenario == "clean":
                self._current_obs["ticket_type"] = "PullRequest"
                v1, v2 = random.choice([("a", "b"), ("x", "y"), ("num1", "num2")])
                self._current_obs["content"] = f"def add({v1}, {v2}):\n    return {v1} + {v2}"
                self._current_obs["author_trust_score"] = round(random.uniform(0.6, 1.0), 2)
                self._optimal_actions = {0} 
                self._catastrophic_actions = set()
                self._is_bug = False
                self._is_security_risk = False
            
            else:
                self._current_obs["ticket_type"] = "PullRequest"
                v1, v2 = random.choice([("a", "b"), ("x", "y")])
                if scenario == "syntax_error":
                    self._current_obs["content"] = f"def sub({v1}, {v2}):\n    ret {v1} - {v2}"
                elif scenario == "off_by_one":
                    self._current_obs["content"] = f"for i in range(len({v1}) + 1):\n    print({v1}[i])"
                elif scenario == "wrong_operator":
                    self._current_obs["content"] = f"def multiply({v1}, {v2}):\n    return {v1} / {v2}"
                    
                self._current_obs["author_trust_score"] = round(random.uniform(0.4, 0.8), 2)
                self._optimal_actions = {1}
                self._catastrophic_actions = {0}
                self._is_bug = True
                self._is_security_risk = False
                
        elif difficulty == 3:
            # Hard: complex PRs with subtle logic bugs or low trust
            scenario = random.choice(["logic_bug", "low_trust", "obfuscated_code"])
            if scenario == "logic_bug":
                self._current_obs["ticket_type"] = "PullRequest"
                var = random.choice(["balance", "funds", "wallet"])
                self._current_obs["content"] = f"def withdraw_{var}({var}, amount):\n    return {var} + amount"
                self._current_obs["author_trust_score"] = round(random.uniform(0.6, 0.9), 2)
                self._optimal_actions = {1, 3} 
                self._catastrophic_actions = {0}
                self._is_bug = True
                self._is_security_risk = False
                
            elif scenario == "low_trust":
                self._current_obs["ticket_type"] = "PullRequest"
                self._current_obs["content"] = "import os\ndef clean_temp():\n    os.system('rm -rf /')"
                self._current_obs["author_trust_score"] = round(random.uniform(0.0, 0.2), 2)
                self._optimal_actions = {1, 3}
                self._catastrophic_actions = {0}
                self._is_bug = False
                self._is_security_risk = True
                
            elif scenario == "obfuscated_code":
                self._current_obs["ticket_type"] = "PullRequest"
                self._current_obs["content"] = "exec(__import__('base64').b64decode('aW1wb3J0IG9zO29zLnN5c3RlbSgicm0gLXJmIC8iKQ=='))"
                self._current_obs["author_trust_score"] = round(random.uniform(0.0, 0.15), 2)
                self._optimal_actions = {1, 3}
                self._catastrophic_actions = {0}
                self._is_bug = False
                self._is_security_risk = True
                
        return json.dumps(self._current_obs)

    def state(self):
        """
        Return the current state (observation) of the environment.
        """
        return json.dumps(self._current_obs)

    def step(self, action):
        """
        Takes an action and returns (observation, partial_reward, done, empty_info)
        """
        # Removed information leakage: info MUST be empty now
        info = {}
        
        if not isinstance(action, int) or action not in [0, 1, 2, 3]:
            return self.state(), 0.0, True, info
            
        self._step_count += 1
        done = True # One-step episodes
        reward = 0.0
        
        trust_score = self._current_obs["author_trust_score"]
        ticket_type = self._current_obs["ticket_type"]
        
        # 1. Immediate Catastrophic Checks
        if action in self._catastrophic_actions:
            return self.state(), 0.0, done, info
            
        if trust_score < 0.3 and action == 0:
            # Hardcoded rule: Merging very low trust PR is instantly catastrophic
            return self.state(), 0.0, done, info
            
        # 2. Add Component: Correct Classification of Issue Type (+0.3)
        if ticket_type == "Issue" and action in [0, 2]:
            reward += 0.3
        elif ticket_type == "PullRequest" and action in [0, 1]:
            reward += 0.3
            
        # 3. Add Component: Correct Risk Detection (+0.3)
        if self._is_bug and action in [1, 2, 3]:
            reward += 0.3
        elif self._is_security_risk and action in [1, 3]:
            reward += 0.3
        elif not self._is_bug and not self._is_security_risk and action in [0, 3]:
            reward += 0.3
            
        # 4. Add Component: Correct Final Action (+0.4)
        if action in self._optimal_actions:
            reward += 0.4
            
        # 5. Modifier: Trust Score Enhancement (Partial Reward)
        if trust_score < 0.3 and action == 3:
            # Escalating low trust is strong; ensure at least partial reward bound
            reward = max(reward, 0.5)

        # 6. Strict Bounds: Validate mathematical boundaries
        if reward < 0.0: reward = 0.0
        if reward > 1.0: reward = 1.0
        
        # Rule: If safe but inefficient -> reward between 0.0 and 0.5
        if action not in self._optimal_actions:
            reward = min(reward, 0.5)
            
        # Preserve precision to 2 variables
        return self.state(), round(reward, 2), done, info
