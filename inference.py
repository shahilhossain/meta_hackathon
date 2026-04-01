import os
import re as _re
import json
from openai import OpenAI
from environment import GitHubMaintainerEnv

def main():
    """
    Main testing loop for the GitHub Repository Maintainer OpenEnv.
    Runs an agent against three difficulty levels over a strictly compliant OpenAI API format.
    """
    
    # Strict Environment Variable Loading
    API_BASE_URL = os.getenv("API_BASE_URL")
    MODEL_NAME = os.getenv("MODEL_NAME")
    HF_TOKEN = os.getenv("HF_TOKEN")
    
    if not API_BASE_URL or not MODEL_NAME or not HF_TOKEN:
        raise ValueError(
            "Missing essential environment variables: 'API_BASE_URL', 'MODEL_NAME', or 'HF_TOKEN'. "
            "Please ensure they are explicitly set before running the script."
        )
    
    # Initialize Strict Client Configuration
    client = OpenAI(
        base_url=API_BASE_URL,
        api_key=HF_TOKEN
    )
    env = GitHubMaintainerEnv()
    
    # We will test over exactly 3 episodes, mapped sequentially to difficulties 1, 2, 3
    difficulties = [1, 2, 3]
    episodes = len(difficulties)
    
    print("=== GitHub Maintainer Agent Evaluation ===")
    
    for episode in range(episodes):
        diff = difficulties[episode]
        print(f"\n--- Episode {episode + 1} | Difficulty: {diff} ---")
        
        # 1. Bounded Dynamics: Reset environment with specific difficulty
        obs_str = env.reset(difficulty=diff, seed=42)
        parsed_obs = json.loads(obs_str)
        print(f"Observation:\n{json.dumps(parsed_obs, indent=2)}")
        
        # 2. Instruct the LLM Agent
        # Provide the full role layout and explicitly ask for JSON output
        system_prompt = (
            "You are an AI acting as an autonomous GitHub repository maintainer.\n"
            "Your task is to review the observation data (ticket_type, content, author_trust_score, difficulty) "
            "and decide on the best open-source moderation or code-review action.\n\n"
            "Action Space:\n"
            "0: Merge PR / Close Issue (Approve clean, good code/issues)\n"
            "1: Request Changes / Reject (Flag syntax errors, malicious code, strict logic bugs)\n"
            "2: Add Label: Bug (For valid but unfixed issues like app crashes)\n"
            "3: Escalate to Human Maintainer (For complex/risky but unclear PRs, or very low trust authors)\n\n"
            "Respond ONLY with a JSON strictly containing a single integer under the key 'action'. "
            "Example: {\"action\": 0}"
        )
        
        user_prompt = f"Here is the issue/pull request observation:\n{obs_str}"
        
        print(f"\nAgent Thinking ({MODEL_NAME})...")
        try:
            # Query the endpoint maintaining strict OpenAI structure
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ]
            )
            
            agent_response = response.choices[0].message.content
            print(f"Raw Agent Output: {agent_response}")
            
            # 3. Parse output safely using regex for broader model compatibility
            match = _re.search(r'\b([0-3])\b', agent_response)
            action = int(match.group(1)) if match else -1
                
        except Exception as e:
            # Handle edge cases where the bot hallucinates invalid JSON or throws network error
            print(f"Agent edgecase: Failed to return valid JSON or threw error: {e}")
            action = -1 # Feeding invalid action to the env 
            
        print(f"Parsed Action Decision: {action}")
            
        # 4. The Reward Function: Step the environment
        next_obs, reward, done, info = env.step(action)
        
        print(f"\nReward Granted: {reward}")
        if reward == 1.0:
            print("Eval: Optimal Action Taken! +1.0 ✅")
        elif reward == 0.0:
            print("Eval: Catastrophic / Invalid Action. 0.0 ❌")
        else:
            print(f"Eval: Safe but Inefficient Action Taken. {reward} ⚠️")
            
        print(f"Environment Info: {info}")
        
    print("\n=== Evaluation Complete ===")

if __name__ == "__main__":
    main()
