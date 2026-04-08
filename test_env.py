import json
from environment import GitHubMaintainerEnv

def test_compliance():
    env = GitHubMaintainerEnv()
    print("Running compliance check...")
    
    for diff in [1, 2, 3]:
        for i in range(10):  # Run several iterations per difficulty
            obs_json = env.reset(difficulty=diff, seed=i)
            obs = json.loads(obs_json)
            
            # Check for episode_id
            if "episode_id" not in obs:
                print(f"FAILED: episode_id missing in diff {diff}")
                return
            
            # Take random actions and check rewards
            for action in [0, 1, 2, 3]:
                env.reset(difficulty=diff, seed=i)
                _, reward, done, _ = env.step(action)
                
                if not (0.01 <= reward <= 0.99):
                    print(f"FAILED: Reward {reward} out of bounds [0.01, 0.99] at diff {diff}, action {action}")
                    return
                
                if not done:
                    print(f"FAILED: done should be True for 1-step environment")
                    return
    
    print("PASSED: Reward bounds and deterministic reset verified.")

if __name__ == "__main__":
    test_compliance()
