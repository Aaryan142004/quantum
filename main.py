"""
Main entry point for FQIRL-UAV: trains and evaluates the UAV agent
"""

from rl.train_ppo import train_agent
from utils.eval import evaluate_agent

if __name__ == "__main__":
    print("🚀 Starting FQIRL-UAV Training...")
    train_agent()
    print("\n✅ Training complete. Starting Evaluation...")
    evaluate_agent()
    print("\n🎯 Process finished successfully!")
