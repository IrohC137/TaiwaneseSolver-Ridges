"""Command-line interface for training the Taiwanese Poker Solver."""

import argparse
import json
import os
from pathlib import Path
from typing import Optional
from taiwanese_poker_solver.trainer_double_board import create_double_board_trainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Taiwanese Poker Solver")
    parser.add_argument("--hands", type=int, required=True, 
                       help="Number of hands (episodes) to train for")
    parser.add_argument("--model-dir", type=str, default="models/double_board",
                       help="Directory to save/load models")
    parser.add_argument("--point-value", type=float, default=1.0,
                       help="Dollar value per point (default: 1.0)")
    
    args = parser.parse_args()
    
    # Create model directory if it doesn't exist
    os.makedirs(args.model_dir, exist_ok=True)
    
    # Load latest model if it exists
    latest_model_path = os.path.join(args.model_dir, "latest.json")
    trainer = load_latest_model(latest_model_path, args.point_value)
    
    # Run training
    for i in range(args.hands):
        trainer.train_episode()
        
        # Print progress every 1000 hands
        if (i + 1) % 1000 == 0:
            stats = trainer.get_stats()
            print(f"Hand {i + 1}:")
            print(f"  vs random: {stats['last_1000_avg_points']['random']:.2f} pts/hand " +
                  f"(${stats['last_1000_avg_dollars']['random']:.2f}/hand)")
            print(f"  vs high_card: {stats['last_1000_avg_points']['high_card']:.2f} pts/hand " +
                  f"(${stats['last_1000_avg_dollars']['high_card']:.2f}/hand)")
        
        # Save checkpoint every 50,000 hands
        if (i + 1) % 50000 == 0:
            save_model(trainer, args.model_dir, i + 1)
    
    # Save final model
    save_model(trainer, args.model_dir, args.hands)


def load_latest_model(model_dir: str, point_value: float) -> "DoubleBoardTrainer":
    """Load the latest model from the specified directory.
    
    Args:
        model_dir: Directory containing model files
        point_value: Dollar value per point
        
    Returns:
        DoubleBoardTrainer instance
    """
    latest_path = os.path.join(model_dir, "latest.json")
    if not os.path.exists(latest_path):
        # No existing model - create new trainer
        return create_double_board_trainer(point_value=point_value)
    
    # Load latest model
    with open(latest_path, "r") as f:
        latest_info = json.load(f)
    
    model_path = os.path.join(model_dir, latest_info["model_file"])
    with open(model_path, "r") as f:
        model_data = json.load(f)
    
    # Create trainer and load state
    trainer = create_double_board_trainer(point_value=point_value)
    trainer.trainer_core.Q = model_data["Q"]
    trainer.trainer_core.N_state = model_data["N_state"]
    trainer.trainer_core.N_pair = model_data["N_pair"]
    trainer.trainer_core.adaptive_stats = {
        state_key: {
            action_key: WelfordStats.from_dict(stats_dict)
            for action_key, stats_dict in action_stats.items()
        }
        for state_key, action_stats in model_data["adaptive_stats"].items()
    }
    
    return trainer


def save_model(trainer: "DoubleBoardTrainer", model_dir: str, episode: int) -> None:
    """Save the current model state.
    
    Args:
        trainer: Trainer instance to save
        model_dir: Directory to save model in
        episode: Current episode number
    """
    # Prepare model data
    model_data = {
        "Q": trainer.trainer_core.Q,
        "N_state": trainer.trainer_core.N_state,
        "N_pair": trainer.trainer_core.N_pair,
        "adaptive_stats": {
            state_key: {
                action_key: stats.to_dict()
                for action_key, stats in action_stats.items()
            }
            for state_key, action_stats in trainer.trainer_core.adaptive_stats.items()
        },
        "total_episodes": episode,
    }
    
    # Save model file
    model_filename = f"double_board_model_episode_{episode:09d}.json"
    model_path = os.path.join(model_dir, model_filename)
    with open(model_path, "w") as f:
        json.dump(model_data, f)
    
    # Update latest.json pointer
    latest_info = {"model_file": model_filename}
    latest_path = os.path.join(model_dir, "latest.json")
    with open(latest_path, "w") as f:
        json.dump(latest_info, f)


if __name__ == "__main__":
    main()