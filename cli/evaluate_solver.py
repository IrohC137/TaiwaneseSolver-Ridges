"""Command-line interface for evaluating the Taiwanese Poker Solver."""

import argparse
import json
import os
import csv
from datetime import datetime
from typing import List, Dict, Tuple
from taiwanese_poker_solver.trainer_double_board import create_double_board_trainer
from taiwanese_poker_solver.baselines import create_baseline
from taiwanese_poker_solver.scoring import DoubleBoardScore
from taiwanese_poker_solver.deck import CardDealer


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the Taiwanese Poker Solver")
    parser.add_argument("--games", type=int, default=5000,
                       help="Number of games to evaluate (default: 5000)")
    parser.add_argument("--model-dir", type=str, default="models/double_board",
                       help="Directory containing the model to evaluate")
    parser.add_argument("--point-value", type=float, default=10.0,
                       help="Dollar value per point for reporting (default: 10.0)")
    parser.add_argument("--output-csv", type=str, default="reports/double_board_model_performance.csv",
                       help="CSV file to append evaluation results")
    
    args = parser.parse_args()
    
    # Create reports directory if it doesn't exist
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    
    # Load the model
    trainer = load_model(args.model_dir, args.point_value)
    
    # Evaluate against each baseline
    results = {}
    for baseline_name in ["random", "high_card"]:
        print(f"\nEvaluating against {baseline_name} baseline...")
        results[baseline_name] = evaluate_baseline(trainer, baseline_name, args.games)
        
        # Print results
        print_results(results[baseline_name], baseline_name, args.point_value)
    
    # Save results to CSV
    save_results_to_csv(results, trainer, args.output_csv, args.point_value)


def load_model(model_dir: str, point_value: float) -> "DoubleBoardTrainer":
    """Load the latest model from the specified directory.
    
    Args:
        model_dir: Directory containing model files
        point_value: Dollar value per point
        
    Returns:
        DoubleBoardTrainer instance
    """
    latest_path = os.path.join(model_dir, "latest.json")
    if not os.path.exists(latest_path):
        raise FileNotFoundError(f"No model found in {model_dir}")
    
    # Load latest model info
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
    
    return trainer


def evaluate_baseline(trainer: "DoubleBoardTrainer", baseline_name: str, num_games: int) -> Dict[str, float]:
    """Evaluate the solver against a specific baseline.
    
    Args:
        trainer: Trained solver
        baseline_name: Name of baseline to evaluate against
        num_games: Number of games to play
        
    Returns:
        Dictionary of evaluation results
    """
    baseline = create_baseline(baseline_name)
    scorer = DoubleBoardScore()
    dealer = CardDealer()
    
    # Statistics
    total_points = 0.0
    total_dollars = 0.0
    wins = 0
    ties = 0
    losses = 0
    point_history = []
    
    for _ in range(num_games):
        # Deal cards
        solver_cards, opponent_cards, board_a, board_b = dealer.deal_double_board_game()
        
        # Get solver's arrangement (pure exploitation)
        state_key = trainer.trainer_core.get_state_key(solver_cards)
        candidates = trainer.trainer_core.action_encoder.generate_candidates(solver_cards)
        
        # Choose action with highest Q-value (no exploration)
        best_action = None
        best_q = float("-inf")
        
        for candidate in candidates:
            action_key = trainer.trainer_core.get_action_key(candidate)
            q_value = trainer.trainer_core.Q[state_key][action_key]
            if q_value > best_q:
                best_q = q_value
                best_action = candidate
        
        if best_action is None:
            best_action = candidates[0]  # Fallback
        
        # Get opponent's arrangement
        opponent_arrangement = baseline.choose_arrangement(opponent_cards)
        
        # Score the game
        solver_points, opponent_points = scorer.score_double_board(
            best_action, opponent_arrangement, board_a, board_b
        )
        
        net_points = solver_points - opponent_points
        total_points += net_points
        point_history.append(net_points)
        
        # Count wins/ties/losses
        if net_points > 0:
            wins += 1
        elif net_points == 0:
            ties += 1
        else:
            losses += 1
    
    # Calculate statistics
    total_games = wins + ties + losses
    win_rate = wins / total_games
    tie_rate = ties / total_games
    loss_rate = losses / total_games
    
    avg_points_per_hand = total_points / num_games
    avg_dollars_per_hand = avg_points_per_hand * trainer.point_value
    avg_dollars_per_100_hands = avg_dollars_per_hand * 100
    
    # Calculate confidence intervals
    points_std = (sum((p - avg_points_per_hand) ** 2 for p in point_history) / num_games) ** 0.5
    points_ci = 1.96 * points_std / (num_games ** 0.5)  # 95% CI
    
    return {
        "win_rate": win_rate,
        "tie_rate": tie_rate,
        "loss_rate": loss_rate,
        "avg_points_per_hand": avg_points_per_hand,
        "avg_dollars_per_hand": avg_dollars_per_hand,
        "avg_dollars_per_100_hands": avg_dollars_per_100_hands,
        "points_ci": points_ci,
        "dollars_ci": points_ci * trainer.point_value,
    }


def print_results(results: Dict[str, float], baseline_name: str, point_value: float) -> None:
    """Print evaluation results in a user-friendly format.
    
    Args:
        results: Evaluation results dictionary
        baseline_name: Name of baseline evaluated against
        point_value: Dollar value per point
    """
    print(f"\n=== Results vs {baseline_name} baseline ===")
    print(f"Win rate: {results['win_rate']:.1%} ({results['win_rate']*100:.1f}%)")
    print(f"Tie rate: {results['tie_rate']:.1%} ({results['tie_rate']*100:.1f}%)")
    print(f"Loss rate: {results['loss_rate']:.1%} ({results['loss_rate']*100:.1f}%)")
    print(f"\nExpected Value (EV):")
    print(f"  {results['avg_points_per_hand']:+.2f} points per hand")
    print(f"  {results['avg_dollars_per_hand']:+.2f} dollars per hand at ${point_value}/point")
    print(f"  {results['avg_dollars_per_100_hands']:+.2f} dollars per 100 hands")
    print(f"\n95% Confidence Intervals:")
    print(f"  Points: ±{results['points_ci']:.3f} per hand")
    print(f"  Dollars: ±{results['dollars_ci']:.3f} per hand")


def save_results_to_csv(results: Dict[str, Dict[str, float]], trainer: "DoubleBoardTrainer", 
                       output_csv: str, point_value: float) -> None:
    """Save evaluation results to CSV file.
    
    Args:
        results: Results for each baseline
        trainer: Trained solver instance
        output_csv: Path to CSV file
        point_value: Dollar value per point
    """
    # Prepare row data
    row = {
        "timestamp": datetime.now().isoformat(),
        "total_episodes": trainer.stats["total_episodes"],
        "q_table_states": len(trainer.trainer_core.Q),
        "q_table_pairs": sum(len(actions) for actions in trainer.trainer_core.Q.values()),
    }
    
    # Add results for each baseline
    for baseline_name, baseline_results in results.items():
        prefix = f"{baseline_name}_"
        row.update({
            f"{prefix}win_rate": baseline_results["win_rate"],
            f"{prefix}tie_rate": baseline_results["tie_rate"],
            f"{prefix}loss_rate": baseline_results["loss_rate"],
            f"{prefix}avg_points_per_hand": baseline_results["avg_points_per_hand"],
            f"{prefix}avg_dollars_per_hand": baseline_results["avg_dollars_per_hand"],
            f"{prefix}avg_dollars_per_100_hands": baseline_results["avg_dollars_per_100_hands"],
            f"{prefix}points_ci": baseline_results["points_ci"],
            f"{prefix}dollars_ci": baseline_results["dollars_ci"],
        })
    
    # Write to CSV
    file_exists = os.path.exists(output_csv)
    with open(output_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        
        if not file_exists:
            writer.writeheader()
        
        writer.writerow(row)
    
    print(f"\nResults saved to {output_csv}")


if __name__ == "__main__":
    main()