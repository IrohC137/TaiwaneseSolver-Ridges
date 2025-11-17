"""High-level double-board trainer for Taiwanese Poker Solver."""

from typing import List, Dict, Tuple
import random
import math
from collections import defaultdict
from .trainer_core import TrainerCore
from .baselines import BaselineStrategy, create_baseline
from .scoring import DoubleBoardScore
from .deck import CardDealer


class DoubleBoardTrainer:
    """High-level trainer implementing double-board training loop."""
    
    def __init__(self, trainer_core: TrainerCore, 
                 num_candidates: int = 20, 
                 num_boards: int = 20,
                 point_value: float = 1.0):
        """Initialize double-board trainer.
        
        Args:
            trainer_core: Core trainer instance
            num_candidates: Number of candidate arrangements to generate
            num_boards: Number of double-board samples per episode
            point_value: Dollar value per point
        """
        self.trainer_core = trainer_core
        self.num_candidates = num_candidates
        self.num_boards = num_boards
        self.point_value = point_value
        
        # Create baseline opponents
        self.random_baseline = create_baseline("random")
        self.high_card_baseline = create_baseline("high_card")
        
        # Create scorer
        self.scorer = DoubleBoardScore()
        
        # Create card dealer
        self.dealer = CardDealer()
        
        # Training statistics
        self.stats = {
            "total_episodes": 0,
            "total_points": defaultdict(float),
            "total_dollars": defaultdict(float),
            "last_1000_points": defaultdict(list),
        }
    
    def train_episode(self) -> None:
        """Run one training episode."""
        # Deal cards
        solver_cards, opponent_cards, board_a, board_b = self.dealer.deal_double_board_game()
        
        # Get state key
        state_key = self.trainer_core.get_state_key(solver_cards)
        
        # Generate candidate arrangements
        candidates = self.trainer_core.action_encoder.generate_candidates(solver_cards)
        
        # Sequential halving
        finalists = self._sequential_halving(candidates, solver_cards, opponent_cards)
        
        # Choose final action using UCB
        final_action = self.trainer_core.choose_action(state_key, finalists)
        action_key = self.trainer_core.get_action_key(final_action)
        
        # Evaluate against both baselines
        reward_random = self._evaluate_arrangement(final_action, solver_cards, opponent_cards, 
                                                  board_a, board_b, self.random_baseline)
        reward_high_card = self._evaluate_arrangement(final_action, solver_cards, opponent_cards, 
                                                     board_a, board_b, self.high_card_baseline)
        
        # Use average reward for training
        reward = 0.5 * (reward_random + reward_high_card)
        
        # Update Q-table
        self.trainer_core.update_q_table(state_key, action_key, reward)
        
        # Update statistics
        self._update_stats(reward_random, reward_high_card)
        
        # Increment episode count
        self.stats["total_episodes"] += 1
    
    def _sequential_halving(self, candidates: List[Dict[str, List[Card]]], 
                           solver_cards: List[Card], opponent_cards: List[Card]) -> List[Dict[str, List[Card]]]:
        """Run sequential halving to narrow down candidates.
        
        Args:
            candidates: List of candidate arrangements
            solver_cards: Solver's cards
            opponent_cards: Opponent's cards
            
        Returns:
            List of finalist arrangements
        """
        current_candidates = candidates
        remaining_boards = self.num_boards
        
        while len(current_candidates) > 1 and remaining_boards > 0:
            # Determine number of boards for this round
            boards_per_candidate = max(1, remaining_boards // len(current_candidates))
            
            # Evaluate each candidate
            candidate_scores = []
            for candidate in current_candidates:
                # Sample boards
                boards = self.dealer.deal_boards_from_remaining(boards_per_candidate * 2)
                
                # Evaluate against both baselines
                reward_random = self._evaluate_arrangement(candidate, solver_cards, opponent_cards, 
                                                          boards[0], boards[1], self.random_baseline)
                reward_high_card = self._evaluate_arrangement(candidate, solver_cards, opponent_cards, 
                                                             boards[0], boards[1], self.high_card_baseline)
                
                # Use average reward
                reward = 0.5 * (reward_random + reward_high_card)
                candidate_scores.append(reward)
                
                remaining_boards -= boards_per_candidate
            
            # Keep top half of candidates
            num_to_keep = max(1, len(current_candidates) // 2)
            top_indices = sorted(range(len(candidate_scores)), 
                                key=lambda i: candidate_scores[i], 
                                reverse=True)[:num_to_keep]
            current_candidates = [current_candidates[i] for i in top_indices]
        
        return current_candidates
    
    def _evaluate_arrangement(self, arrangement: Dict[str, List[Card]], 
                             solver_cards: List[Card], opponent_cards: List[Card], 
                             board_a: List[Card], board_b: List[Card], 
                             baseline: BaselineStrategy) -> float:
        """Evaluate an arrangement against a baseline opponent.
        
        Args:
            arrangement: Solver's arrangement
            solver_cards: Solver's cards
            opponent_cards: Opponent's cards
            board_a: First board
            board_b: Second board
            baseline: Baseline strategy to evaluate against
            
        Returns:
            Net points for solver
        """
        # Get opponent's arrangement
        opponent_arrangement = baseline.choose_arrangement(opponent_cards)
        
        # Score the double board
        solver_points, opponent_points = self.scorer.score_double_board(
            arrangement, opponent_arrangement, board_a, board_b
        )
        
        return solver_points - opponent_points
    
    def _update_stats(self, reward_random: float, reward_high_card: float) -> None:
        """Update training statistics.
        
        Args:
            reward_random: Net points vs random baseline
            reward_high_card: Net points vs high-card baseline
        """
        # Update totals
        self.stats["total_points"]["random"] += reward_random
        self.stats["total_points"]["high_card"] += reward_high_card
        
        self.stats["total_dollars"]["random"] += reward_random * self.point_value
        self.stats["total_dollars"]["high_card"] += reward_high_card * self.point_value
        
        # Update last 1000 points
        self.stats["last_1000_points"]["random"].append(reward_random)
        self.stats["last_1000_points"]["high_card"].append(reward_high_card)
        
        if len(self.stats["last_1000_points"]["random"]) > 1000:
            self.stats["last_1000_points"]["random"].pop(0)
            self.stats["last_1000_points"]["high_card"].pop(0)
    
    def get_stats(self) -> Dict[str, any]:
        """Get current training statistics.
        
        Returns:
            Dictionary of training statistics
        """
        stats = self.stats.copy()
        
        # Calculate averages for last 1000 points
        stats["last_1000_avg_points"] = {
            "random": sum(stats["last_1000_points"]["random"]) / len(stats["last_1000_points"]["random"]),
            "high_card": sum(stats["last_1000_points"]["high_card"]) / len(stats["last_1000_points"]["high_card"]),
        }
        
        stats["last_1000_avg_dollars"] = {
            "random": stats["last_1000_avg_points"]["random"] * self.point_value,
            "high_card": stats["last_1000_avg_points"]["high_card"] * self.point_value,
        }
        
        return stats


def create_double_board_trainer(trainer_core: Optional[TrainerCore] = None, 
                               num_candidates: int = 20, 
                               num_boards: int = 20,
                               point_value: float = 1.0) -> DoubleBoardTrainer:
    """Factory function to create a new double-board trainer."""
    if trainer_core is None:
        trainer_core = TrainerCore()
    return DoubleBoardTrainer(trainer_core, num_candidates, num_boards, point_value)