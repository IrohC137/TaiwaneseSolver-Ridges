"""Core contextual bandit trainer for Taiwanese Poker Solver."""

from typing import Dict, Tuple, Optional
import math
import random
from collections import defaultdict
from .state_encoder import StateEncoder
from .action_encoder import ActionEncoder
from .baselines import BaselineStrategy


class WelfordStats:
    """Welford's online algorithm for mean and variance."""
    
    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.M2 = 0.0
    
    def update(self, x: float) -> None:
        """Update statistics with new sample."""
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.M2 += delta * delta2
    
    @property
    def variance(self) -> float:
        """Calculate sample variance."""
        if self.n < 2:
            return 0.0
        return self.M2 / (self.n - 1)
    
    @property
    def sigma(self) -> float:
        """Calculate standard deviation."""
        return math.sqrt(self.variance)


class TrainerCore:
    """Core contextual bandit trainer implementing learning loop."""
    
    def __init__(self, ucb_c: float = 1.0, target_error: float = 0.1, 
                 k_min: int = 10, k_max: int = 100):
        """Initialize trainer core.
        
        Args:
            ucb_c: Exploration parameter for UCB
            target_error: Target error for adaptive sampling
            k_min: Minimum number of samples per (state, action)
            k_max: Maximum number of samples per (state, action)
        """
        self.ucb_c = ucb_c
        self.target_error = target_error
        self.k_min = k_min
        self.k_max = k_max
        
        # Q-table: Q[state_key][action_key] = estimated EV
        self.Q: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        
        # Visit counts
        self.N_state: Dict[str, int] = defaultdict(int)
        self.N_pair: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        
        # Adaptive sampling stats
        self.adaptive_stats: Dict[str, Dict[str, WelfordStats]] = defaultdict(lambda: defaultdict(WelfordStats))
        
        # Encoders
        self.state_encoder = StateEncoder()
        self.action_encoder = ActionEncoder()
    
    def choose_action(self, state_key: str, candidates: List[Dict[str, List[Card]]]) -> Dict[str, List[Card]]:
        """Choose action using UCB selection.
        
        Args:
            state_key: Current state key
            candidates: List of candidate arrangements
            
        Returns:
            Selected arrangement
        """
        if not candidates:
            raise ValueError("No candidate actions provided")
        
        # Calculate UCB scores
        ucb_scores = []
        for candidate in candidates:
            action_key = self.action_encoder.encode_action(candidate)
            
            # UCB = Q + c * sqrt(ln(N_state) / N_pair)
            if self.N_pair[state_key][action_key] == 0:
                # Unseen action - give it maximum score
                ucb_score = float("inf")
            else:
                exploration = self.ucb_c * math.sqrt(
                    math.log(self.N_state[state_key]) / self.N_pair[state_key][action_key]
                )
                ucb_score = self.Q[state_key][action_key] + exploration
            
            ucb_scores.append(ucb_score)
        
        # Choose action with highest UCB score
        max_score = max(ucb_scores)
        best_idx = ucb_scores.index(max_score)
        return candidates[best_idx]
    
    def update_q_table(self, state_key: str, action_key: str, reward: float) -> None:
        """Update Q-table with new reward.
        
        Args:
            state_key: State key
            action_key: Action key
            reward: Observed reward
        """
        # Update visit counts
        self.N_state[state_key] += 1
        self.N_pair[state_key][action_key] += 1
        
        # Update adaptive sampling stats
        self.adaptive_stats[state_key][action_key].update(reward)
        
        # Update Q-value using Welford mean
        self.Q[state_key][action_key] = self.adaptive_stats[state_key][action_key].mean
    
    def calculate_adaptive_k(self, state_key: str, action_key: str) -> int:
        """Calculate adaptive number of samples needed.
        
        Args:
            state_key: State key
            action_key: Action key
            
        Returns:
            Number of samples needed (clamped between k_min and k_max)
        """
        if state_key not in self.adaptive_stats or action_key not in self.adaptive_stats[state_key]:
            return self.k_min
        
        stats = self.adaptive_stats[state_key][action_key]
        
        if stats.sigma == 0:
            return self.k_min
        
        # Calculate required samples
        z = 1.96  # 95% confidence
        k = (z * stats.sigma / self.target_error) ** 2
        
        # Clamp between k_min and k_max
        return min(max(int(k), self.k_min), self.k_max)
    
    def get_state_key(self, cards: List[Card]) -> str:
        """Get state key for given cards.
        
        Args:
            cards: List of 7 Card objects
            
        Returns:
            State key string
        """
        return self.state_encoder.encode(cards)
    
    def get_action_key(self, arrangement: Dict[str, List[Card]]) -> str:
        """Get action key for given arrangement.
        
        Args:
            arrangement: Arrangement dictionary
            
        Returns:
            Action key string
        """
        return self.action_encoder.encode_action(arrangement)
    
    def merge(self, other: "TrainerCore") -> None:
        """Merge another trainer's Q-table and stats into this one.
        
        Args:
            other: Another TrainerCore instance
        """
        # Merge Q-values and counts
        for state_key in other.Q:
            for action_key in other.Q[state_key]:
                # Update counts
                self.N_state[state_key] += other.N_state[state_key]
                self.N_pair[state_key][action_key] += other.N_pair[state_key][action_key]
                
                # Update Q-value using weighted average
                n_self = self.N_pair[state_key][action_key] - other.N_pair[state_key][action_key]
                q_self = self.Q[state_key][action_key]
                n_other = other.N_pair[state_key][action_key]
                q_other = other.Q[state_key][action_key]
                
                self.Q[state_key][action_key] = (n_self * q_self + n_other * q_other) / (n_self + n_other)
                
                # Merge adaptive stats
                if state_key not in self.adaptive_stats:
                    self.adaptive_stats[state_key] = {}
                if action_key not in self.adaptive_stats[state_key]:
                    self.adaptive_stats[state_key][action_key] = WelfordStats()
                
                # Update Welford stats
                stats_self = self.adaptive_stats[state_key][action_key]
                stats_other = other.adaptive_stats[state_key][action_key]
                
                n = stats_self.n + stats_other.n
                delta = stats_other.mean - stats_self.mean
                mean = (stats_self.n * stats_self.mean + stats_other.n * stats_other.mean) / n
                M2 = stats_self.M2 + stats_other.M2 + delta**2 * stats_self.n * stats_other.n / n
                
                stats_self.n = n
                stats_self.mean = mean
                stats_self.M2 = M2


def create_trainer_core(ucb_c: float = 1.0, target_error: float = 0.1, 
                       k_min: int = 10, k_max: int = 100) -> TrainerCore:
    """Factory function to create a new trainer core."""
    return TrainerCore(ucb_c=ucb_c, target_error=target_error, k_min=k_min, k_max=k_max)