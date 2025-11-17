"""Baseline opponent strategies for Taiwanese Poker Solver."""

from typing import List, Dict
import random
from .cards import Card
from .action_encoder import ActionEncoder


class BaselineStrategy:
    """Base class for baseline opponent strategies."""
    
    def choose_arrangement(self, cards: List[Card]) -> Dict[str, List[Card]]:
        """Choose an arrangement for the given 7 cards.
        
        Args:
            cards: List of 7 Card objects
            
        Returns:
            Arrangement dictionary {"top": [Card], "middle": [Card, Card], "bottom": [Card, Card, Card, Card]}
        """
        raise NotImplementedError("Subclasses must implement choose_arrangement")


class RandomStrategicBaseline(BaselineStrategy):
    """Baseline that chooses a random strategic candidate arrangement."""
    
    def __init__(self):
        """Initialize random strategic baseline."""
        self.action_encoder = ActionEncoder(num_candidates=20)
    
    def choose_arrangement(self, cards: List[Card]) -> Dict[str, List[Card]]:
        """Choose a random strategic arrangement.
        
        Args:
            cards: List of 7 Card objects
            
        Returns:
            Random strategic arrangement
        """
        candidates = self.action_encoder.generate_candidates(cards)
        return random.choice(candidates)


class HighCardTopBaseline(BaselineStrategy):
    """Simple baseline that puts highest card in top, next 2 in middle, rest in bottom."""
    
    def choose_arrangement(self, cards: List[Card]) -> Dict[str, List[Card]]:
        """Choose arrangement based on high card heuristic.
        
        Args:
            cards: List of 7 Card objects
            
        Returns:
            High-card-top arrangement
        """
        if len(cards) != 7:
            raise ValueError(f"Expected 7 cards, got {len(cards)}")
        
        # Sort cards by value descending
        sorted_cards = sorted(cards, key=lambda c: c.value, reverse=True)
        
        # Top: highest card
        top = [sorted_cards[0]]
        
        # Middle: next 2 cards
        middle = sorted_cards[1:3]
        
        # Bottom: remaining 4 cards
        bottom = sorted_cards[3:7]
        
        return {"top": top, "middle": middle, "bottom": bottom}


class BaselineFactory:
    """Factory for creating baseline strategies."""
    
    @staticmethod
    def create_baseline(strategy_type: str) -> BaselineStrategy:
        """Create a baseline strategy of the specified type.
        
        Args:
            strategy_type: Type of baseline ("random" or "high_card")
            
        Returns:
            BaselineStrategy instance
            
        Raises:
            ValueError: If strategy_type is invalid
        """
        if strategy_type == "random":
            return RandomStrategicBaseline()
        elif strategy_type == "high_card":
            return HighCardTopBaseline()
        else:
            raise ValueError(f"Unknown baseline strategy: {strategy_type}")
    
    @staticmethod
    def get_available_strategies() -> List[str]:
        """Get list of available baseline strategies.
        
        Returns:
            List of strategy names
        """
        return ["random", "high_card"]


def create_baseline(strategy_type: str) -> BaselineStrategy:
    """Factory function to create a baseline strategy."""
    return BaselineFactory.create_baseline(strategy_type)