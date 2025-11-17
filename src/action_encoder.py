"""Action encoding and candidate arrangement generation for Taiwanese Poker Solver."""

from typing import List, Dict, Tuple
import random
from itertools import combinations
from .cards import Card


class ActionEncoder:
    """Generates strategic candidate arrangements for 7-card hands."""
    
    def __init__(self, num_candidates: int = 20):
        """Initialize action encoder.
        
        Args:
            num_candidates: Number of candidate arrangements to generate
        """
        self.num_candidates = num_candidates
    
    def generate_candidates(self, cards: List[Card]) -> List[Dict[str, List[Card]]]:
        """Generate strategic candidate arrangements.
        
        Args:
            cards: List of 7 Card objects
            
        Returns:
            List of candidate arrangements, each as {"top": [Card], "middle": [Card, Card], "bottom": [Card, Card, Card, Card]}
        """
        if len(cards) != 7:
            raise ValueError(f"Expected 7 cards, got {len(cards)}")
        
        candidates = []
        
        # Generate candidates from different strategy families
        candidates.extend(self._high_card_top_candidates(cards))
        candidates.extend(self._pair_based_candidates(cards))
        candidates.extend(self._flush_consolidation_candidates(cards))
        candidates.extend(self._straight_building_candidates(cards))
        candidates.extend(self._balanced_distribution_candidates(cards))
        candidates.extend(self._random_strategic_candidates(cards))
        
        # Remove duplicates and limit to num_candidates
        unique_candidates = self._remove_duplicates(candidates)
        
        return unique_candidates[:self.num_candidates]
    
    def encode_action(self, arrangement: Dict[str, List[Card]]) -> str:
        """Encode an arrangement into a stable action key.
        
        Args:
            arrangement: Arrangement dictionary
            
        Returns:
            Action key string
        """
        # Sort cards within each position by (value, suit)
        top_sorted = sorted(arrangement["top"], key=lambda c: (c.value, c.suit), reverse=True)
        middle_sorted = sorted(arrangement["middle"], key=lambda c: (c.value, c.suit), reverse=True)
        bottom_sorted = sorted(arrangement["bottom"], key=lambda c: (c.value, c.suit), reverse=True)
        
        # Format as "T{...}_M{...}_B{...}"
        top_str = "".join(f"{c.value}{c.suit}" for c in top_sorted)
        middle_str = "".join(f"{c.value}{c.suit}" for c in middle_sorted)
        bottom_str = "".join(f"{c.value}{c.suit}" for c in bottom_sorted)
        
        return f"T{top_str}_M{middle_str}_B{bottom_str}"
    
    def _high_card_top_candidates(self, cards: List[Card]) -> List[Dict[str, List[Card]]]:
        """Generate candidates with high card in top position."""
        candidates = []
        sorted_cards = sorted(cards, key=lambda c: c.value, reverse=True)
        
        # Top: highest card
        top = [sorted_cards[0]]
        remaining = sorted_cards[1:]
        
        # Try different middle/bottom splits
        for middle_pair in combinations(remaining, 2):
            middle = list(middle_pair)
            bottom = [c for c in remaining if c not in middle]
            candidates.append({"top": top, "middle": middle, "bottom": bottom})
        
        return candidates
    
    def _pair_based_candidates(self, cards: List[Card]) -> List[Dict[str, List[Card]]]:
        """Generate candidates based on pairs."""
        candidates = []
        
        # Find pairs
        value_counts = {}
        for card in cards:
            value_counts[card.value] = value_counts.get(card.value, 0) + 1
        
        pairs = [value for value, count in value_counts.items() if count >= 2]
        
        if not pairs:
            return candidates
        
        # Strategy 1: Put pair in middle
        for pair_value in pairs:
            pair_cards = [c for c in cards if c.value == pair_value][:2]
            remaining = [c for c in cards if c not in pair_cards]
            
            # Top: highest remaining card
            top = [max(remaining, key=lambda c: c.value)]
            middle = pair_cards
            bottom = [c for c in remaining if c not in top]
            candidates.append({"top": top, "middle": middle, "bottom": bottom})
        
        # Strategy 2: Split pair between top and middle
        if len(pairs) >= 1:
            pair_value = pairs[0]
            pair_cards = [c for c in cards if c.value == pair_value][:2]
            remaining = [c for c in cards if c not in pair_cards]
            
            # Top: one card from pair
            top = [pair_cards[0]]
            # Middle: other card from pair + highest remaining
            middle = [pair_cards[1], max(remaining, key=lambda c: c.value)]
            bottom = [c for c in remaining if c != middle[1]]
            candidates.append({"top": top, "middle": middle, "bottom": bottom})
        
        return candidates
    
    def _flush_consolidation_candidates(self, cards: List[Card]) -> List[Dict[str, List[Card]]]:
        """Generate candidates that consolidate flush potential."""
        candidates = []
        
        # Count cards by suit
        suit_counts = {}
        for card in cards:
            suit_counts[card.suit] = suit_counts.get(card.suit, 0) + 1
        
        # Find suit with most cards
        if suit_counts:
            best_suit = max(suit_counts, key=suit_counts.get)
            suit_cards = [c for c in cards if c.suit == best_suit]
            other_cards = [c for c in cards if c.suit != best_suit]
            
            if len(suit_cards) >= 4:
                # Put 4 flush cards in bottom
                bottom = suit_cards[:4]
                remaining = suit_cards[4:] + other_cards
                
                # Top: highest remaining
                top = [max(remaining, key=lambda c: c.value)]
                middle = [c for c in remaining if c != top[0]]
                candidates.append({"top": top, "middle": middle, "bottom": bottom})
        
        return candidates
    
    def _straight_building_candidates(self, cards: List[Card]) -> List[Dict[str, List[Card]]]:
        """Generate candidates that build straight potential."""
        candidates = []
        sorted_cards = sorted(cards, key=lambda c: c.value, reverse=True)
        
        # Look for connected cards
        connected_groups = self._find_connected_groups(sorted_cards)
        
        for group in connected_groups:
            if len(group) >= 4:
                # Put connected cards in bottom
                bottom = group[:4]
                remaining = [c for c in sorted_cards if c not in bottom]
                
                # Top: highest remaining
                top = [max(remaining, key=lambda c: c.value)]
                middle = [c for c in remaining if c != top[0]]
                candidates.append({"top": top, "middle": middle, "bottom": bottom})
        
        return candidates
    
    def _balanced_distribution_candidates(self, cards: List[Card]) -> List[Dict[str, List[Card]]]:
        """Generate candidates with balanced strength distribution."""
        candidates = []
        sorted_cards = sorted(cards, key=lambda c: c.value, reverse=True)
        
        # Distribute high cards across positions
        # Top: 3rd highest (not the absolute highest)
        top = [sorted_cards[2]]
        
        # Middle: 1st and 5th highest
        middle = [sorted_cards[0], sorted_cards[4]]
        
        # Bottom: remaining cards
        bottom = [c for c in sorted_cards if c not in top and c not in middle]
        candidates.append({"top": top, "middle": middle, "bottom": bottom})
        
        # Another balanced approach
        top = [sorted_cards[1]]
        middle = [sorted_cards[3], sorted_cards[5]]
        bottom = [c for c in sorted_cards if c not in top and c not in middle]
        candidates.append({"top": top, "middle": middle, "bottom": bottom})
        
        return candidates
    
    def _random_strategic_candidates(self, cards: List[Card]) -> List[Dict[str, List[Card]]]:
        """Generate random but strategic candidates."""
        candidates = []
        
        # Generate a few random arrangements with bias toward stronger cards
        for _ in range(5):
            # Shuffle cards
            shuffled = cards.copy()
            random.shuffle(shuffled)
            
            # But ensure top gets a relatively high card
            top_candidates = sorted(shuffled, key=lambda c: c.value, reverse=True)[:3]
            top = [random.choice(top_candidates)]
            
            remaining = [c for c in shuffled if c != top[0]]
            
            # Middle gets 2 cards
            middle = random.sample(remaining, 2)
            bottom = [c for c in remaining if c not in middle]
            
            candidates.append({"top": top, "middle": middle, "bottom": bottom})
        
        return candidates
    
    def _find_connected_groups(self, cards: List[Card]) -> List[List[Card]]:
        """Find groups of connected cards (within 1 rank).
        
        Args:
            cards: List of sorted Card objects
            
        Returns:
            List of connected card groups
        """
        groups = []
        current_group = [cards[0]]
        
        for i in range(1, len(cards)):
            if abs(cards[i-1].value - cards[i].value) <= 1:
                current_group.append(cards[i])
            else:
                if len(current_group) >= 2:
                    groups.append(current_group)
                current_group = [cards[i]]
        
        if len(current_group) >= 2:
            groups.append(current_group)
        
        return groups
    
    def _remove_duplicates(self, candidates: List[Dict[str, List[Card]]]) -> List[Dict[str, List[Card]]]:
        """Remove duplicate arrangements.
        
        Args:
            candidates: List of candidate arrangements
            
        Returns:
            List of unique arrangements
        """
        unique_candidates = []
        seen_keys = set()
        
        for candidate in candidates:
            key = self.encode_action(candidate)
            if key not in seen_keys:
                seen_keys.add(key)
                unique_candidates.append(candidate)
        
        return unique_candidates


def create_action_encoder(num_candidates: int = 20) -> ActionEncoder:
    """Factory function to create a new action encoder."""
    return ActionEncoder(num_candidates)