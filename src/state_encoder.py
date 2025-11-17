"""State encoding and canonicalization for Taiwanese Poker Solver."""

from typing import List, Dict, Tuple
from collections import defaultdict
from .cards import Card, Suit


class StateEncoder:
    """Encodes 7-card hands into canonical state representations."""
    
    def __init__(self):
        """Initialize state encoder."""
        pass
    
    def encode(self, cards: List[Card]) -> str:
        """Encode a 7-card hand into a canonical state key.
        
        Args:
            cards: List of 7 Card objects
            
        Returns:
            Canonical state key string
        """
        if len(cards) != 7:
            raise ValueError(f"Expected 7 cards, got {len(cards)}")
        
        # Apply suit canonicalization
        canonical_cards = self._canonicalize_suits(cards)
        
        # Extract features
        features = self._extract_features(canonical_cards)
        
        # Generate state key
        state_key = self._generate_state_key(features)
        
        return state_key
    
    def _canonicalize_suits(self, cards: List[Card]) -> List[Card]:
        """Canonicalize suits by mapping to {0,1,2,3} by descending frequency.
        
        Args:
            cards: List of Card objects
            
        Returns:
            List of Card objects with canonicalized suits
        """
        # Count suit frequencies
        suit_counts = defaultdict(int)
        for card in cards:
            suit_counts[card.suit] += 1
        
        # Sort suits by frequency (descending)
        sorted_suits = sorted(suit_counts.keys(), 
                            key=lambda s: suit_counts[s], 
                            reverse=True)
        
        # Create mapping from original to canonical suits
        suit_map = {s: Suit(i) for i, s in enumerate(sorted_suits)}
        
        # Apply mapping to cards
        canonical_cards = []
        for card in cards:
            canonical_cards.append(Card(suit_map[card.suit], card.value))
        
        return canonical_cards
    
    def _extract_features(self, cards: List[Card]) -> Dict[str, any]:
        """Extract features from canonicalized cards.
        
        Args:
            cards: List of canonicalized Card objects
            
        Returns:
            Dictionary of extracted features
        """
        features = {}
        
        # Sort cards by value descending
        sorted_cards = sorted(cards, key=lambda c: c.value, reverse=True)
        
        # Rank histogram (2-A)
        rank_hist = [0] * 13
        for card in sorted_cards:
            rank_hist[card.value - 2] += 1
        features["rank_hist"] = tuple(rank_hist)
        
        # Suit histogram
        suit_hist = [0] * 4
        for card in sorted_cards:
            suit_hist[card.suit] += 1
        features["suit_hist"] = tuple(sorted(suit_hist, reverse=True))
        
        # Derived features
        features["pairs"] = rank_hist.count(2)
        features["trips"] = rank_hist.count(3)
        features["quads"] = rank_hist.count(4)
        features["highest_card"] = sorted_cards[0].value
        features["flush_potential"] = max(suit_hist)
        features["straight_potential"] = self._calculate_straight_potential(sorted_cards)
        features["straight_gaps"] = self._calculate_straight_gaps(sorted_cards)
        features["connected_cards"] = self._calculate_connected_cards(sorted_cards)
        features["total_high_cards"] = sum(1 for c in sorted_cards if c.value >= 10)
        features["total_low_cards"] = sum(1 for c in sorted_cards if c.value <= 6)
        
        return features
    
    def _generate_state_key(self, features: Dict[str, any]) -> str:
        """Generate stable state key from features.
        
        Args:
            features: Dictionary of extracted features
            
        Returns:
            State key string
        """
        # Format: "R{rank_hist}|S{suit_hist}|F{sorted_feature_key=value,...}"
        rank_str = "R" + "".join(map(str, features["rank_hist"]))
        suit_str = "S" + "".join(map(str, features["suit_hist"]))
        
        # Sort feature keys and format as key=value pairs
        sorted_features = sorted(features.items())
        feature_str = "|F" + ",".join(f"{k}={v}" for k, v in sorted_features 
                                    if k not in {"rank_hist", "suit_hist"})
        
        return rank_str + suit_str + feature_str
    
    def _calculate_straight_potential(self, cards: List[Card]) -> int:
        """Calculate maximum number of consecutive ranks.
        
        Args:
            cards: List of sorted Card objects
            
        Returns:
            Maximum number of consecutive ranks
        """
        max_consec = 1
        current = 1
        
        for i in range(1, len(cards)):
            if cards[i].value == cards[i-1].value - 1:
                current += 1
                max_consec = max(max_consec, current)
            else:
                current = 1
        
        return max_consec
    
    def _calculate_straight_gaps(self, cards: List[Card]) -> int:
        """Calculate number of gaps in potential straights.
        
        Args:
            cards: List of sorted Card objects
            
        Returns:
            Number of gaps in potential straights
        """
        gaps = 0
        
        for i in range(1, len(cards)):
            diff = cards[i-1].value - cards[i].value
            if diff > 1:
                gaps += diff - 1
        
        return gaps
    
    def _calculate_connected_cards(self, cards: List[Card]) -> int:
        """Calculate number of connected cards (within 1 rank).
        
        Args:
            cards: List of sorted Card objects
            
        Returns:
            Number of connected cards
        """
        connected = 0
        
        for i in range(1, len(cards)):
            if abs(cards[i-1].value - cards[i].value) <= 1:
                connected += 1
        
        return connected


def create_state_encoder() -> StateEncoder:
    """Factory function to create a new state encoder."""
    return StateEncoder()