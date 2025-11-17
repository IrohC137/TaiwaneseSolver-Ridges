"""Card and deck primitives for Taiwanese Poker Solver."""

from typing import List, Optional, Tuple
from enum import IntEnum
import random


class Suit(IntEnum):
    """Playing card suits."""
    CLUBS = 0
    DIAMONDS = 1
    HEARTS = 2
    SPADES = 3
    
    def __str__(self) -> str:
        return ["♣", "♦", "♥", "♠"][self]


class Card:
    """Represents a playing card with suit and value."""
    
    # Card values: 2=2, 3=3, ..., 10=10, J=11, Q=12, K=13, A=14
    def __init__(self, suit: Suit, value: int):
        if value < 2 or value > 14:
            raise ValueError(f"Card value must be between 2 and 14, got {value}")
        self.suit = suit
        self.value = value
    
    def __str__(self) -> str:
        value_names = {
            11: "J", 12: "Q", 13: "K", 14: "A"
        }
        value_str = value_names.get(self.value, str(self.value))
        return f"{value_str}{self.suit}"
    
    def __repr__(self) -> str:
        return f"Card({self.suit}, {self.value})"
    
    def __eq__(self, other) -> bool:
        if not isinstance(other, Card):
            return False
        return self.suit == other.suit and self.value == other.value
    
    def __hash__(self) -> int:
        return hash((self.suit, self.value))
    
    def __lt__(self, other) -> bool:
        if not isinstance(other, Card):
            return NotImplemented
        return self.value < other.value
    
    def to_tuple(self) -> Tuple[int, int]:
        """Convert card to (suit, value) tuple for serialization."""
        return (self.suit, self.value)
    
    @classmethod
    def from_tuple(cls, card_tuple: Tuple[int, int]) -> "Card":
        """Create card from (suit, value) tuple."""
        return cls(Suit(card_tuple[0]), card_tuple[1])


class Deck:
    """Represents a standard 52-card deck."""
    
    def __init__(self, shuffled: bool = True):
        """Initialize a new deck.
        
        Args:
            shuffled: Whether to shuffle the deck after creation
        """
        self.cards: List[Card] = []
        self.reset()
        if shuffled:
            self.shuffle()
    
    def reset(self) -> None:
        """Reset deck to contain all 52 cards in order."""
        self.cards = []
        for suit in Suit:
            for value in range(2, 15):  # 2 through Ace (14)
                self.cards.append(Card(suit, value))
    
    def shuffle(self) -> None:
        """Shuffle the deck using random.shuffle."""
        random.shuffle(self.cards)
    
    def deal(self, num_cards: int) -> List[Card]:
        """Deal specified number of cards from the top of the deck.
        
        Args:
            num_cards: Number of cards to deal
            
        Returns:
            List of dealt cards
            
        Raises:
            ValueError: If not enough cards in deck
        """
        if num_cards > len(self.cards):
            raise ValueError(f"Cannot deal {num_cards} cards, only {len(self.cards)} remaining")
        
        dealt = self.cards[:num_cards]
        self.cards = self.cards[num_cards:]
        return dealt
    
    def deal_specific(self, cards: List[Card]) -> None:
        """Remove specific cards from the deck.
        
        Args:
            cards: List of cards to remove from deck
            
        Raises:
            ValueError: If any card is not in the deck
        """
        for card in cards:
            if card not in self.cards:
                raise ValueError(f"Card {card} not found in deck")
            self.cards.remove(card)
    
    def remaining(self) -> int:
        """Return number of cards remaining in deck."""
        return len(self.cards)
    
    def __len__(self) -> int:
        return len(self.cards)
    
    def __str__(self) -> str:
        return f"Deck with {len(self.cards)} cards remaining"


def create_deck() -> Deck:
    """Factory function to create a new shuffled deck."""
    return Deck(shuffled=True)


def card_from_string(card_str: str) -> Card:
    """Create a card from string representation like "Ah" or "Ks".
    
    Args:
        card_str: String representation of card
        
    Returns:
        Card object
        
    Raises:
        ValueError: If string format is invalid
    """
    if len(card_str) < 2:
        raise ValueError(f"Invalid card string: {card_str}")
    
    # Parse value
    value_char = card_str[:-1]
    suit_char = card_str[-1].lower()
    
    # Map value characters to numbers
    value_map = {
        "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9,
        "10": 10, "j": 11, "q": 12, "k": 13, "a": 14
    }
    
    if value_char.lower() not in value_map:
        raise ValueError(f"Invalid card value: {value_char}")
    
    value = value_map[value_char.lower()]
    
    # Map suit characters to Suit enum
    suit_map = {
        "c": Suit.CLUBS, "d": Suit.DIAMONDS, 
        "h": Suit.HEARTS, "s": Suit.SPADES
    }
    
    if suit_char not in suit_map:
        raise ValueError(f"Invalid card suit: {suit_char}")
    
    suit = suit_map[suit_char]
    
    return Card(suit, value)


def cards_from_strings(card_strings: List[str]) -> List[Card]:
    """Create multiple cards from string representations.
    
    Args:
        card_strings: List of card strings like ["Ah", "Ks", "Qd"]
        
    Returns:
        List of Card objects
    """
    return [card_from_string(s) for s in card_strings]