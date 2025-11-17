"""Deck management and card dealing utilities for Taiwanese Poker Solver."""

from typing import List, Optional, Set
import random
from cards import Card, Deck, Suit


class MultiDeck:
    """Manages multiple decks for large-scale simulations."""
    
    def __init__(self, num_decks: int = 1):
        """Initialize with multiple standard decks.
        
        Args:
            num_decks: Number of standard 52-card decks to combine
        """
        if num_decks < 1:
            raise ValueError("Number of decks must be at least 1")
        
        self.num_decks = num_decks
        self.cards: List[Card] = []
        self.reset()
    
    def reset(self) -> None:
        """Reset to contain all cards from all decks."""
        self.cards = []
        for _ in range(self.num_decks):
            deck = Deck(shuffled=False)
            self.cards.extend(deck.cards)
    
    def shuffle(self) -> None:
        """Shuffle all cards."""
        random.shuffle(self.cards)
    
    def deal(self, num_cards: int) -> List[Card]:
        """Deal specified number of cards.
        
        Args:
            num_cards: Number of cards to deal
            
        Returns:
            List of dealt cards
        """
        if num_cards > len(self.cards):
            raise ValueError(f"Cannot deal {num_cards} cards, only {len(self.cards)} remaining")
        
        dealt = self.cards[:num_cards]
        self.cards = self.cards[num_cards:]
        return dealt
    
    def remaining(self) -> int:
        """Return number of cards remaining."""
        return len(self.cards)
    
    def __len__(self) -> int:
        return len(self.cards)


class CardDealer:
    """Handles card dealing for Taiwanese poker games."""
    
    def __init__(self, deck: Optional[Deck] = None):
        """Initialize dealer with a deck.
        
        Args:
            deck: Deck to use for dealing. If None, creates a new shuffled deck.
        """
        self.deck = deck if deck is not None else Deck()
    
    def deal_hand(self, num_cards: int) -> List[Card]:
        """Deal a hand of specified number of cards.
        
        Args:
            num_cards: Number of cards to deal
            
        Returns:
            List of dealt cards
        """
        return self.deck.deal(num_cards)
    
    def deal_double_board_game(self) -> tuple[List[Card], List[Card], List[Card], List[Card]]:
        """Deal cards for a double-board Taiwanese poker game.
        
        Returns:
            Tuple of (solver_cards, opponent_cards, board_a, board_b)
            Each list contains the appropriate number of cards:
            - solver_cards: 7 cards
            - opponent_cards: 7 cards  
            - board_a: 5 cards
            - board_b: 5 cards
        """
        if self.deck.remaining() < 24:  # 7+7+5+5 = 24 cards needed
            raise ValueError("Not enough cards in deck for double-board game")
        
        solver_cards = self.deal_hand(7)
        opponent_cards = self.deal_hand(7)
        board_a = self.deal_hand(5)
        board_b = self.deal_hand(5)
        
        return solver_cards, opponent_cards, board_a, board_b
    
    def deal_boards_from_remaining(self, num_boards: int = 2) -> List[List[Card]]:
        """Deal multiple boards from remaining cards.
        
        Args:
            num_boards: Number of 5-card boards to deal
            
        Returns:
            List of board card lists
        """
        if self.deck.remaining() < num_boards * 5:
            raise ValueError(f"Not enough cards for {num_boards} boards")
        
        boards = []
        for _ in range(num_boards):
            boards.append(self.deal_hand(5))
        
        return boards
    
    def reset_with_new_deck(self) -> None:
        """Reset dealer with a new shuffled deck."""
        self.deck = Deck()


def create_card_dealer() -> CardDealer:
    """Factory function to create a new card dealer."""
    return CardDealer()


def validate_card_deal(cards: List[Card], expected_count: int) -> bool:
    """Validate that a card deal contains the expected number of unique cards.
    
    Args:
        cards: List of dealt cards
        expected_count: Expected number of cards
        
    Returns:
        True if valid, False otherwise
    """
    if len(cards) != expected_count:
        return False
    
    # Check for duplicates
    card_set = set(cards)
    return len(card_set) == len(cards)


def validate_double_board_deal(solver_cards: List[Card], opponent_cards: List[Card], 
                              board_a: List[Card], board_b: List[Card]) -> bool:
    """Validate a complete double-board deal.
    
    Args:
        solver_cards: 7 cards for solver
        opponent_cards: 7 cards for opponent
        board_a: 5 cards for board A
        board_b: 5 cards for board B
        
    Returns:
        True if all cards are unique and counts are correct, False otherwise
    """
    # Check individual hand sizes
    if not (validate_card_deal(solver_cards, 7) and 
            validate_card_deal(opponent_cards, 7) and
            validate_card_deal(board_a, 5) and 
            validate_card_deal(board_b, 5)):
        return False
    
    # Check for overlapping cards between all hands
    all_cards = solver_cards + opponent_cards + board_a + board_b
    unique_cards = set(all_cards)
    
    return len(unique_cards) == len(all_cards) == 24


def get_remaining_cards(dealt_cards: List[List[Card]]) -> List[Card]:
    """Get remaining cards not in any of the dealt hands.
    
    Args:
        dealt_cards: List of card lists that have been dealt
        
    Returns:
        List of cards not in any dealt hand
    """
    # Create a full deck
    full_deck = Deck(shuffled=False)
    all_cards = set(full_deck.cards)
    
    # Remove dealt cards
    for hand in dealt_cards:
        all_cards -= set(hand)
    
    return list(all_cards)