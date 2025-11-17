"""Double-board core scoring system for Taiwanese Poker Solver."""

from typing import List, Tuple, Dict
from .cards import Card
from .deck import validate_double_board_deal


class ScoreResult:
    """Result of scoring a single board."""
    
    def __init__(self, solver_points: int, opponent_points: int, scoop: bool = False):
        self.solver_points = solver_points
        self.opponent_points = opponent_points
        self.scoop = scoop
    
    def net_points(self) -> int:
        """Calculate net points for solver."""
        return self.solver_points - self.opponent_points
    
    def __str__(self) -> str:
        return f"Solver: {self.solver_points}, Opponent: {self.opponent_points}"


class DoubleBoardScore:
    """Manages scoring for double-board Taiwanese poker games."""
    
    # Base points for each position
    BASE_POINTS = {
        "top": 1,
        "middle": 2,
        "bottom": 3
    }
    
    # Scoop bonus points
    SCOOP_BONUS = 8
    
    # Maximum possible loss per hand
    MAX_LOSS = 20
    
    def __init__(self):
        """Initialize scoring system."""
        self.board_results: List[ScoreResult] = []
    
    def score_single_board(self, solver_hand: Dict[str, List[Card]], 
                         opponent_hand: Dict[str, List[Card]], 
                         board: List[Card]) -> ScoreResult:
        """Score a single board.
        
        Args:
            solver_hand: Solver's arranged hand {"top": [Card], "middle": [Card, Card], "bottom": [Card, Card, Card, Card]}
            opponent_hand: Opponent's arranged hand in same format
            board: 5 community cards
            
        Returns:
            ScoreResult with points for this board
        """
        solver_points = 0
        opponent_points = 0
        
        # Score each position
        for position in ["top", "middle", "bottom"]:
            solver_eval = evaluate_taiwanese_poker_hand(
                solver_hand[position], board, position
            )
            opponent_eval = evaluate_taiwanese_poker_hand(
                opponent_hand[position], board, position
            )
            
            comparison = compare_hand_evaluations(solver_eval, opponent_eval)
            
            if comparison > 0:
                solver_points += self.BASE_POINTS[position]
            elif comparison < 0:
                opponent_points += self.BASE_POINTS[position]
            # Ties result in no points awarded
        
        return ScoreResult(solver_points, opponent_points)
    
    def score_double_board(self, solver_hand: Dict[str, List[Card]], 
                          opponent_hand: Dict[str, List[Card]], 
                          board_a: List[Card], board_b: List[Card]) -> Tuple[int, int]:
        """Score a complete double-board game.
        
        Args:
            solver_hand: Solver's arranged hand
            opponent_hand: Opponent's arranged hand
            board_a: First 5-card board
            board_b: Second 5-card board
            
        Returns:
            Tuple of (solver_total_points, opponent_total_points)
        """
        if not validate_double_board_deal(solver_hand["top"] + solver_hand["middle"] + solver_hand["bottom"],
                                         opponent_hand["top"] + opponent_hand["middle"] + opponent_hand["bottom"],
                                         board_a, board_b):
            raise ValueError("Invalid double-board deal")
        
        # Score each board
        board_a_result = self.score_single_board(solver_hand, opponent_hand, board_a)
        board_b_result = self.score_single_board(solver_hand, opponent_hand, board_b)
        
        # Check for scoop
        scoop = (board_a_result.net_points() > 0 and 
                board_b_result.net_points() > 0 and
                board_a_result.solver_points == 6 and
                board_b_result.solver_points == 6)
        
        # Calculate total points
        solver_total = board_a_result.solver_points + board_b_result.solver_points
        opponent_total = board_a_result.opponent_points + board_b_result.opponent_points
        
        # Apply scoop bonus
        if scoop:
            solver_total += self.SCOOP_BONUS
        
        # Enforce maximum loss
        net_points = solver_total - opponent_total
        if net_points < -self.MAX_LOSS:
            solver_total = opponent_total - self.MAX_LOSS
        
        return solver_total, opponent_total
    
    def calculate_ev(self, solver_hand: Dict[str, List[Card]], 
                    opponent_hand: Dict[str, List[Card]], 
                    boards: List[List[Card]]) -> float:
        """Calculate expected value over multiple board samples.
        
        Args:
            solver_hand: Solver's arranged hand
            opponent_hand: Opponent's arranged hand
            boards: List of board samples (each a list of 5 cards)
            
        Returns:
            Average net points per hand
        """
        total_net = 0
        
        # Score each board pair
        for i in range(0, len(boards), 2):
            if i+1 >= len(boards):
                break
            
            board_a = boards[i]
            board_b = boards[i+1]
            
            solver_points, opponent_points = self.score_double_board(
                solver_hand, opponent_hand, board_a, board_b
            )
            total_net += solver_points - opponent_points
        
        return total_net / (len(boards) // 2)


def create_scorer() -> DoubleBoardScore:
    """Factory function to create a new scorer."""
    return DoubleBoardScore()


def validate_score(solver_points: int, opponent_points: int) -> bool:
    """Validate that scores are within expected bounds.
    
    Args:
        solver_points: Points scored by solver
        opponent_points: Points scored by opponent
        
    Returns:
        True if scores are valid, False otherwise
    """
    net_points = solver_points - opponent_points
    return abs(net_points) <= DoubleBoardScore.MAX_LOSS


def calculate_payout(solver_points: int, opponent_points: int, 
                    point_value: float = 1.0) -> float:
    """Calculate monetary payout based on points.
    
    Args:
        solver_points: Points scored by solver
        opponent_points: Points scored by opponent
        point_value: Dollar value per point
        
    Returns:
        Net payout in dollars
    """
    net_points = solver_points - opponent_points
    return net_points * point_value