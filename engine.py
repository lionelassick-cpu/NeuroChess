"""White-centric learned evaluation and alpha-beta search."""
from pathlib import Path
import chess
import numpy as np

MODEL = Path(__file__).with_name('model.npy')
VALUES = np.array([1, 3, 3.2, 5, 9, 0])

def features(board):
    material = [len(board.pieces(p, chess.WHITE))-len(board.pieces(p, chess.BLACK)) for p in range(1,7)]
    center = sum((1 if piece.color else -1) for square, piece in board.piece_map().items() if square in chess.SquareSet(chess.BB_CENTER))
    return np.array(material + [center, 1.0])

def evaluate(board, weights):
    return float(features(board) @ weights)

def search(board, depth, alpha, beta, weights):
    if board.is_checkmate():
        return (-10000-depth if board.turn else 10000+depth)
    if board.is_game_over():
        return 0.0
    if depth == 0:
        return evaluate(board, weights)
    maximizing = board.turn
    best = -float('inf') if maximizing else float('inf')
    for move in sorted(board.legal_moves, key=board.is_capture, reverse=True):
        board.push(move)
        try:
            score = search(board, depth-1, alpha, beta, weights)
        finally:
            board.pop()
        if maximizing:
            best = max(best, score)
            alpha = max(alpha, best)
        else:
            best = min(best, score)
            beta = min(beta, best)
        if beta <= alpha:
            break
    return best

def choose_move(board, weights, depth=2):
    best_move = None
    best = -float('inf') if board.turn else float('inf')
    maximizing = board.turn
    for move in list(board.legal_moves):
        board.push(move)
        try:
            score = search(board, depth-1, -float('inf'), float('inf'), weights)
        finally:
            board.pop()
        if best_move is None or (score > best if maximizing else score < best):
            best, best_move = score, move
    return best_move
