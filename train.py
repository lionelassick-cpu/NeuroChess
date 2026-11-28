"""Fit a ridge regression evaluator to completed PGN games."""
import argparse
import chess.pgn
import numpy as np
from engine import features, MODEL

def train(path):
    x, y = [], []
    with open(path, encoding='utf-8', errors='replace') as stream:
        while (game := chess.pgn.read_game(stream)) is not None:
            result = {'1-0': 1., '0-1': -1., '1/2-1/2': 0.}.get(game.headers.get('Result'))
            if result is None or game.errors:
                continue
            for i, board in enumerate(game.mainline()):
                if i % 4 == 0:
                    x.append(features(board.board()))
                    y.append(result)
    if not x:
        raise ValueError('No completed games found')
    X, Y = np.array(x), np.array(y)
    weights = np.linalg.solve(X.T @ X + np.eye(X.shape[1]), X.T @ Y)
    np.save(MODEL, weights)
    print(f'Trained on {len(Y)} positions; training MSE: {np.mean((X @ weights-Y)**2):.4f}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pgn')
    train(parser.parse_args().pgn)
