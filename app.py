from flask import Flask, render_template, request, jsonify, session
import chess
import numpy as np
import secrets
from engine import choose_move, MODEL, VALUES

app = Flask(__name__)
app.secret_key = secrets.token_hex(32)

def state(board):
    return dict(fen=board.fen(), legal=[m.uci() for m in board.legal_moves], result=board.result() if board.is_game_over() else None, check=board.is_check(), trained=MODEL.exists())

@app.get('/')
def index():
    return render_template('index.html')

@app.post('/api/reset')
def reset():
    session['moves'] = []
    return jsonify(state(chess.Board()))

@app.post('/api/move')
def move():
    board = chess.Board()
    history = list(session.get('moves', []))
    for uci in history:
        board.push_uci(uci)
    data = request.get_json(silent=True) or {}
    try:
        if board.is_game_over() or not board.turn:
            raise ValueError()
        board.push_uci(data.get('move', ''))
    except (ValueError, TypeError, AttributeError):
        return jsonify(error='Illegal move'), 400
    history.append(board.peek().uci())
    if not board.is_game_over():
        weights = np.load(MODEL, allow_pickle=False) if MODEL.exists() else np.r_[VALUES, .15, 0.]
        reply = choose_move(board, weights, depth=2)
        board.push(reply)
        history.append(reply.uci())
    session['moves'] = history
    return jsonify(state(board))

if __name__ == '__main__':
    app.run()
