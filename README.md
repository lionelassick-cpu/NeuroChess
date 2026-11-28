# NeuroChess
A browser chess application combining alpha-beta search with a trainable linear position evaluator. Python-chess supplies legal moves and game rules. Flask serves a local web interface.

## Run
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000. Play as White.

## Machine learning
Supply a PGN file containing completed games, for example from https://database.lichess.org/ (extract a manageable sample first).
```bash
python train.py games.pgn
```
The trainer samples positions and fits ridge regression to game outcomes (-1, 0, +1), using material differences and central occupancy. The learned weights are saved to model.npy and used on the next engine move. Without a model, the engine uses a handcrafted baseline. Training MSE is not evidence of generalization; future work should use game-level held-out evaluation and engine matches. This is a linear model, not a neural network. No pretrained model or dataset is bundled. Search depth is two plies; playing strength is limited. Intended for local use, not public deployment.

## Tests
`python -m unittest discover -s tests`
# NeuroChess
# NeuroChess
# NeuroChess
