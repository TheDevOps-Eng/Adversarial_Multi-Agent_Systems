# CTCS

```bash
uv sync
uv run tag
```
## Count-Based Exploration

This project implements a count-based exploration strategy for the
evader in the Grid-Based Adversarial Tag Game.

The strategy maintains visit counts for grid cells and uses an
exploration bonus to encourage the evader to visit less-explored areas.

### Implementation

- Added visit-count observations to the arena.
- Added a count-based evader strategy.
- Preserved existing Random, Greedy and A* strategies.

### Training

Run count-based training:

```bash
python -m tag.train --episodes 500 --max-steps 50 --cpu --log-every 50 --evader-mix count --output models/count_based.pt
