# Grid-Based Adversarial Multi-Agent Tag Game

A Python-based grid environment where evaders try to avoid capture while pursuers coordinate to catch them. The project explores classical search, heuristic strategies, Genetic Algorithms, Multi-Layer Perceptrons (MLP), and Deep Q-Networks (DQN).

## Features

- **2v1 default setup:** One evader and two pursuers.
- **Shared team vision:** Teammates share explored map information and currently visible opponent positions.
- **Count-Based Exploration:** Agents prefer less-visited cells when exploration is useful.
- **Greedy Strategy:** Selects actions based on distance to opponents.
- **A* Search:** Uses known map information for path planning.
- **Minimax Search:** Supports different search depths (2, 3 and 4).
- **Genetic Algorithm with MLP:** Evolves neural-network weights using selection, crossover and mutation.
- **DQN for Evaders:** Uses experience replay, target-network updates and epsilon-greedy exploration.
- **Multiple Maps:** Supports original, cross, corridors and open maps.
- **Pygame Visualization:** Displays the agents and obstacles in a grid.

## Requirements

- Python 3.12
- uv
- NumPy
- pygame-ce

## Installation

Clone the repository:

```bash
git clone https://github.com/TheDevOps-Eng/Adversarial_Multi-Agent_Systems.git
cd Adversarial_Multi-Agent_Systems
```

Install dependencies:

```bash
uv sync
```

## Run the Game

Start the default game:

```bash
uv run --no-sync tag
```

Run with a specific pursuer strategy:

```bash
uv run --no-sync tag --pursuer greedy
```

Run with Minimax:

```bash
uv run --no-sync tag --pursuer minimax2
uv run --no-sync tag --pursuer minimax3
uv run --no-sync tag --pursuer minimax4
```

Run the trained Genetic MLP model:

```bash
uv run --no-sync tag --model models/genetic_pursuer.npz
```

## Genetic Algorithm and MLP

The Genetic Algorithm optimizes the parameters of a compact two-layer MLP.

The network uses:
- 16 input features
- 16 hidden neurons
- 5 output actions
- 357 trainable parameters

Features include agent position, legal actions, visible opponent information, visit counts, role information and local exploration information.

Train the Genetic MLP:

```bash
uv run --no-sync python -m tag.train --generations 30 --episodes 10
```

The trained model is saved to:

```text
models/genetic_pursuer.npz
```

## Deep Q-Network (DQN)

A DQN-based evader is implemented with:
- Experience replay
- Epsilon-greedy action selection
- Target-network updates
- Discounted future rewards

Train the DQN evader:

```bash
uv run --no-sync python -m tag.train_dqn --episodes 500
```

The trained model is saved in the models directory.

## Evaluation

The project evaluates Greedy, Genetic MLP and DQN strategies on four maps.

### Observed Results

| Map | Greedy Capture Rate | Genetic Capture Rate | DQN Capture Rate |
|---|---:|---:|---:|
| Original | 89% | 73% | 64% |
| Cross | 94% | 68% | 51% |
| Corridors | 90% | 68% | 54% |
| Open | 90% | 69% | 64% |

These are results from the current evaluation run, not guaranteed performance on every random seed.

Greedy achieved the highest capture rate in this evaluation. Genetic MLP and DQN performance varied across maps.

## Project Structure

```text
src/
└── tag/
    ├── __init__.py
    ├── arena.py
    ├── strategies.py
    ├── mlp.py
    ├── dqn.py
    ├── train.py
    ├── train_dqn.py
    ├── evaluate.py
    └── render.py

models/
    ├── genetic_pursuer.npz
    └── dqn_evader.npz
```

## Technologies Used

- Python
- NumPy
- Pygame CE
- Genetic Algorithms
- Multi-Layer Perceptrons
- Deep Q-Learning
- A* Search
- Minimax Search

## Notes and Limitations

- Minimax currently searches one pursuer against a visible evader; it is not a joint coordinated search over both pursuers.
- Vision uses a square radius and does not model wall occlusion.
- Strategy performance depends on map layout, random initialization and evaluation settings.
- The reported results are experimental and should be interpreted within the tested setup.

## License

See the repository license for usage and distribution terms.
