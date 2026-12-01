
import heapq
from collections.abc import Callable

import numpy as np

from tag.arena import MOVES, OPPONENTS, STAY, WALLS

type Strategy = Callable[[np.ndarray, np.random.Generator], int]


def center(obs: np.ndarray) -> np.ndarray:
    return np.full(2, obs.shape[1] // 2)


def is_free(obs: np.ndarray, r: int, c: int) -> bool:
    size = obs.shape[1]
    return 0 <= r < size and 0 <= c < size and not obs[WALLS, r, c]


def legal_actions(obs: np.ndarray) -> list[int]:
    return [
        action
        for action, move in enumerate(MOVES)
        if is_free(obs, *(center(obs) + move))
    ]


def nearest_distance(cell: np.ndarray, others: np.ndarray) -> int:
    return int(np.abs(others - cell).sum(axis=1).min())


def random_strategy(obs: np.ndarray, rng: np.random.Generator) -> int:
    """Choose one legal action at random, including staying in place."""
    return int(rng.choice(legal_actions(obs)))


def greedy(obs: np.ndarray, rng: np.random.Generator, sign: int) -> int:
    opponents = np.argwhere(obs[OPPONENTS])

    if len(opponents) == 0:
        return random_strategy(obs, rng)

    actions = legal_actions(obs)

    scores = [
        sign * nearest_distance(center(obs) + MOVES[action], opponents)
        for action in actions
    ]

    best = [
        action
        for action, score in zip(actions, scores)
        if score == max(scores)
    ]

    return int(rng.choice(best))


def greedy_pursuer(obs: np.ndarray, rng: np.random.Generator) -> int:
    return greedy(obs, rng, -1)


def greedy_evader(obs: np.ndarray, rng: np.random.Generator) -> int:
    return greedy(obs, rng, 1)


class CountBasedEvader:
    """
    Count-Based Exploration strategy.

    The strategy prefers cells that:
    1. Are farther away from visible pursuers.
    2. Have been visited fewer times.

    Visit counts use actual world coordinates and are updated
    by the game loop after the arena completes each movement.
    """

    def __init__(self, beta: float = 2.0):
        if beta < 0:
            raise ValueError("beta must be non-negative")

        self.beta = beta
        self.visit_counts: dict[tuple[int, int], int] = {}

    def reset(self) -> None:
        """Clear visit history at the beginning of an episode."""
        self.visit_counts.clear()

    def record_visit(self, position: np.ndarray) -> None:
        """Record the actual position occupied by the evader."""
        cell = (int(position[0]), int(position[1]))
        self.visit_counts[cell] = self.visit_counts.get(cell, 0) + 1

    def choose_action(
        self,
        obs: np.ndarray,
        rng: np.random.Generator,
        current_position: np.ndarray,
    ) -> int:
        """Choose a legal action using distance and exploration bonus."""
        actions = legal_actions(obs)

        if not actions:
            return STAY

        opponents = np.argwhere(obs[OPPONENTS])
        local_center = center(obs)

        scored_actions = []

        for action in actions:
            move = MOVES[action]

            # Candidate position in the global arena.
            next_position = current_position + move
            cell = (int(next_position[0]), int(next_position[1]))

            # Number of previous visits to this candidate cell.
            visits = self.visit_counts.get(cell, 0)

            # Intrinsic count-based exploration bonus.
            bonus = self.beta / np.sqrt(visits + 1)

            # Distance from the nearest visible pursuer.
            if len(opponents) > 0:
                local_next_position = local_center + move
                distance = nearest_distance(local_next_position, opponents)
            else:
                distance = 0

            # Evader maximises distance and exploration bonus.
            score = distance + bonus

            scored_actions.append((action, score))

        best_score = max(score for _, score in scored_actions)

        best_actions = [
            action
            for action, score in scored_actions
            if np.isclose(score, best_score)
        ]

        return int(rng.choice(best_actions))


def astar_pursuer(obs: np.ndarray, rng: np.random.Generator) -> int:
    """Find a shortest route within the view to a cell next to a visible evader."""
    evaders = np.argwhere(obs[OPPONENTS])

    if len(evaders) == 0:
        return random_strategy(obs, rng)

    start = tuple(center(obs))

    def heuristic(cell):
        # Capture happens at distance <= 1.
        return max(0, nearest_distance(np.array(cell), evaders) - 1)

    frontier = [(heuristic(start), 0, start, STAY)]
    costs = {start: 0}

    while frontier:
        _, cost, cell, first_action = heapq.heappop(frontier)

        if cost != costs[cell]:
            continue

        if heuristic(cell) == 0:
            return first_action

        for action, move in enumerate(MOVES):
            if action == STAY:
                continue

            next_cell = (cell[0] + move[0], cell[1] + move[1])

            if not is_free(obs, *next_cell):
                continue

            new_cost = cost + 1

            if new_cost < costs.get(next_cell, float("inf")):
                costs[next_cell] = new_cost

                first = action if cell == start else first_action
                priority = new_cost + heuristic(next_cell)

                heapq.heappush(
                    frontier,
                    (priority, new_cost, next_cell, first),
                )

    return STAY


EVADER_STRATEGIES: dict[str, Strategy] = {
    "random": random_strategy,
    "greedy": greedy_evader,
}

PURSUER_STRATEGIES: dict[str, Strategy] = {
    "random": random_strategy,
    "greedy": greedy_pursuer,
    "astar": astar_pursuer,
}
