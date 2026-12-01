
import heapq
from collections.abc import Callable

import numpy as np

from tag.arena import MOVES, OPPONENTS, STAY, VISITS, WALLS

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
    """Choose one legal action at random, including staying."""
    return int(rng.choice(legal_actions(obs)))


def greedy(
    obs: np.ndarray,
    rng: np.random.Generator,
    sign: int,
) -> int:
    opponents = np.argwhere(obs[OPPONENTS])

    if len(opponents) == 0:
        return random_strategy(obs, rng)

    actions = legal_actions(obs)

    scores = [
        sign * nearest_distance(
            center(obs) + MOVES[action],
            opponents,
        )
        for action in actions
    ]

    best_score = max(scores)

    best_actions = [
        action
        for action, score in zip(actions, scores)
        if score == best_score
    ]

    return int(rng.choice(best_actions))


def greedy_pursuer(
    obs: np.ndarray,
    rng: np.random.Generator,
) -> int:
    return greedy(obs, rng, -1)


def greedy_evader(
    obs: np.ndarray,
    rng: np.random.Generator,
) -> int:
    return greedy(obs, rng, 1)


def count_based_evader(
    obs: np.ndarray,
    rng: np.random.Generator,
    beta: float = 2.0,
) -> int:
    """
    Count-Based Exploration strategy for the evader.

    It combines distance from pursuers with an intrinsic
    exploration bonus based on the number of visits to a cell.

    Bonus(s) = beta / sqrt(N(s) + 1)
    """

    if beta < 0:
        raise ValueError("beta must be non-negative")

    actions = legal_actions(obs)

    if not actions:
        return STAY

    opponents = np.argwhere(obs[OPPONENTS])
    middle = obs.shape[1] // 2

    scores = []

    for action in actions:
        move = MOVES[action]

        # Candidate cell in the local observation.
        row = middle + int(move[0])
        col = middle + int(move[1])

        # Actual recorded visits to the candidate cell.
        visits = int(obs[VISITS, row, col])

        # Intrinsic exploration reward.
        exploration_bonus = beta / np.sqrt(visits + 1)

        # Distance from the nearest pursuer.
        if len(opponents) > 0:
            distance = nearest_distance(
                np.array([row, col]),
                opponents,
            )
        else:
            distance = 0

        # The evader prefers safety and exploration.
        score = distance + exploration_bonus

        scores.append((action, score))

    best_score = max(score for _, score in scores)

    best_actions = [
        action
        for action, score in scores
        if np.isclose(score, best_score)
    ]

    return int(rng.choice(best_actions))


def astar_pursuer(
    obs: np.ndarray,
    rng: np.random.Generator,
) -> int:
    """Find a shortest route to a cell next to a visible evader."""

    evaders = np.argwhere(obs[OPPONENTS])

    if len(evaders) == 0:
        return random_strategy(obs, rng)

    start = tuple(center(obs))

    def heuristic(cell):
        return max(
            0,
            nearest_distance(np.array(cell), evaders) - 1,
        )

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

            next_cell = (
                cell[0] + int(move[0]),
                cell[1] + int(move[1]),
            )

            if not is_free(obs, *next_cell):
                continue

            new_cost = cost + 1

            if new_cost < costs.get(next_cell, float("inf")):
                costs[next_cell] = new_cost

                first = (
                    action
                    if cell == start
                    else first_action
                )

                priority = new_cost + heuristic(next_cell)

                heapq.heappush(
                    frontier,
                    (priority, new_cost, next_cell, first),
                )

    return STAY


EVADER_STRATEGIES: dict[str, Strategy] = {
    "random": random_strategy,
    "greedy": greedy_evader,
    "count": count_based_evader,
}

PURSUER_STRATEGIES: dict[str, Strategy] = {
    "random": random_strategy,
    "greedy": greedy_pursuer,
    "astar": astar_pursuer,
}
