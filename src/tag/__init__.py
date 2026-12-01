
import argparse
from functools import partial

import pygame

from tag.arena import EVADER, PURSUER, Arena
from tag.render import CELL, draw
from tag.strategies import EVADER_STRATEGIES, PURSUER_STRATEGIES


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Grid-Based Adversarial Tag Game"
    )

    parser.add_argument("-ne", "--evaders", type=int, default=1)
    parser.add_argument("-np", "--pursuers", type=int, default=3)

    parser.add_argument(
        "-e",
        "--evader",
        choices=EVADER_STRATEGIES,
        default="random",
    )

    parser.add_argument(
        "-p",
        "--pursuer",
        choices=PURSUER_STRATEGIES,
        default="random",
    )

    parser.add_argument("-s", "--seed", type=int, default=0)
    parser.add_argument("-f", "--fps", type=int, default=8)
    parser.add_argument("-r", "--radius", type=int)

    # Count-based exploration parameter.
    parser.add_argument(
        "--beta",
        type=float,
        default=2.0,
        help="Exploration bonus strength for the count-based evader",
    )

    args = parser.parse_args()

    if args.beta < 0:
        parser.error("--beta must be non-negative")

    if args.evaders < 1 or args.pursuers < 1:
        parser.error("The game needs at least one evader and one pursuer")

    # Create the game environment.
    arena = Arena(
        args.evaders,
        args.pursuers,
        args.seed,
    )

    # Select evader strategy.
    if args.evader == "count":
        evader_strategy = partial(
            EVADER_STRATEGIES["count"],
            beta=args.beta,
        )
    else:
        evader_strategy = EVADER_STRATEGIES[args.evader]

    # Select pursuer strategy.
    pursuer_strategy = PURSUER_STRATEGIES[args.pursuer]

    strategies = {
        EVADER: evader_strategy,
        PURSUER: pursuer_strategy,
    }

    # Initialise Pygame.
    pygame.init()

    h, w = arena.walls.shape

    screen = pygame.display.set_mode(
        (w * CELL, h * CELL)
    )

    pygame.display.set_caption("Grid-Based Tag Game")

    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 24)

    running = True

    while running:

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        if not arena.caught():

            actions = [
                strategies[role](
                    arena.observe(i, args.radius),
                    arena.rng,
                )
                for i, role in enumerate(arena.roles)
            ]

            arena.step(actions)

        # Render the current game state.
        draw(screen, arena, args.radius)

        label = f"{args.evader} vs {args.pursuer}"

        if args.evader == "count":
            label += f" | beta={args.beta}"

        screen.blit(
            font.render(label, True, "black", "white"),
            (4, 4),
        )

        pygame.display.flip()
        clock.tick(args.fps)

    pygame.quit()


if __name__ == "__main__":
    main()
