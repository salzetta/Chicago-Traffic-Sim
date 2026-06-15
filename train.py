"""
Chicago Traffic RL Training
============================
Trains a shared DQN to control green-phase durations across all intersections.

Usage:
    python train.py                    # 100 episodes, saves model to rl_model.pt
    python train.py --episodes 200     # longer run
    python train.py --resume           # load rl_model.pt and continue training
"""
import argparse

from simulation.graph import build_sim_graph
from simulation.simulation import SimulationEngine
from simulation.rl import SharedDQNAgent, RLTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--resume",   action="store_true")
    parser.add_argument("--model",    default="rl_model.pt")
    args = parser.parse_args()

    # Build graph once — reused across all episodes via engine.reset()
    G, intersections, road_segments = build_sim_graph(
        address="The Loop, Chicago, Illinois, USA",
        dist_m=800,
    )

    engine = SimulationEngine(intersections, road_segments, time_step_s=1.0)
    engine.seed_traffic(avg_occupancy=0.3, seed=0)

    agent = SharedDQNAgent()
    if args.resume:
        agent.load(args.model)
        print(f"Resumed from {args.model}")

    trainer = RLTrainer(agent, intersections)
    trainer.train(engine, n_episodes=args.episodes)

    agent.save(args.model)
    print(f"\nModel saved to {args.model}")


if __name__ == "__main__":
    main()
