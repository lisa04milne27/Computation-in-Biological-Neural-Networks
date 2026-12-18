import argparse


def main():
    # ADDED: select backpropagation/Adam or the existing complex-synapse runner.
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("dsef", "adam"), default="dsef")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--bp-batch-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.method == "adam":
        from metalearners.jax_adam_runner import run_adam

        run_adam(args.learning_rate, args.episodes, args.batch_size, args.seed)
    else:
        from metalearners.jax_rnn_runner import main_jax_runner

        main_jax_runner(bp_batch_size=args.bp_batch_size, episodes=args.episodes)

if __name__ == "__main__":
    main()

