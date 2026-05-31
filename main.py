import argparse

from src.XAgent import XAgen


def parse_args():
    parser = argparse.ArgumentParser(description="Run XAgent.")
    parser.add_argument(
        "--model",
        default=None,
        help="Model key in config.yaml. Defaults to config.yaml default_model.",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to model config file.",
    )
    parser.add_argument(
        "--code-root",
        default=None,
        help="Default root_dir shown to the code_run tool.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print tool calls and tool results while running.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    agent = XAgen(
        model_key=args.model,
        config_path=args.config,
        code_run_root_dir=args.code_root,
        verbose=args.verbose,
    )
    agent.outer_loop()


if __name__ == "__main__":
    main()
