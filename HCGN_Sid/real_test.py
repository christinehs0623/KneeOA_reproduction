"""Evaluate validation-selected HCGN checkpoints on the fixed shared test set."""
from protocol_training import evaluate, evaluation_parser


def main():
    evaluate(evaluation_parser().parse_args())


if __name__ == '__main__':
    main()
