"""Train HCGN on the exact shared Joint-KneeOA patient folds."""
from protocol_training import build_model, train, train_parser


def main():
    args = train_parser().parse_args()
    train(args)


if __name__ == '__main__':
    main()
