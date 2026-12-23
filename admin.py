import os

import argparse
import yaml


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    parser = argparse.ArgumentParser(description='Train / test / visualize segmentation models')
    parser.add_argument(
        '--config',
        '-c',
        type=str,
        default=os.path.join(ROOT_DIR, 'config/train_config.yaml'),
        help='Path to the training config yaml file',
    )
    parser.add_argument(
        '--mode',
        type=str,
        default=None,
        choices=['train', 'test', 'validation', 'visualize'],
        help='Override MODE in config',
    )
    parser.add_argument('--model', type=str, default=None, help='Override MODEL in config')
    parser.add_argument('--resume', type=str, default=None, help='Override RESUME checkpoint path')
    return parser.parse_args()


def main():
    args = parse_args()
    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(ROOT_DIR, config_path)
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    if args.mode is not None:
        config['MODE'] = args.mode
    if args.model is not None:
        config['MODEL'] = args.model
    if args.resume is not None:
        config['RESUME'] = args.resume

    from collector import collector

    return collector()(config)


if __name__ == '__main__':
    main()
