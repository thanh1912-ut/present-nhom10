import argparse

from models.model import build_model
from utils.helpers import count_parameters, default_horizons, model_profiles, resolve_model_config, supported_models


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Audit trainable parameter parity across the 4 coursework models')
    parser.add_argument('--profiles', nargs='+', default=list(supported_models), choices=sorted(model_profiles),
                        help='model profiles to audit')
    parser.add_argument('--horizons', nargs='+', type=int, default=list(default_horizons),
                        help='forecast horizons to inspect')
    parser.add_argument('--seq-len', type=int, default=96, help='lookback length')
    parser.add_argument('--label-len', type=int, default=48, help='decoder start token length')
    parser.add_argument('--num-features', type=int, default=14, help='number of variates')
    parser.add_argument('--stamp-dim', type=int, default=5, help='number of calendar features')
    return parser.parse_args(argv)


def profile_table(names, horizons, seq_len=96, label_len=48, num_features=14, stamp_dim=5):
    table = {}
    for name in names:
        counts = {}
        for h in horizons:
            cfg = resolve_model_config(name, {'seq_len': seq_len, 'label_len': label_len, 'pred_len': int(h),
                                              'num_features': num_features, 'stamp_dim': stamp_dim})
            counts[int(h)] = count_parameters(build_model(cfg))['trainable']
        table[name] = counts
    return table


def main(argv=None):
    args = parse_args(argv)
    table = profile_table(args.profiles, args.horizons, args.seq_len, args.label_len, args.num_features, args.stamp_dim)
    header = f"{'Profile':<14} | " + ' | '.join(f'H={h:<7}' for h in args.horizons) + ' | Mean Params'
    print(header)
    print('-' * len(header))
    for name in args.profiles:
        vals = [table[name][int(h)] for h in args.horizons]
        mean_val = int(round(sum(vals) / len(vals)))
        print(f'{name:<14} | ' + ' | '.join(f'{v:>9,}' for v in vals) + f' | {mean_val:>11,}')
    return table


if __name__ == '__main__':
    main()
