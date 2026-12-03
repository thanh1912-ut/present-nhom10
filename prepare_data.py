import argparse
import json

from dataset.jena import default_data_dir, prepare_jena_data


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Preprocess raw Jena Climate CSV into train-fitted Z-score arrays')
    parser.add_argument('--raw-csv', required=True, help='path to jena_climate_2009_2016.csv')
    parser.add_argument('--output-dir', default=str(default_data_dir), help='destination folder for preprocessed arrays')
    parser.add_argument('--train-ratio', type=float, default=0.7, help='chronological train split ratio')
    parser.add_argument('--test-ratio', type=float, default=0.2, help='chronological test split ratio')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    meta = prepare_jena_data(args.raw_csv, args.output_dir, train_ratio=args.train_ratio, test_ratio=args.test_ratio)
    print(json.dumps(meta, indent=1))
    return meta


if __name__ == '__main__':
    main()
