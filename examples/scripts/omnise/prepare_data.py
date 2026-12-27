"""Validate annotations and add the target completions.

python examples/scripts/omnise/prepare_data.py annotations.jsonl --output train.jsonl
"""

import argparse
import json
from collections import Counter
from itertools import chain

from trl.experimental.omnise.data import convert_records, read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="Annotation files in JSONL format.")
    parser.add_argument("--output", required=True, help="Output file in JSONL format.")
    args = parser.parse_args()

    stats = Counter()
    records = convert_records(chain.from_iterable(read_rows(path) for path in args.inputs), stats)
    with open(args.output, "w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(stats, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
