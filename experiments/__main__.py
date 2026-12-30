import argparse
import sys
from importlib.util import find_spec


def main():
    parser = argparse.ArgumentParser(
        prog="python -m experiments",
        description="Run the term recognition and efficiency experiments.",
    )
    commands = parser.add_subparsers(dest="experiment", required=True)

    quality = commands.add_parser(
        "quality", help="recognition quality and corpus statistics"
    )
    quality.add_argument(
        "--tokenizer-workers",
        type=int,
        default=10 if sys.platform == "linux" else 1,
        metavar="COUNT",
        help="number of processes for tokenization (default %(default)s)",
    )

    benchmark = commands.add_parser("benchmark", help="runtime, storage and memory")
    benchmark.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="device for spaCy inference (default %(default)s)",
    )

    for command in (quality, benchmark):
        command.add_argument(
            "--skip-wikitext-103",
            action="store_true",
            help="use only ACTER and WikiText-2",
        )

    args = parser.parse_args()
    if args.experiment == "quality":
        if args.tokenizer_workers < 1:
            quality.error("--tokenizer-workers must be positive")

        from .quality import run_quality

        run_quality(args.skip_wikitext_103, args.tokenizer_workers)
        return

    if sys.platform != "linux":
        benchmark.error("This benchmark uses Linux peak RSS units.")

    use_cuda = args.device == "cuda"
    if use_cuda and find_spec("cupy") is None:
        benchmark.error("CUDA needs CuPy. Add --extra gpu to uv run.")

    from .efficiency import run_benchmark

    run_benchmark(args.skip_wikitext_103, gpu=use_cuda)


if __name__ == "__main__":
    main()
