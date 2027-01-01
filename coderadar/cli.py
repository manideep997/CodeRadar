"""Command-line workflow."""
import argparse
import json
from pathlib import Path
from .data import build_dataset, load_rows
from .experiment import run

def main():
    parser = argparse.ArgumentParser(prog="coderadar", description="Real-code retrieval research workflow")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--root", type=Path)
    prepare.add_argument("--seed", type=int, default=42)
    train = sub.add_parser("train")
    train.add_argument("--epochs", type=int, default=12)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--batch-size", type=int, default=64)
    serve = sub.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.command == "prepare":
        print(json.dumps(build_dataset(args.data, args.root, args.seed),indent=2))
    elif args.command == "train":
        print(json.dumps(run(load_rows(args.data/"pairs.jsonl"),args.artifacts,args.epochs,args.seed,args.batch_size),indent=2))
    else:
        import uvicorn
        from .api import create_app
        uvicorn.run(create_app(args.data,args.artifacts),host=args.host,port=args.port)

if __name__ == "__main__":
    main()
