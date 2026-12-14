"""`ganglion` command line: split -> train-seg -> train-cls, `all` for the whole pipeline, `ablate` for the ablation."""
import argparse
import os


def _training_args(p):
    p.add_argument("--epochs", type=int, help="override num_epochs (default 100)")
    p.add_argument("--batch-size", type=int, help="override batch_size (default 2)")
    p.add_argument("--num-workers", type=int, default=2)


def _overrides(args):
    cfg = {}
    if args.epochs is not None:
        cfg["num_epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    return cfg


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ganglion", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("split", help="stratified train/val/test split + COCO jsons")
    p.add_argument("--images", required=True, help="raw image dir")
    p.add_argument("--labels", required=True, help="YOLO polygon label dir (*.txt)")
    p.add_argument("--out", default="runs/splits")

    p = sub.add_parser("train-seg", help="stage 1: train + test the segmentation model")
    p.add_argument("--splits", default="runs/splits")
    p.add_argument("--out", default="runs/seg")
    _training_args(p)

    p = sub.add_parser("train-cls", help="stage 2: train + test the classifier")
    p.add_argument("--splits", default="runs/splits")
    p.add_argument("--seg-ckpt", default="runs/seg/best_m2f_swin_extended_f1.pth")
    p.add_argument("--out", default="runs/cls")
    _training_args(p)

    p = sub.add_parser("all", help="split -> train-seg -> train-cls")
    p.add_argument("--images", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--out", default="runs", help="writes splits/, seg/, cls/ under this dir")
    _training_args(p)

    p = sub.add_parser("ablate", help="retrain with components switched off; writes ablation_results.csv")
    p.add_argument("--splits", default="runs/splits")
    p.add_argument("--out", default="runs/ablation")
    p.add_argument("--only", nargs="+", help="variant names (the baseline `full` always runs first)")
    _training_args(p)

    args = parser.parse_args(argv)

    # Imported lazily so `ganglion --help` stays fast.
    from .classification import train_classifier
    from .data import prepare_splits
    from .segmentation import train_segmentation

    if args.cmd == "split":
        prepare_splits(args.images, args.labels, args.out)
    elif args.cmd == "train-seg":
        train_segmentation(args.splits, args.out, _overrides(args), args.num_workers)
    elif args.cmd == "train-cls":
        train_classifier(args.splits, args.seg_ckpt, args.out, _overrides(args), args.num_workers)
    elif args.cmd == "ablate":
        from .ablation import run_ablation
        run_ablation(args.splits, args.out, _overrides(args), args.num_workers, args.only)
    elif args.cmd == "all":
        splits = os.path.join(args.out, "splits")
        prepare_splits(args.images, args.labels, splits)
        seg_ckpt = train_segmentation(splits, os.path.join(args.out, "seg"),
                                      _overrides(args), args.num_workers)
        train_classifier(splits, seg_ckpt, os.path.join(args.out, "cls"),
                         _overrides(args), args.num_workers)


if __name__ == "__main__":
    main()
