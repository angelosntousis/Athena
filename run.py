"""One lazy command interface for the research workflow."""
import argparse
import importlib

# (module, function, arguments to prepend). Commands load only their own stage.
ROUTES = {
    "data": ("baselines", "main", ["data"]),
    "representations": ("embeddings", "main", []),
    "train": {
        "sparse": ("baselines", "main", ["run"]),
        "sweep": ("baselines", "main", ["sweep"]),
        "encoders": ("training", "main", ["train"]),
    },
    "prompt": {
        "zero-shot": ("prompting", "zero_shot_main", []),
        "few-shot": ("prompting", "few_shot_main", []),
        "merge": ("prompting", "merge_main", []),
    },
    "post-train": {
        "prepare": ("finetuning", "prepare_main", []),
        "train": ("finetuning", "main", []),
    },
    "evaluate": {
        "sparse": ("baselines", "main", ["compare"]),
        "rating-rule": ("baselines", "main", ["rule"]),
        "embedding-probe": ("embeddings", "probe_main", []),
        "audit": ("finetuning", "audit_main", []),
        "report": ("finetuning", "report_main", []),
        "adapter": ("finetuning", "verify_main", []),
        "features": ("evaluation", "features_main", []),
        "error-analysis": ("evaluation", "error_analysis_main", []),
        "prompt-effects": ("evaluation", "prompt_effects_main", []),
    },
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python run.py", description="Data → representations → training/adaptation → evaluation",
        epilog="Use COMMAND --help for its options. Help never starts training.",
    )
    commands = parser.add_subparsers(dest="stage", required=True)
    for name, route in ROUTES.items():
        if isinstance(route, dict):
            group = commands.add_parser(name, help=" / ".join(route))
            sub = group.add_subparsers(dest="action", required=True)
            for action, handler in route.items():
                leaf = sub.add_parser(action, add_help=False)
                leaf.set_defaults(handler=handler)
        else:
            leaf = commands.add_parser(name, add_help=False)
            leaf.set_defaults(handler=route)
    args, remainder = parser.parse_known_args(argv)
    module, function, prefix = args.handler
    return getattr(importlib.import_module("src." + module), function)(prefix + remainder)


if __name__ == "__main__":
    main()
