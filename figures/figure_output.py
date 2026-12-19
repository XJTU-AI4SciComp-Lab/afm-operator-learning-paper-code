"""Keep rendered figures separate from code, datasets and training outputs."""

from pathlib import Path


def output_directory(parser, directory, *protected):
    out = directory.resolve()
    if any(out.is_relative_to(root) for root in protected) or any(
        (parent / "pyproject.toml").is_file() and (parent / "src").is_dir()
        for parent in (out, *out.parents)
    ):
        parser.error("Choose --out outside the source checkout and training outputs")
    return out


def save_figure(fig, out: Path, name, **options):
    import matplotlib.pyplot as plt

    try:
        out.mkdir(parents=True, exist_ok=True)
        for suffix in ("png", "pdf"):
            path = out / f"{name}.{suffix}"
            if path.is_symlink() or (path.exists() and path.stat().st_nlink > 1):
                raise ValueError(f"Refusing a linked output file: {path}")
            fig.savefig(path, **options)
            print(path)
    finally:
        plt.close(fig)
