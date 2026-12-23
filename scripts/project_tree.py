"""Write the complete meaningful workspace tree, excluding environment caches."""

from pathlib import Path


# Menyimpan daftar folder dan file proyek agar susunan kode mudah ditemukan.
def main():
    root = Path(__file__).resolve().parents[1]
    target = root / "docs" / "PROJECT_TREE.txt"
    target.touch(exist_ok=True)
    ignored = {
        ".git",
        ".pytest_cache",
        "__pycache__",
        ".venv",
        "build",
        "dist",
        "artifacts",
        "data",
        "runs",
        ".smoke",
    }
    lines = [root.name + "/"]

    # Menelusuri folder secara bertingkat sambil melewati cache tertentu agar daftar
    # proyek tetap berguna.
    def walk(folder, prefix=""):
        children = sorted(
            (
                path
                for path in folder.iterdir()
                if path.name not in ignored and not path.name.endswith(".egg-info")
            ),
            key=lambda path: (not path.is_dir(), path.name.lower()),
        )
        for index, child in enumerate(children):
            last = index == len(children) - 1
            lines.append(
                prefix
                + ("`-- " if last else "|-- ")
                + child.name
                + ("/" if child.is_dir() else "")
            )
            if child.is_dir() and child.name != "hf_cache":
                walk(child, prefix + ("    " if last else "|   "))

    walk(root)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote docs/PROJECT_TREE.txt")


if __name__ == "__main__":
    main()
