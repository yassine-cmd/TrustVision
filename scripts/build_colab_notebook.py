"""
TrustVision - Builds notebooks/TrustVision_Colab.ipynb, which runs on its own in Colab.

The local modules are the source of truth. This script copies TrustVision_Master.ipynb and
adds one cell that contains the current code as a compressed archive. Checkpoints and
results are too large for a notebook, so that cell gets them from GitHub.

Run it again after changing any code:
    python -m scripts.build_colab_notebook
"""

import base64
import io
import json
import lzma
import subprocess
import tarfile
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "notebooks" / "TrustVision_Master.ipynb"
OUTPUT = ROOT / "notebooks" / "TrustVision_Colab.ipynb"
EMBEDDED = ["src", "scripts", "tests", "configs", "factory_line", "requirements.txt", "pytest.ini"]

SETUP_CELL = '''\
#@title Code du projet (généré par scripts/build_colab_notebook.py, ne pas modifier ici)
import base64
import io
import tarfile

PROJECT_DIR = Path("/content/TrustVision")
CODE_ARCHIVE = """
@@CODE@@
"""

if not PROJECT_DIR.exists():  # checkpoints/ et results/ viennent de GitHub
    repo_url = "https://github.com/yassine-cmd/TrustVision.git"
    subprocess.run(["git", "clone", "-q", "--depth", "1", repo_url, str(PROJECT_DIR)], check=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE_ARCHIVE)), mode="r:xz") as archive:
    archive.extractall(PROJECT_DIR, filter="data")
os.chdir(PROJECT_DIR)
print("Code du projet extrait dans", PROJECT_DIR)
'''


def list_code_files() -> list:
    """Tracked and new files of the project, without the ones ignored by Git."""
    command = ["git", "ls-files", "-co", "--exclude-standard", "-z", "--", *EMBEDDED]
    output = subprocess.run(command, cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")
    return sorted(name for name in output.split("\0") if name and (ROOT / name).is_file())


def pack_code(names: list) -> str:
    """Compresses the files into a base64 text. The same files always give the same text."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name in names:
            data = (ROOT / name).read_bytes()
            if b"\0" not in data:  # text file: Linux line endings
                data = data.replace(b"\r\n", b"\n")
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    encoded = base64.b64encode(lzma.compress(buffer.getvalue(), preset=9)).decode("ascii")
    return "\n".join(textwrap.wrap(encoded, 4000))


def main() -> None:
    names = list_code_files()
    notebook = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"], cell["execution_count"] = [], None

    setup = {
        "cell_type": "code",
        "execution_count": None,
        "id": "project-code",
        "metadata": {"cellView": "form"},
        "outputs": [],
        "source": SETUP_CELL.replace("@@CODE@@", pack_code(names)).splitlines(keepends=True),
    }
    position = next(i for i, c in enumerate(notebook["cells"]) if "".join(c["source"]).startswith("# 0.2 "))
    notebook["cells"].insert(position, setup)

    OUTPUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{OUTPUT.name}: {len(names)} files embedded, {OUTPUT.stat().st_size / 2**20:.2f} MiB")


if __name__ == "__main__":
    main()
