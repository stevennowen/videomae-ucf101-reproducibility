import os
import subprocess
from pathlib import Path
from urllib.request import urlretrieve

UCF_URL = "https://www.crcv.ucf.edu/data/UCF101"
ARCHIVES = ("UCF101.rar", "UCF101TrainTestSplits-RecognitionTask.zip")

# Windows ships bsdtar, which reads zip and rar. The GNU tar that comes with Git does not.
BSDTAR = (
    str(Path(os.environ["SystemRoot"], "System32", "tar.exe")) if os.name == "nt" else "bsdtar"
)


def prepare_ucf101(data_dir: Path) -> tuple[Path, Path]:
    """Download and extract UCF101, reusing any archive already in `data_dir`.

    Returns the folder that holds the videos and the folder with the split lists.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in ARCHIVES:
        done = data_dir / f"{name}.extracted"
        if done.exists():
            continue
        archive = data_dir / name
        if not archive.exists():
            _download(f"{UCF_URL}/{name}", archive)
        print(f"Extracting {name}")
        subprocess.run([BSDTAR, "-xf", str(archive), "-C", str(data_dir)], check=True)
        done.touch()
    return data_dir, next(data_dir.rglob("testlist01.txt")).parent


def _download(url: str, target: Path) -> None:
    partial = target.with_name(f"{target.name}.part")
    shown = -5

    def report(blocks: int, block_size: int, total: int) -> None:
        nonlocal shown
        percent = min(100, 100 * blocks * block_size // total)
        if percent >= shown + 5:
            shown = percent
            print(f"{target.name}  {percent}%")

    urlretrieve(url, partial, report)
    partial.replace(target)
