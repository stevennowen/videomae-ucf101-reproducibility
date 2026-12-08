import os
import ssl
import subprocess
from pathlib import Path
from urllib.request import urlopen

import certifi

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
    # The Windows certificate store may lack the root that signs the UCF server.
    context = ssl.create_default_context()
    context.load_verify_locations(certifi.where())

    partial = target.with_name(f"{target.name}.part")
    received, shown = 0, -5
    with urlopen(url, context=context) as response, partial.open("wb") as file:
        total = int(response.headers["Content-Length"])
        while chunk := response.read(1 << 20):
            file.write(chunk)
            received += len(chunk)
            percent = 100 * received // total
            if percent >= shown + 5:
                shown = percent
                print(f"{target.name}  {percent}%")

    if received != total:
        raise OSError(f"{target.name} stopped at {received} of {total} bytes, run this again")
    partial.replace(target)
