from pathlib import Path
from shutil import copyfileobj
from urllib.error import HTTPError, URLError
from urllib.request import urlopen


malrulelib_commit = "8ddedfb637405ae1dc7483b068e3df39b9b7b575"
data_dir = Path("data/malrulelib")
files = ("raw_data.csv", "experiment_pairs.csv")


def download_file(name):
    target = data_dir / name

    if target.exists() and target.stat().st_size > 0:
        print(f"found: {target}")
        return

    url = (
        "https://raw.githubusercontent.com/sonkar-lab/malrulelib/"
        f"{malrulelib_commit}/data/{name}"
    )
    partial = target.with_suffix(target.suffix + ".part")

    try:
        with urlopen(url) as response, open(partial, "wb") as file:
            copyfileobj(response, file)
    except (HTTPError, URLError) as error:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"failed to download {name}: {error}") from error

    if partial.stat().st_size == 0:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"downloaded file is empty: {name}")

    partial.replace(target)
    print(f"downloaded: {target}")


def main():
    data_dir.mkdir(parents=True, exist_ok=True)

    for name in files:
        download_file(name)

    print(f"MalRuleLib commit: {malrulelib_commit}")
    print("dataset ready")


if __name__ == "__main__":
    main()
