import csv
from io import TextIOWrapper
from os import getpid
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen


DATA_DIR = Path(__file__).resolve().parent / "data"
SOURCES = {
    "creditcard.csv": "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv",
    "bank-full.csv": "https://archive.ics.uci.edu/static/public/222/data.csv",
    "spambase.csv": "https://archive.ics.uci.edu/static/public/94/data.csv",
}


def download_csv(url, path, filename):
    with urlopen(url, timeout=60) as response:
        if filename == "creditcard.csv":
            with path.open("wb") as output:
                copyfileobj(response, output)
            return

        with (
            TextIOWrapper(response, encoding="utf-8", newline="") as source,
            path.open("w", encoding="utf-8", newline="") as output,
        ):
            reader = csv.reader(source)
            header = next(reader)
            if filename == "bank-full.csv":
                header[header.index("day_of_week")] = "day"
                rows = (["unknown" if value == "NaN" else value for value in row] for row in reader)
            else:
                header[header.index("Class")] = "spam"
                rows = reader

            writer = csv.writer(output, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)


def main():
    DATA_DIR.mkdir(exist_ok=True)
    for filename, url in SOURCES.items():
        destination = DATA_DIR / filename
        if destination.is_file():
            print(f"Using {destination}", flush=True)
            continue

        print(f"Downloading {filename}...", flush=True)
        partial = DATA_DIR / f".{filename}.{getpid()}.part"
        try:
            download_csv(url, partial, filename)
            destination.hardlink_to(partial)
        except FileExistsError:
            print(f"Using {destination}", flush=True)
        else:
            print(f"Saved {destination}", flush=True)
        finally:
            partial.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
