"""STEP 1: download the T20 match files from Cricsheet (https://cricsheet.org).

The data is free to use under an open licence, as long as Cricsheet is credited.
Files that are already in the "data" folder are not downloaded again.
To get newer matches later, delete the zip files in "data" and run this again.
"""
import email.utils
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

# short name -> (file on Cricsheet, readable name)
LEAGUES = {
    "t20i": ("t20s_male_json.zip", "T20 internationals (men)"),
    "ipl": ("ipl_json.zip", "Indian Premier League"),
    "psl": ("psl_json.zip", "Pakistan Super League"),
    "bpl": ("bpl_json.zip", "Bangladesh Premier League"),
    "bbl": ("bbl_json.zip", "Big Bash League"),
    "ntb": ("ntb_json.zip", "T20 Blast (England)"),
    "sma": ("sma_json.zip", "Syed Mushtaq Ali Trophy (India)"),
}
BASE = "https://cricsheet.org/downloads/"
PEOPLE = "https://cricsheet.org/register/people.csv"


def fetch(url, target):
    """Download to a temporary name first, so a broken download is never kept."""
    part = target.with_name(target.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "cricket-t20-study/1.0"})
    with urllib.request.urlopen(request, timeout=120) as reply, open(part, "wb") as out:
        while True:
            block = reply.read(1 << 20)
            if not block:
                break
            out.write(block)
    if target.suffix == ".zip" and not zipfile.is_zipfile(part):
        part.unlink()
        raise ValueError("the file that arrived is not a valid zip")
    part.replace(target)


def changed(url, target):
    """Ask whether the file on the website is newer than ours, without downloading it."""
    since = email.utils.formatdate(target.stat().st_mtime, usegmt=True)
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "cricket-t20-study/1.0",
                                                                  "If-Modified-Since": since})
    try:
        with urllib.request.urlopen(request, timeout=60) as reply:
            stamp = reply.headers.get("Last-Modified")
            return not stamp or email.utils.parsedate_to_datetime(stamp).timestamp() > target.stat().st_mtime
    except urllib.error.HTTPError as error:
        return error.code != 304
    except OSError:
        return False


def main(refresh=False):
    DATA.mkdir(exist_ok=True)
    problems = []
    jobs = [(BASE + f, DATA / f, label) for f, label in LEAGUES.values()]
    jobs.append((PEOPLE, DATA / "people.csv", "Player register"))
    for url, target, label in jobs:
        if target.exists() and not (refresh and changed(url, target)):
            print(f"  have it already : {label}")
            continue
        for attempt in (1, 2):
            try:
                print(f"  downloading     : {label} ...", flush=True)
                fetch(url, target)
                print(f"                    done, {target.stat().st_size / 1e6:.1f} MB")
                break
            except Exception as error:  # keep going, report at the end
                print(f"                    failed: {error}")
                if attempt == 2:
                    problems.append((label, url))
                time.sleep(3)
        time.sleep(1)  # be polite to a free service
    if problems:
        print("\n  These files could not be downloaded. Open each link in your browser")
        print("  and save the file, without unzipping it, into the 'data' folder:")
        for label, url in problems:
            print(f"    {label}: {url}")
    return problems


if __name__ == "__main__":
    main()
