"""Fetch daily page views for a fixed list of English Wikipedia articles
from the Wikimedia REST API (CC0) into data/pageviews.csv.

Only human traffic ("user" agent type) on all platforms, 2016-01-01 to
2026-11-30. The article list is fixed so the dataset is reproducible.
"""

import csv
import json
import pathlib
import time
import urllib.parse
import urllib.error
import urllib.request

ARTICLES = [
    # Steady reference topics
    "Python_(programming_language)", "Linux", "Mathematics", "Photosynthesis", "Albert_Einstein",
    "World_War_II", "Roman_Empire", "Periodic_table", "DNA", "Pythagorean_theorem",
    "Shakespeare", "Mount_Everest", "Amazon_River", "Moon", "Solar_System",
    # Seasonal: holidays, sports, weather
    "Christmas", "Halloween", "Thanksgiving", "Easter", "Valentine's_Day",
    "Super_Bowl", "FIFA_World_Cup", "Wimbledon_Championships", "Tour_de_France", "Hurricane",
    "Daylight_saving_time", "Summer_solstice", "Black_Friday_(shopping)", "New_Year's_Eve",
    "Academy_Awards",
    # Technology with trends
    "Machine_learning", "Artificial_intelligence", "Bitcoin", "Cloudflare", "JavaScript",
    "Rust_(programming_language)", "Kubernetes", "Docker_(software)", "GitHub", "Git",
    "Large_language_model", "Transformer_(deep_learning_architecture)", "Deep_learning",
    "Neural_network_(machine_learning)", "Cryptography",
    # Places and general interest
    "New_York_City", "London", "Tokyo", "Paris", "Iceland",
    "Coffee", "Chess", "Basketball", "Cat", "Dog",
    "Pizza", "Sushi", "Yoga", "Marathon", "Olympic_Games",
]
START, END = "20160101", "20261130"
OUT = pathlib.Path(__file__).resolve().parent.parent / "data" / "pageviews.csv"
API = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
       "en.wikipedia/all-access/user/{}/daily/{}/{}")
HEADERS = {"User-Agent": "wikipedia-traffic-forecast/1.0 (open-source research script)"}


def fetch(url: str, tries: int = 6) -> list[dict]:
    """GET with backoff: the API answers 429 when called too quickly."""
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS)) as r:
                return json.load(r)["items"]
        except urllib.error.HTTPError as err:
            if err.code != 429 or attempt == tries - 1:
                raise
            time.sleep(2 ** attempt * 2)
    raise RuntimeError("unreachable")


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    if OUT.exists():
        print(f"already have {OUT}")
        return
    rows = []
    for title in ARTICLES:
        url = API.format(urllib.parse.quote(title, safe=""), START, END)
        items = fetch(url)
        rows += [(title, i["timestamp"][:8], i["views"]) for i in items]
        print(f"{title}: {len(items)} days", flush=True)
        time.sleep(1.0)  # stay well under the API's rate limit
    with OUT.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["article", "date", "views"])
        w.writerows(rows)
    print(f"saved {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
