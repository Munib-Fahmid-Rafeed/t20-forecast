"""STEP 8: find each player's bowling type (pace or spin) and batting hand.

Cricsheet knows each player's ID. Wikidata uses the same ID, so players are matched
exactly, not by name. Wikidata points to the Wikipedia page, and the page's info box
says, for example, "Right-arm fast" or "Leg break googly".

Wikimedia asks every program to say who is running it. The script asks for an email
address or a web page (such as your GitHub page) and sends it only to Wikimedia.

It takes about 5 minutes. If it stops, run it again: it continues where it left off.
Text from Wikipedia is available under CC BY-SA 4.0. Wikidata is CC0.
"""
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

from step1_download import DATA
from step2_build import TABLES
from step3_form_test import RESULTS

CONTACT = ""            # you can write it here instead of typing it when asked
MIN_BALLS = 30          # look up players who bowled or faced at least this many balls
WIKIDATA = "https://query.wikidata.org/sparql"
WIKIPEDIA = "https://en.wikipedia.org/w/api.php"
CACHE = DATA / "wiki_cache.json"

SPIN = re.compile(r"spin|break|googly|orthodox|chinaman|leggie|slow(?![- ]*(?:to[- ]*)?medium)", re.I)
PACE = re.compile(r"fast|medium|seam|pace|swing|quick", re.I)


def ask(url, params, agent):
    """One polite request. Waits and tries again if the server is busy."""
    body = urllib.parse.urlencode(params).encode()
    for attempt in range(5):
        request = urllib.request.Request(url, data=body, headers={
            "User-Agent": agent, "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded"})
        try:
            with urllib.request.urlopen(request, timeout=90) as reply:
                answer = json.loads(reply.read().decode("utf-8"))
            if answer.get("error", {}).get("code") != "maxlag":
                time.sleep(1)
                return answer
            wait = 10
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504):
                detail = re.sub(r"<[^>]+>|\s+", " ", error.read().decode("utf-8", "replace"))[-400:]
                raise SystemExit(f"The server refused the request (error {error.code}): {detail}")
            after = error.headers.get("Retry-After", "")
            wait = int(after) if after.isdigit() else 15 * (attempt + 1)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            wait = 10 * (attempt + 1)
        print(f"    the server is busy, waiting {wait} seconds ...", flush=True)
        time.sleep(min(wait, 120))
    raise SystemExit("The server did not answer. Please run this file again later: it will continue.")


def clean(text):
    """Turn wiki text into plain words."""
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"<ref[^>]*/>", " ", text)
    text = re.sub(r"<ref.*?(</ref>|$)", " ", text, flags=re.S)
    text = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", text)
    for _ in range(4):   # lists keep their words, other templates (notes, sources) go
        text = re.sub(r"\{\{\s*(?:ubl|unbulleted list|plainlist|flatlist|hlist|nowrap)\s*\|([^{}]*)\}\}",
                      lambda m: m.group(1).replace("|", "; "), text, flags=re.I)
        text = re.sub(r"\{\{[^{}]*\}\}", " ", text)
    text = re.sub(r"\{\{.*", " ", text, flags=re.S)
    text = text.split("}}")[0]
    text = re.sub(r"<[^>]+>", "; ", text)
    return re.sub(r"\s+", " ", text.replace("'''", "").replace("''", "")).strip(" ;,*|")


def field(page, name):
    start = re.search(r"\{\{\s*Infobox cricketer", page, re.I)
    if not start:
        return ""
    m = re.search(r"\|\s*" + name + r"\s*=(.*?)(?=\n\s*\||\|\s*[a-z_0-9]+\s*=|\n\s*\}\}|$)",
                  hide_notes(page[start.start():]), re.I | re.S)
    return clean(m.group(1)) if m else ""


def hide_notes(text):
    """Sources can contain '|name=' and confuse the search, so remove them first."""
    text = re.sub(r"<ref[^>]*/>", "", text)
    text = re.sub(r"<ref.*?</ref>", "", text, flags=re.S)
    for _ in range(3):
        text = re.sub(r"\{\{\s*(?:efn|refn|cite|sfn|cn|citation)[^{}]*\}\}", "", text, flags=re.I)
    return text


def bowling_type(text):
    """First type named counts, e.g. 'Right-arm medium; right-arm off break' is pace."""
    s, p = SPIN.search(text), PACE.search(text)
    if not s and not p:
        return "", ""
    kind = "spin" if s and (not p or s.start() < p.start()) else "pace"
    low = text.lower()
    left = "left" in low[:(s.start() if kind == "spin" else p.start()) + 10]
    if kind == "pace":
        return kind, "left-arm pace" if left else "right-arm pace"
    if re.search(r"leg|googly|wrist|chinaman|unorthodox", low):
        return kind, "left-arm wrist spin" if left else "leg spin"
    return kind, "left-arm orthodox" if left or "orthodox" in low else "off spin"


def hand(text):
    m = re.search(r"left|right", text, re.I)
    return m.group(0).lower() if m else ""


def main():
    RESULTS.mkdir(exist_ok=True)
    text = {"player_id": str}
    bat = pd.read_csv(TABLES / "batting.csv", dtype=text).groupby("player_id").agg(
        player=("player", "last"), faced=("balls", "sum"))
    bowl = pd.read_csv(TABLES / "bowling.csv", dtype=text).groupby("player_id").agg(
        name=("player", "last"), bowled=("balls", "sum"))
    both = bat.join(bowl, how="outer")
    both["player"] = both["player"].fillna(both.pop("name"))
    both = both.fillna({"faced": 0, "bowled": 0})
    both = both[(both["faced"] >= MIN_BALLS) | (both["bowled"] >= MIN_BALLS)]
    people = pd.read_csv(DATA / "people.csv", dtype=str)
    keys = {}
    for r in people.itertuples():
        for k in (r.key_cricinfo, r.key_cricinfo_2, r.key_cricinfo_3):
            if isinstance(k, str) and r.identifier in both.index:
                keys[k.strip()] = r.identifier
    print(f"  {len(both):,} players to look up")

    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {"titles": {}, "asked": [], "pages": {}}
    todo = [k for k in keys if k not in set(cache["asked"])]
    if todo or [t for t in cache["titles"].values() if t not in cache["pages"]]:
        contact = CONTACT.strip() or input("  Type an email address or web page, so Wikimedia can contact you "
                                           "if there is a problem, then press Enter: ").strip()
        if "@" not in contact and "." not in contact:
            raise SystemExit("Wikimedia requires a real contact. Please run this again and type one.")
        agent = f"CricketT20Study/1.0 ({contact}) python-urllib"

        def save():
            CACHE.write_text(json.dumps(cache), encoding="utf-8")

        for i in range(0, len(todo), 250):
            part = todo[i:i + 250]
            query = ("SELECT ?id ?title WHERE { VALUES ?id { " + " ".join(json.dumps(k) for k in part) + " } "
                     "?p wdt:P2697 ?id . ?a schema:about ?p ; schema:isPartOf <https://en.wikipedia.org/> ; "
                     "schema:name ?title . }")
            for row in ask(WIKIDATA, {"query": query, "format": "json"}, agent)["results"]["bindings"]:
                cache["titles"][row["id"]["value"]] = row["title"]["value"]
            cache["asked"] += part
            save()
            print(f"  finding pages : {min(i + 250, len(todo)):>5,} of {len(todo):,} players", flush=True)

        need = sorted({t for t in cache["titles"].values() if t not in cache["pages"]})
        for i in range(0, len(need), 50):
            part = need[i:i + 50]
            params = dict(action="query", prop="revisions", rvprop="content", rvslots="main", rvsection="0",
                          redirects="1", format="json", formatversion="2", maxlag="5", titles="|".join(part))
            found, more = {}, {}
            moved = {}
            while True:
                answer = ask(WIKIPEDIA, {**params, **more}, agent)
                q = answer.get("query", {})
                for step in ("normalized", "redirects"):
                    moved.update({x["from"]: x["to"] for x in q.get(step, [])})
                for page in q.get("pages", []):
                    if page.get("revisions"):
                        found[page["title"]] = page["revisions"][0]["slots"]["main"]["content"]
                more = answer.get("continue")
                if not more:
                    break
            for t in part:
                end = moved.get(t, t)
                wiki = found.get(moved.get(end, end), "")
                cache["pages"][t] = {"batting": field(wiki, "batting"), "bowling": field(wiki, "bowling")}
            save()
            print(f"  reading pages : {min(i + 50, len(need)):>5,} of {len(need):,}", flush=True)

    rows = {}
    for key, pid in keys.items():
        title = cache["titles"].get(key)
        info = cache["pages"].get(title, {}) if title else {}
        kind, detail = bowling_type(info.get("bowling", ""))
        row = dict(page=title or "", bowling_text=info.get("bowling", ""), bowling=kind, bowling_detail=detail,
                   batting_hand=hand(info.get("batting", "")))
        old = rows.get(pid)
        if old is None or (not old["bowling"] and kind) or (not old["page"] and title):
            rows[pid] = row
    out = both.join(pd.DataFrame.from_dict(rows, orient="index")).fillna("")
    out.index.name = "player_id"
    out.sort_values("bowled", ascending=False).to_csv(TABLES / "styles.csv", encoding="utf-8")

    known, hands = out["bowling"] != "", out["batting_hand"] != ""
    lines = ["PLAYER STYLES",
             f"Players looked up          : {len(out):,}",
             f"Wikipedia page found       : {(out['page'] != '').sum():,}",
             f"Bowling type found         : {known.sum():,}, covering {out.loc[known, 'bowled'].sum() / out['bowled'].sum():.0%} of all balls bowled",
             f"Batting hand found         : {hands.sum():,}, covering {out.loc[hands, 'faced'].sum() / out['faced'].sum():.0%} of all balls faced",
             "", "Types found:"] + [f"  {k:<22}{v:>6,}" for k, v in out.loc[known, "bowling_detail"].value_counts().items()]
    missing = out[~known].sort_values("bowled", ascending=False).head(25)
    lines += ["", "Most-used bowlers still missing a type:"] + [f"  {r.player:<26}{int(r.bowled):>6,} balls   {r.bowling_text}"
                                                            for r in missing.itertuples()]
    result = "\n".join(lines)
    (RESULTS / "player_styles.txt").write_text(result, encoding="utf-8")
    print("\n" + result.encode("ascii", "replace").decode())
    print("\nALL DONE. Tell Claude to check the results.")


if __name__ == "__main__":
    main()
