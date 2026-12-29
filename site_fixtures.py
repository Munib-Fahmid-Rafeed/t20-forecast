"""Reads upcoming T20 matches and results from Wikipedia's season pages.

Wikipedia text is available under CC BY-SA 4.0. Requests go through its official API.
"""
import datetime as dt
import re

from step8_player_styles import WIKIPEDIA, ask, clean, hide_notes

CODES = {"AFG": "Afghanistan", "AUS": "Australia", "BAN": "Bangladesh", "CAN": "Canada", "ENG": "England",
         "HK": "Hong Kong", "HKG": "Hong Kong", "IND": "India", "IRE": "Ireland", "ITA": "Italy", "KEN": "Kenya",
         "NAM": "Namibia", "NED": "Netherlands", "NEP": "Nepal", "NZ": "New Zealand", "NZL": "New Zealand",
         "OMA": "Oman", "OMN": "Oman", "PAK": "Pakistan", "PNG": "Papua New Guinea", "RSA": "South Africa",
         "SA": "South Africa", "SCO": "Scotland", "SL": "Sri Lanka", "SRI": "Sri Lanka", "UAE": "United Arab Emirates",
         "UGA": "Uganda", "USA": "United States of America", "WI": "West Indies", "WIN": "West Indies", "ZIM": "Zimbabwe"}
# what Wikipedia calls a ground -> what Cricsheet calls it
GROUNDS = {"the gabba": "Brisbane Cricket Ground", "docklands stadium": "Marvel Stadium",
           "york park": "University of Tasmania Stadium", "kardinia park": "GMHBA Stadium",
           "carrara stadium": "Heritage Bank Stadium", "sher-e-bangla national cricket stadium": "Shere Bangla National Stadium",
           "engie stadium": "Sydney Showground Stadium"}
MONTHS = {m: i for i, m in enumerate("january february march april may june july august september october november december".split(), 1)}


def season_pages(today):
    """Page titles to look at: this season's and the next one's."""
    y = today.year if today.month >= 7 else today.year - 1
    split = [f"{a}–{(a + 1) % 100:02d}" for a in (y, y + 1)]
    years = [str(today.year), str(today.year + 1)]
    pages = {}
    for s in split:
        pages[f"{s} Big Bash League season"] = "bbl"
        pages[f"{s} Bangladesh Premier League"] = "bpl"
        pages[f"{s} Syed Mushtaq Ali Trophy"] = "sma"
        pages[f"International cricket in {s}"] = "tours"
    for s in years:
        pages[f"{s} Indian Premier League"] = "ipl"
        pages[f"{s} Pakistan Super League"] = "psl"
        pages[f"{s} T20 Blast"] = "ntb"
        pages[f"{s} Bangladesh Premier League"] = "bpl"
        pages[f"International cricket in {s}"] = "tours"
    return pages


def read_pages(titles, agent):
    """The wiki text of each page that exists. A page that only redirects elsewhere is ignored."""
    text = {}
    titles = list(titles)
    for i in range(0, len(titles), 20):
        params = dict(action="query", prop="revisions", rvprop="content", rvslots="main", redirects="1",
                      format="json", formatversion="2", maxlag="5", titles="|".join(titles[i:i + 20]))
        more = {}
        while True:
            answer = ask(WIKIPEDIA, {**params, **more}, agent)
            back = {r["to"]: r["from"] for r in answer.get("query", {}).get("redirects", [])}
            for page in answer.get("query", {}).get("pages", []):
                if page.get("revisions"):
                    name = page["title"]
                    # keep a redirect only if it still names a season, not the league's main article
                    if name not in back or re.search(r"\d{4}", name):
                        text[back.get(name, name)] = page["revisions"][0]["slots"]["main"]["content"]
            more = answer.get("continue")
            if not more:
                break
    return text


def templates(text, name):
    """Yields (position, inside) for each {{name ...}}, allowing templates inside it."""
    for start in re.finditer(r"\{\{\s*" + name + r"\s*(?=\|)", text, re.I):
        depth, k = 0, start.start()
        while k < len(text) - 1:
            pair = text[k:k + 2]
            if pair == "{{":
                depth, k = depth + 1, k + 2
            elif pair == "}}":
                depth, k = depth - 1, k + 2
                if depth == 0:
                    yield start.start(), text[start.end():k - 2]
                    break
            else:
                k += 1


def read_match(inside, league):
    inside = hide_notes(re.sub(r"<!--.*?-->", "", inside, flags=re.S))
    raw = {k.strip().lower(): v.strip() for k, v in re.findall(r"\|\s*([a-z_0-9 ]+?)\s*=(.*?)(?=\n\s*\|\s*[a-z_0-9 ]+\s*=|\Z)", inside, re.S | re.I)}
    m = re.search(r"(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})", clean(raw.get("date", "")))
    if not m or m.group(2).lower() not in MONTHS:
        m2 = re.search(r"\|\s*(\d{4})\s*\|\s*(\d{1,2})\s*\|\s*(\d{1,2})", raw.get("date", ""))
        if not m2:
            return None
        date = dt.date(*map(int, m2.groups()))
    else:
        date = dt.date(int(m.group(3)), MONTHS[m.group(2).lower()], int(m.group(1)))

    def team(value):
        code = re.search(r"\{\{\s*cr(?:icon)?(?:-rt)?\s*\|\s*([^|}]+)", value, re.I)
        if code:
            return CODES.get(code.group(1).strip().upper(), code.group(1).strip())
        return re.sub(r"\s*\(H\)\s*", "", clean(value)).strip()

    teams = [team(raw.get("team1", "")), team(raw.get("team2", ""))]
    if not all(teams) or any(re.search(r"\bTB[ACD]\b|winner|loser|place|seed|qualif", t, re.I) for t in teams):
        return None
    ident = re.search(r"/(\d{5,8})(?:\.html|/|\b)", raw.get("report", ""))
    place = [p.strip() for p in clean(raw.get("venue", "")).split(",")]
    result = clean(raw.get("result", ""))
    winner = ""
    if result:
        low = result.lower()
        over = re.search(r"\((.+?) (?:won|win|wins) the (?:super over|eliminator)", result, re.I) or \
            re.search(r"^(.+?) (?:won|win|wins)\b", result, re.I)
        if over:
            said = over.group(1).strip().lower()
            winner = next((t for t in teams if t.lower() == said or t.lower() in said or said in t.lower()), "")
        elif not any(w in low for w in ("no result", "abandon", "cancel", "tie", "draw")):
            result = ""
    score = lambda n: clean(raw.get(f"score{n}", ""))
    return dict(id=ident.group(1) if ident else f"{date}-{teams[0]}-{teams[1]}".replace(" ", "_"), league=league,
                date=str(date), time=clean(raw.get("time", ""))[:12], team1=teams[0], team2=teams[1],
                ground=place[0] if place else "", city=place[-1] if len(place) > 1 else "",
                result=result, winner=winner, score1=score(1), score2=score(2))


def matches_on(text, league):
    found = []
    heads = [(h.start(), h.group(2)) for h in re.finditer(r"^(=+)\s*(.*?)\s*\1\s*$", text, re.M)]
    for at, inside in templates(text, "Single-innings cricket match"):
        if league == "t20i":
            above = [h for p, h in heads if p < at][-1:]
            if not above or not re.search(r"T20I|Twenty20 International", above[0]):
                continue
        try:
            m = read_match(inside, league)
        except ValueError:
            m = None
        if m:
            found.append(m)
    return found


def fetch(agent, today=None):
    """All T20 matches on the current season pages, oldest first."""
    today = today or dt.datetime.now(dt.timezone.utc).date()
    pages = season_pages(today)
    text = read_pages(pages, agent)
    found, extra = [], {}
    for title, league in pages.items():
        page = text.get(title, "")
        if league == "tours":
            for link in re.findall(r"\[\[\s*([^\]|#]*?cricket team (?:in|against)[^\]|#]*)", page):
                if not re.search(r"women|under-19|\bA cricket team|academy", link, re.I):
                    extra[link.strip()] = "t20i"
        else:
            found += matches_on(page, league)
            # some seasons keep the matches on their own page
            for link in re.findall(r"\{\{\s*(?:#lst[xh]?:|:)\s*([^|}]*\d{4}[^|}]*?)\s*(?:\||\}\})", page):
                extra[link.strip()] = league
    for title, page in read_pages(extra, agent).items():
        found += matches_on(page, extra.get(title, "t20i"))
    unique = {}
    for m in found:
        if m["id"] not in unique or (m["result"] and not unique[m["id"]]["result"]):
            unique[m["id"]] = m
    return sorted(unique.values(), key=lambda m: (m["date"], m["time"], m["id"]))
