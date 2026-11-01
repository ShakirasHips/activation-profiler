"""Practical guides from public sources, as notes for the packages: what to do, where Wikipedia says what things are.
US government sites are in the public domain; gov.uk, the NHS, the Food Standards Agency and the NCSC are under the
Open Government Licence v3.0 (credit: "Contains public sector information licensed under the Open Government Licence
v3.0"). Many US sites (foodsafety.gov, USDA FSIS, CFPB, travel.state.gov, NHTSA) refuse scripted requests, which
isn't got round; investor.gov's robots.txt forbids its guides, and a site whose robots.txt can't be read is skipped. Each domain starts from a
few index pages and follows links inside the listed sections, one request a second per site, as robots.txt allows,
at most `--max` pages; a page's main text is taken with trafilatura. Run with runs/venv's python.

    runs/venv/bin/python -I scripts/fetch_guides.py data/guides cooking finance ... [--max 200]
        -> data/guides/<domain>/<page>.txt (title first, as fetch_wiki.py writes articles) and sources.tsv (file, url)
"""
import collections, hashlib, os, re, sys, time, urllib.error, urllib.parse, urllib.request, urllib.robotparser

import trafilatura

# domain: [(start page, sections links are followed in)]
SITES = {
    "cooking": [("https://www.nhs.uk/live-well/eat-well/", ["/live-well/eat-well/"]),
                ("https://www.food.gov.uk/safety-hygiene", ["/safety-hygiene"])],
    "law": [("https://www.gov.uk/private-renting", ["/private-renting", "/tenancy-deposit-protection", "/evicting-tenants", "/housing-repairs"]),
            ("https://www.gov.uk/employment-contracts-and-conditions", ["/employment-contracts-and-conditions", "/holiday-entitlement-rights",
             "/redundancy-your-rights", "/dismissal", "/national-minimum-wage", "/maternity-pay-leave", "/flexible-working", "/solve-workplace-dispute",
             "/your-employment-contract-how-it-can-be-changed", "/statutory-sick-pay"]),
            ("https://www.gov.uk/consumer-protection-rights", ["/consumer-protection-rights", "/accepted-returns"]),
            ("https://www.gov.uk/make-will", ["/make-will", "/inherits-someone-dies-without-will", "/applying-for-probate"])],
    "finance": [("https://www.gov.uk/plan-retirement-income", ["/plan-retirement-income", "/workplace-pensions", "/pension-types",
                 "/individual-savings-accounts", "/income-tax", "/income-tax-rates", "/tax-on-savings-interest", "/capital-gains-tax", "/state-pension"])],
    "travel": [("https://www.gov.uk/renew-adult-passport", ["/renew-adult-passport", "/apply-first-adult-passport", "/lost-stolen-passport",
                "/global-health-insurance-card", "/driving-abroad", "/bringing-goods-into-uk-personal-use", "/foreign-travel-insurance"])],
    "gardening": [("https://www.epa.gov/recycle/composting-home", ["/recycle/composting"]),
                  ("https://www.epa.gov/safepestcontrol", ["/safepestcontrol"]),
                  ("https://www.epa.gov/watersense/outdoor", ["/watersense/outdoor", "/watersense/what-plant"])],
    "diy": [("https://www.epa.gov/mold", ["/mold"]),
            ("https://www.epa.gov/radon", ["/radon"]),
            ("https://www.epa.gov/lead/protect-your-family-sources-lead", ["/lead/"]),
            ("https://www.epa.gov/indoor-air-quality-iaq", ["/indoor-air-quality-iaq"]),
            ("https://www.gov.uk/planning-permission-england-wales", ["/planning-permission-england-wales", "/building-regulations-approval"])],
    "fitness": [("https://www.nhs.uk/live-well/exercise/", ["/live-well/exercise/"])],
    "pets": [("https://www.gov.uk/bring-pet-to-great-britain", ["/bring-pet-to-great-britain", "/taking-your-pet-abroad", "/get-your-dog-microchipped",
              "/control-dog-public"])],
    "cars": [("https://www.gov.uk/getting-an-mot", ["/getting-an-mot", "/vehicle-tax", "/vehicle-insurance", "/check-mot-history",
              "/car-tyres-law", "/highway-code"])],
    "parenting": [("https://www.nhs.uk/baby/", ["/baby/"]),
                  ("https://www.nhs.uk/conditions/baby/", ["/conditions/baby/"]),
                  ("https://www.nhs.uk/pregnancy/", ["/pregnancy/"])],
    "tech": [("https://www.ncsc.gov.uk/collection/top-tips-for-staying-secure-online", ["/collection/top-tips-for-staying-secure-online", "/guidance/"])],
}
UA = "activation-profiler notes (python urllib; one request a second)"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        if "html" not in r.headers.get("Content-Type", ""):
            return None, r.geturl()
        return r.read().decode(r.headers.get_content_charset() or "utf-8", "replace"), r.geturl()


def links(html, base):
    for href in re.findall(r'href="([^"#?]+)', html):
        yield urllib.parse.urljoin(base, href)


def crawl(domain, out, cap):
    os.makedirs(out, exist_ok=True)
    robots, last, saved, seen = {}, collections.defaultdict(float), 0, set()
    rows = []
    for start, sections in SITES[domain]:
        host = urllib.parse.urlparse(start).netloc
        if host not in robots:
            rp = urllib.robotparser.RobotFileParser(f"https://{host}/robots.txt")
            try:
                rp.read()
            except Exception as e:
                print(f"  {host}: robots.txt unreadable ({e}), skipped", file=sys.stderr)
                continue
            robots[host] = rp
        if host not in robots:
            continue
        queue = collections.deque([(start, 0)])
        while queue and saved < cap:
            url, depth = queue.popleft()
            url = url.rstrip("/") if not url.endswith(".html") else url
            if url in seen:
                continue
            seen.add(url)
            u = urllib.parse.urlparse(url)
            if u.netloc != host or not any(u.path.startswith(s.rstrip("/")) for s in sections):
                continue
            if not robots[host].can_fetch(UA, url):
                continue
            time.sleep(max(0.0, 1.0 - (time.time() - last[host])))
            last[host] = time.time()
            try:
                html, final = get(url)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                print(f"  {url}: {e}", file=sys.stderr)
                continue
            if not html:
                continue
            if depth < 3:
                queue.extend((l, depth + 1) for l in links(html, final))
            text = trafilatura.extract(html, include_comments=False, include_tables=True, favor_precision=True)
            meta = trafilatura.extract_metadata(html)
            title = (meta.title if meta and meta.title else u.path.strip("/").split("/")[-1]).split(" | ")[0].strip()
            if not text or len(text) < 400:
                continue
            name = re.sub(r"[^\w-]+", "-", f"{u.netloc}{u.path}").strip("-")[:120] + "-" + hashlib.md5(url.encode()).hexdigest()[:6] + ".txt"
            with open(os.path.join(out, name), "w") as f:
                f.write(f"{title}\n\n{text.strip()}\n")
            rows.append((name, final))
            saved += 1
    with open(os.path.join(out, "sources.tsv"), "w") as f:
        f.writelines(f"{n}\t{u}\n" for n, u in rows)
    print(f"{domain}: {saved} pages -> {out}", file=sys.stderr)


if __name__ == "__main__":
    a = sys.argv[1:]
    cap = 200
    if "--max" in a:
        i = a.index("--max"); cap = int(a[i + 1]); a = a[:i] + a[i + 2:]
    root, domains = a[0], a[1:]
    for d in domains:
        crawl(d, os.path.join(root, d), cap)
