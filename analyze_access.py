#!/usr/bin/env python3
"""
Full access.log forensics (Apache "combined" format).

Extracts every field of every request, groups requests into sessions and IPs,
scores each IP for bot-like behavior with rules plus several machine-learning
detectors, looks at networks / coordinated crawling / time patterns, and writes
charts, CSVs, an interactive HTML dashboard and a text summary to the selected output directory.
"""
import argparse
import os

# Hard cap on CPU use: must be set BEFORE numpy / scikit-learn are imported.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"
os.umask(0o077)  # every file this script writes is readable by you only

import ipaddress
import random
import re
import sys
import traceback
import warnings
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # no display needed; charts are saved to files
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import signal, stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", message=".*match groups.*")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*TreeExplainer shap values output has changed.*")

# Optional libraries: the script still runs without them
try:
    import user_agents
except ImportError:
    user_agents = None
try:
    import networkx as nx
except ImportError:
    nx = None
try:
    import plotly.express as px
except ImportError:
    px = None
try:
    from statsmodels.tsa.stattools import acf
except ImportError:
    acf = None
try:
    import tldextract
    _TLD = tldextract.TLDExtract(suffix_list_urls=())  # offline, bundled suffix list
except Exception:
    _TLD = None
try:
    import geoip2.database
except ImportError:
    geoip2 = None
try:
    import lightgbm as lgb
except Exception:  # noqa: BLE001
    lgb = None
try:
    import datasketch
except ImportError:
    datasketch = None

# =====================================================================
# CONFIG
# =====================================================================
parser = argparse.ArgumentParser(description="Analyze Apache combined access logs.")
parser.add_argument("log", type=Path, help="Apache combined access log")
parser.add_argument("--output", type=Path, default=Path("report"))
parser.add_argument("--resolve-dns", action="store_true", help="Enable optional DNS lookups")
args = parser.parse_args()
LOG = args.log
OUT = args.output
OUT.mkdir(parents=True, exist_ok=True)
BASE = LOG.parent
START = None
END = None

SESSION_GAP_MIN = 30      # minutes of silence that end a session
MIN_REQ = 5               # IPs with fewer requests are too sparse for behavior analysis
N_JOBS = 2                # CPU cores for scikit-learn / LightGBM (threads are also capped at 2 above)
RESOLVE_DNS = args.resolve_dns      # "auto" = test DNS first and use it if it works; True = force; False = never
MAX_DNS_LOOKUPS = 150     # hard cap on DNS queries (the script makes no other network requests)
MASK_IPS = True           # printed tables and dashboard show 1.2.3.x; CSVs keep full IPs (owner-only)
GEO_DIR = BASE            # put *country*.mmdb and *asn*.mmdb here (MaxMind GeoLite2 or DB-IP lite)

# =====================================================================
# Output: print to screen and also to report/summary.txt
# =====================================================================
class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, s):
        for f in self.files:
            f.write(s)

    def flush(self):
        for f in self.files:
            f.flush()

    def __getattr__(self, name):  # isatty, encoding, fileno... come from the real stdout
        return getattr(sys.__stdout__, name)

_summary_file = open(OUT / "summary.txt", "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, _summary_file)


def head(title):
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


def pct(a, b):
    return 100.0 * a / b if b else 0.0


def savefig(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=140)
    plt.close()


def step(fn):
    """Run a section; if it fails, report and carry on with the rest."""
    def wrapper(*a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:  # noqa: BLE001
            print(f"  [section '{fn.__name__}' skipped: {type(e).__name__}: {e}  (details in report/errors.log)]")
            with open(OUT / "errors.log", "a", encoding="utf-8") as fh:
                fh.write(f"--- {fn.__name__} ---\n{traceback.format_exc()}\n")
            plt.close("all")
            return None
    wrapper.__name__ = fn.__name__
    return wrapper


def map_unique(s, fn):
    """Apply fn once per distinct value (fast on big logs)."""
    u = s.unique()
    return s.map(dict(zip(u, [fn(x) for x in u])))


def mask_ip(ip):
    """1.2.3.4 -> 1.2.3.x ; IPv6 keeps its first three groups."""
    if not MASK_IPS:
        return ip
    if ":" in ip:
        return ":".join(ip.split(":")[:3]) + "::x"
    p = ip.split(".")
    return ".".join(p[:3] + ["x"]) if len(p) == 4 else ip


def mi(df_):
    """Return a copy of a table with its IP index masked (for printing only)."""
    out = df_.copy()
    out.index = out.index.map(lambda v: mask_ip(v) if isinstance(v, str) else v)
    return out


def human_bytes(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


# =====================================================================
# Knowledge base: bots, referrers, attack signatures
# =====================================================================
# name -> (operator, purpose)
AI_BOTS = {
    "GPTBot": ("OpenAI", "training"), "OAI-SearchBot": ("OpenAI", "search"),
    "ChatGPT-User": ("OpenAI", "user-triggered"),
    "ClaudeBot": ("Anthropic", "training"), "Claude-SearchBot": ("Anthropic", "search"),
    "Claude-User": ("Anthropic", "user-triggered"), "anthropic-ai": ("Anthropic", "training"),
    "PerplexityBot": ("Perplexity", "search"), "Perplexity-User": ("Perplexity", "user-triggered"),
    "Bytespider": ("ByteDance", "training"), "TikTokSpider": ("ByteDance", "training"),
    "CCBot": ("Common Crawl", "training"), "Amazonbot": ("Amazon", "mixed"),
    "meta-externalagent": ("Meta", "training"), "FacebookBot": ("Meta", "training"),
    "cohere-ai": ("Cohere", "training"), "Diffbot": ("Diffbot", "training"),
    "DuckAssistBot": ("DuckDuckGo", "search"), "MistralAI-User": ("Mistral", "user-triggered"),
    "YouBot": ("You.com", "search"), "Omgilibot": ("Webz.io", "training"),
    "ImagesiftBot": ("Imagesift", "training"), "GoogleOther": ("Google", "mixed"),
    "Google-CloudVertexBot": ("Google", "mixed"), "AI2Bot": ("Allen AI", "training"),
    "PanguBot": ("Huawei", "training"), "Timpibot": ("Timpi", "training"),
    "Kangaroo Bot": ("Kangaroo LLM", "training"), "NovaAct": ("Amazon", "agent"),
}
CLASSES = [
    ("Search engine bot", ["googlebot", "bingbot", "bingpreview", "duckduckbot", "baiduspider",
                           "yandexbot", "yandex.com/bots", "slurp", "applebot", "seznambot", "sogou",
                           "exabot", "petalbot", "qwantify", "ia_archiver", "archive.org_bot"]),
    ("SEO / marketing bot", ["semrushbot", "ahrefsbot", "mj12bot", "dotbot", "dataforseobot",
                             "blexbot", "screaming frog", "serpstatbot", "barkrowler", "megaindex"]),
    ("Link preview / social bot", ["facebookexternalhit", "twitterbot", "linkedinbot", "slackbot",
                                   "discordbot", "whatsapp", "telegrambot", "skypeuripreview", "pinterestbot"]),
    ("Monitor / uptime", ["uptimerobot", "pingdom", "statuscake", "site24x7", "datadog", "newrelic",
                          "zabbix", "nagios", "kube-probe", "elb-healthchecker", "googlehc", "uptime-kuma"]),
    ("Scanner / attack tool", ["nmap", "nikto", "sqlmap", "masscan", "zgrab", "nuclei", "acunetix",
                               "nessus", "censysinspect", "expanse", "shodan", "qualys", "binaryedge",
                               "netcraft", "internet-measurement", "wpscan", "dirbuster", "gobuster", "ffuf"]),
    ("Script / HTTP library", ["python-requests", "python-urllib", "aiohttp", "httpx", "curl/", "wget",
                               "go-http-client", "java/", "okhttp", "axios", "node-fetch", "libwww-perl",
                               "scrapy", "apache-httpclient", "postmanruntime", "headlesschrome",
                               "phantomjs", "selenium", "puppeteer", "playwright", "colly", "guzzle",
                               "restsharp", "ruby", "php/"]),
]
GENERIC_BOT = re.compile(r"bot\b|bot/|crawl|spider|scrape|fetch|monitor|scanner|checker|probe", re.I)

SEARCH_REF = ("bing.com", "duckduckgo.com", "search.yahoo.com", "yahoo.com", "baidu.com", "yandex.com",
              "yandex.ru", "ecosia.org", "search.brave.com", "startpage.com", "kagi.com")
SEARCH_GOOGLE = re.compile(r"^(www\.)?google\.[a-z.]+$")
SOCIAL_REF = ("facebook.com", "t.co", "twitter.com", "x.com", "linkedin.com", "lnkd.in", "reddit.com",
              "instagram.com", "tiktok.com", "youtube.com", "youtu.be", "pinterest.com",
              "news.ycombinator.com", "mastodon.social", "bsky.app")
AI_REF = ("chatgpt.com", "chat.openai.com", "perplexity.ai", "claude.ai", "gemini.google.com",
          "copilot.microsoft.com", "you.com", "poe.com", "phind.com", "grok.com")


def host_in(host, names):
    """Whole-domain match: 't.co' matches 't.co' and 'l.t.co' but NOT 'microsoft.com'."""
    return any(host == n or host.endswith("." + n) for n in names)


# Strong signatures: almost never legitimate. These drive the "probing" rule.
ATTACK = {
    "probe_cms": r"wp-login\.php|/wp-admin|/wp-content/plugins|/wp-includes|xmlrpc\.php|/administrator/index\.php",
    "probe_files": r"/\.env(?:\b|$)|/\.git(?:/|$)|/\.svn(?:/|$)|/\.htpasswd|/\.aws/|id_rsa|/\.ds_store|/web\.config|"
                   r"/config\.(?:php|json|yml)(?:\.bak)?$|\.sql(?:\.gz)?$|/backup\.(?:zip|tar|tgz|sql)",
    "probe_admin": r"phpmyadmin|/pma/|/adminer|manager/html|/actuator/|/solr/admin|jenkins/script|server-status|"
                   r"boaform|hnap1|/vendor/phpunit|/owa/auth|remote/login|/setup\.php|/cgi-bin/(?:luci|\.%2e)",
    "sqli": r"union(?:\s|\+)+select|select(?:\s|\+).+from|or(?:\s|\+)1=1|sleep\(|benchmark\(|"
            r"information_schema|'(?:\s)*or(?:\s)*'",
    "xss": r"<script|javascript:|onerror=|onload=",
    "traversal": r"\.\./|\.\.\\|/etc/passwd|boot\.ini|win\.ini",
    "rce": r"\$\{jndi|\(\)\s*\{|;\s*(?:cat|wget|curl|bash|sh)\s|/bin/(?:ba)?sh|cmd\.exe|powershell|"
           r"eval\(|base64_decode|system\(|exec\(",
}
# Weak hints: often legitimate paths on real sites. Reported separately, never used as bot evidence.
ATTACK_WEAK = {
    "weak_admin": r"^/admin|/admin/",
    "weak_backup": r"backup|\.bak$|\.old$|dump\.",
    "weak_cgi": r"/cgi-bin/",
}
COMMON_METHODS = {"GET", "POST", "HEAD", "OPTIONS", "PUT", "DELETE", "PATCH"}
ASSET_EXT = {"css", "js", "map", "png", "jpg", "jpeg", "gif", "svg", "ico", "webp", "avif", "woff", "woff2", "ttf", "otf"}
# Anything that is not an asset, data or one of these download types counts as a PAGE
# (so .shtml, .pl, .cgi, .py, extension-less URLs... are pages automatically).
FILE_EXT = {"pdf", "zip", "gz", "tgz", "tar", "bz2", "xz", "7z", "rar", "doc", "docx", "ppt", "pptx", "xls",
            "xlsx", "txt", "md", "c", "h", "cpp", "java", "ipynb", "mp3", "mp4", "mov", "avi", "iso", "exe",
            "dmg", "deb", "rpm", "tex", "ps", "eps", "log"}
DATA_EXT = {"json", "xml", "rss", "atom", "csv"}
DATACENTER_WORDS = ("amazon", "google", "microsoft", "azure", "ovh", "digitalocean", "hetzner", "linode",
                    "akamai", "vultr", "oracle", "alibaba", "tencent", "choopa", "contabo", "cloudflare",
                    "leaseweb", "scaleway", "m247", "datacamp", "hosting", "server", "cloud")

FINAL_ORDER = ["AI bot", "Search engine bot", "SEO / marketing bot", "Link preview / social bot",
               "Monitor / uptime", "Scanner / attack tool", "Script / HTTP library", "Other declared bot",
               "No user-agent", "Hidden bot (strong)", "Hidden bot (possible)", "Likely human",
               "Browser-like, low volume", "Internal / private"]
PALETTE = dict(zip(FINAL_ORDER, sns.color_palette("tab20", len(FINAL_ORDER))))


def classify_ua(ua):
    if ua in ("-", ""):
        return "No user-agent", "", "", ""
    low = ua.lower()
    for key, (op, purpose) in AI_BOTS.items():
        if key.lower() in low:
            return "AI bot", key, op, purpose
    for cls, pats in CLASSES:
        for p in pats:
            if p in low:
                return cls, p, "", ""
    if GENERIC_BOT.search(ua):
        return "Other declared bot", "", "", ""
    return "Browser-like", "", "", ""


def ua_features(ua):
    fam, major, osf, dev = "", 0, "", ""
    mobile = tablet = pc = isbot = False
    if user_agents is not None:
        p = user_agents.parse(ua)
        fam = p.browser.family
        major = p.browser.version[0] if p.browser.version else 0
        osf, dev = p.os.family, p.device.family
        mobile, tablet, pc, isbot = p.is_mobile, p.is_tablet, p.is_pc, p.is_bot
    cls, name, op, purpose = classify_ua(ua)
    if cls == "Browser-like" and isbot:
        cls = "Other declared bot"
    return dict(agent_class=cls, agent_name=name, operator=op, purpose=purpose, browser=fam,
                browser_major=major if isinstance(major, int) else 0, os=osf, device=dev,
                is_mobile=mobile, is_tablet=tablet, is_pc=pc)


def ref_host(r):
    if r in ("-", ""):
        return ""
    try:
        return (urlsplit(r).hostname or "").lower()
    except ValueError:
        return ""


def ref_domain(host):
    if not host:
        return ""
    if _TLD is not None:
        e = _TLD(host)
        dom = getattr(e, "top_domain_under_public_suffix", None) or getattr(e, "registered_domain", "")
        if dom:
            return dom
    return ".".join(host.split(".")[-2:])


def ip_meta(ip):
    try:
        a = ipaddress.ip_address(ip)
        net = ipaddress.ip_network(f"{ip}/{24 if a.version == 4 else 48}", strict=False)
        return (a.version, a.is_private, str(net))
    except ValueError:
        return (0, False, ip)


# =====================================================================
# 1. PARSE + FILTER
# =====================================================================
LINE = re.compile(r'^(\S+) \S+ \S+ \[([^\]]+)\] "(.*?)" (\d{3}) (\S+) "(.*?)" "(.*?)"')

if not LOG.exists():
    sys.exit(f"Log file not found: {LOG}")

rows, bad = [], 0
with open(LOG, errors="replace") as f:
    for line in f:
        m = LINE.match(line)
        if m:
            rows.append(m.groups())
        else:
            bad += 1
if not rows:
    sys.exit("No lines matched the combined log format.")

df = pd.DataFrame(rows, columns=["ip", "time", "request", "status", "size", "referer", "ua"])
_MONTHS = {m: i for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}
_t = df["time"]
df["tz"] = _t.str[21:]
_iso = (_t.str[7:11] + "-" + _t.str[3:6].map(_MONTHS).astype("Int64").astype(str).str.zfill(2) + "-"
        + _t.str[0:2] + " " + _t.str[12:20])
df["time"] = pd.to_datetime(_iso, format="%Y-%m-%d %H:%M:%S", errors="coerce")
_nat = int(df["time"].isna().sum())
bad += _nat
df = df.dropna(subset=["time"]).reset_index(drop=True)
df["status"] = df["status"].astype(int)
df["size"] = pd.to_numeric(df["size"], errors="coerce").fillna(0).astype(int)

before = len(df)
if START is not None and END is not None:
    df = df[(df["time"] >= START) & (df["time"] < END)].copy()
removed = before - len(df)
if df.empty:
    sys.exit("No requests inside the time window. Check START/END and the log's dates.")
df = df.reset_index(drop=True)

# =====================================================================
# 2. REQUEST-LEVEL FEATURES (every field of every request)
# =====================================================================
parts = df["request"].str.extract(r"^(\S+)(?: (.*?))?(?: (HTTP/[\d.]+))?$")
df["method"] = parts[0].fillna("-")
df["target"] = parts[1].fillna("")
df["proto"] = parts[2].fillna("")
tq = df["target"].str.split("?", n=1, expand=True).reindex(columns=[0, 1])
df["path"] = tq[0].fillna("")
df["query"] = tq[1].fillna("")
df["target_dec"] = map_unique(df["target"], lambda t: unquote(unquote(t)).lower())

df["ext"] = df["path"].str.extract(r"\.([A-Za-z0-9]{1,5})$")[0].str.lower().fillna("")
df["depth"] = df["path"].str.count("/")
df["has_query"] = df["query"] != ""
df["n_params"] = np.where(df["has_query"], df["query"].str.count("&") + 1, 0)
df["is_asset"] = df["ext"].isin(ASSET_EXT)
df["content_group"] = np.select(
    [df["is_asset"], df["ext"].isin(DATA_EXT) | df["path"].str.startswith("/api"), df["ext"].isin(FILE_EXT)],
    ["asset", "data", "file"], default="page")
df["is_page"] = df["content_group"] == "page"
df["is_head"] = df["method"] == "HEAD"
df["is_post"] = df["method"] == "POST"
df["http10"] = df["proto"] == "HTTP/1.0"
df["is_robots"] = df["path"] == "/robots.txt"
df["is_favicon"] = df["path"].str.contains("favicon", regex=False)
df["is_sitemap"] = df["path"].str.contains("sitemap", regex=False)

for name, pat in ATTACK.items():
    df["atk_" + name] = df["target_dec"].str.contains(pat, regex=True)
for name, pat in ATTACK_WEAK.items():
    df[name] = df["target_dec"].str.contains(pat, regex=True)
WEAK_COLS = list(ATTACK_WEAK)
df["atk_malformed"] = ~df["method"].isin(COMMON_METHODS) | ~df["proto"].str.startswith("HTTP")
ATK_COLS = [c for c in df.columns if c.startswith("atk_")]
df["is_attack"] = df[ATK_COLS].any(axis=1)
df["weak_probe"] = df[WEAK_COLS].any(axis=1)

df["status_class"] = df["status"] // 100
df["is_error"] = df["status"] >= 400
df["is_404"] = df["status"] == 404
df["is_redirect"] = df["status_class"] == 3
df["log_size"] = np.log1p(df["size"])

df["noref"] = df["referer"].isin(["-", ""])
df["ref_host"] = map_unique(df["referer"], ref_host)
df["ref_domain"] = map_unique(df["ref_host"], ref_domain)
_refs = df.loc[~df["noref"], "ref_domain"]
OWN_DOMAIN = ""
if len(_refs):
    vc = _refs.value_counts()
    top_dom, top_n = vc.index[0], vc.iloc[0]
    if (top_n / len(_refs) >= 0.15 and not host_in(top_dom, SEARCH_REF + SOCIAL_REF + AI_REF)
            and not SEARCH_GOOGLE.match(top_dom)):
        OWN_DOMAIN = top_dom


def ref_kind(host):
    if not host:
        return "none"
    if OWN_DOMAIN and ref_domain(host) == OWN_DOMAIN:
        return "internal (own site)"
    if host_in(host, AI_REF):
        return "AI assistant"
    if SEARCH_GOOGLE.match(host) or host_in(host, SEARCH_REF):
        return "search engine"
    if host_in(host, SOCIAL_REF):
        return "social"
    return "other site"


df["ref_kind"] = map_unique(df["ref_host"], ref_kind)

uaf = pd.DataFrame([dict(ua=u, **ua_features(u)) for u in df["ua"].unique()]).set_index("ua")
for c in uaf.columns:
    df[c] = df["ua"].map(uaf[c])

ipm = pd.DataFrame([dict(ip=i, **dict(zip(["ip_ver", "ip_private", "subnet"], ip_meta(i))))
                    for i in df["ip"].unique()]).set_index("ip")
for c in ipm.columns:
    df[c] = df["ip"].map(ipm[c])

df["minute"] = df["time"].dt.floor("min")
df["hour"] = df["time"].dt.hour

total = len(df)
head("0. OVERVIEW")
print(f"Log file:             {LOG.name}")
print(f"Window requested:     {START} to {END}")
print(f"Actual time range:    {df['time'].min()}  to  {df['time'].max()}")
print(f"Time zone offsets:    {', '.join(sorted(df['tz'].unique()))}")
print(f"Unparsed lines:       {bad}")
print(f"Outside window:       {removed}")
print(f"Total requests:       {total}")
print(f"Unique IPs:           {df['ip'].nunique()}   (IPv6: {int((ipm['ip_ver'] == 6).sum())}, private: {int(ipm['ip_private'].sum())})")
print(f"Unique user agents:   {df['ua'].nunique()}")
print(f"Unique paths:         {df['path'].nunique()}")
print(f"Total bytes served:   {human_bytes(df['size'].sum())}")
print(f"Own-site referrer assumed to be: {OWN_DOMAIN or '(none detected)'}")

# =====================================================================
# 3. IP-LEVEL BEHAVIOR TABLE
# =====================================================================
d = df.sort_values(["ip", "time"], kind="stable").copy()
# Timing and rate features use page-type requests only: a browser that fetches a page plus
# 25 assets inside one second is normal and must not look like a machine.
dp = d[~d["is_asset"]].copy()
dp["gap"] = dp.groupby("ip")["time"].diff().dt.total_seconds()
grp = d.groupby("ip")
g = grp.agg(
    requests=("path", "size"), first=("time", "min"), last=("time", "max"),
    unique_paths=("path", "nunique"), unique_uas=("ua", "nunique"),
    error_rate=("is_error", "mean"), r404_rate=("is_404", "mean"), redirect_rate=("is_redirect", "mean"),
    asset_frac=("is_asset", "mean"), page_frac=("is_page", "mean"), noref_frac=("noref", "mean"),
    query_frac=("has_query", "mean"), mean_depth=("depth", "mean"), head_frac=("is_head", "mean"),
    post_frac=("is_post", "mean"), http10_frac=("http10", "mean"), attack_frac=("is_attack", "mean"),
    attack_hits=("is_attack", "sum"), weak_hits=("weak_probe", "sum"), mean_log_size=("log_size", "mean"),
    bytes=("size", "sum"), active_minutes=("minute", "nunique"),
    robots=("is_robots", "max"), favicon=("is_favicon", "max"), sitemap=("is_sitemap", "max"),
    browser=("browser", "first"), browser_major=("browser_major", "first"), os=("os", "first"),
    device=("device", "first"), subnet=("subnet", "first"), ua=("ua", "first"),
)
for c in ("robots", "favicon", "sitemap"):
    g[c] = g[c].astype(int)
g["ip_private"] = ipm["ip_private"].reindex(g.index).fillna(False).astype(bool)
g["span_min"] = (g["last"] - g["first"]).dt.total_seconds() / 60
g["rpm"] = g["requests"] / g["span_min"].clip(lower=1)
g["active_ratio"] = g["active_minutes"] / g["span_min"].clip(lower=1)
g["path_diversity"] = g["unique_paths"] / g["requests"]

pos = dp[dp["gap"] > 0]  # same-second gaps carry no timing information
gs = pos.groupby("ip")["gap"].agg(n_gaps="size", gap_mean="mean", gap_std="std")
g = g.join(gs)
g["n_gaps"] = g["n_gaps"].fillna(0)
ok_gaps = g["n_gaps"] >= 3  # timing stats need a few real gaps; otherwise they stay NaN (= unknown)
g["gap_cv"] = (g["gap_std"] / g["gap_mean"]).replace([np.inf, -np.inf], np.nan).where(ok_gaps)
g["burstiness"] = ((g["gap_std"] - g["gap_mean"]) / (g["gap_std"] + g["gap_mean"])).replace(
    [np.inf, -np.inf], np.nan).where(ok_gaps)
cnt = pos.assign(gap_r=pos["gap"].round()).groupby(["ip", "gap_r"]).size()
g["gap_mode_share"] = (cnt.groupby("ip").max() / g["n_gaps"].replace(0, np.nan)).reindex(g.index).where(ok_gaps)
g["max_rpm"] = dp.groupby(["ip", "minute"]).size().groupby("ip").max().reindex(g.index).fillna(0)
g["max_rps"] = dp.groupby(["ip", "time"]).size().groupby("ip").max().reindex(g.index).fillna(0)
pc = d.groupby(["ip", "path"]).size().rename("c").reset_index()
pc["p"] = pc["c"] / pc.groupby("ip")["c"].transform("sum")
pc["h"] = -pc["p"] * np.log2(pc["p"])
g["path_entropy"] = pc.groupby("ip")["h"].sum()
for c in ("requests", "rpm", "max_rpm", "max_rps", "unique_uas"):
    g["log_" + c] = np.log1p(g[c])

g["agent_class"] = pd.crosstab(d["ip"], d["agent_class"]).idxmax(axis=1)
named = d[d["agent_name"] != ""]
g["agent_name"] = named.groupby("ip")["agent_name"].first()
g["operator"] = named.groupby("ip")["operator"].first()
g["purpose"] = named.groupby("ip")["purpose"].first()
for c in ("agent_name", "operator", "purpose"):
    g[c] = g[c].fillna("")
n_ips = len(g)

# ---- optional GeoIP (country + ASN) if .mmdb files are present (MaxMind GeoLite2 or DB-IP lite)
g["country"], g["asn_org"], g["datacenter"] = "", "", False


def _find_mmdb(*words):
    for f_ in sorted(GEO_DIR.glob("*.mmdb")):
        if any(w in f_.name.lower() for w in words):
            return f_
    return None


if geoip2 is not None:
    try:
        cdb, adb = _find_mmdb("country") or _find_mmdb("city"), _find_mmdb("asn")
        if cdb:
            with geoip2.database.Reader(str(cdb)) as r:
                def _c(ip):
                    try:
                        return r.country(ip).country.iso_code or ""
                    except Exception:  # noqa: BLE001
                        return ""
                g["country"] = [_c(i) for i in g.index]
        if adb:
            with geoip2.database.Reader(str(adb)) as r:
                def _a(ip):
                    try:
                        return r.asn(ip).autonomous_system_organization or ""
                    except Exception:  # noqa: BLE001
                        return ""
                g["asn_org"] = [_a(i) for i in g.index]
            g["datacenter"] = g["asn_org"].str.lower().apply(lambda s: any(w in s for w in DATACENTER_WORDS))
    except Exception as e:  # noqa: BLE001
        print(f"(GeoIP skipped: {e})")
HAVE_GEO = bool((g["country"] != "").any() or (g["asn_org"] != "").any())

# ---- rule-based tests: each is one behavioral red flag
ref_major = {}
for fam in ("Chrome", "Firefox", "Edge"):
    s_ = g.loc[g["browser"] == fam, "browser_major"]
    if len(s_) >= 20:
        ref_major[fam] = s_.quantile(0.9)
R = pd.DataFrame(index=g.index)
R["no_assets"] = (g["requests"] >= 15) & (g["page_frac"] >= 0.5) & (g["asset_frac"] < 0.05)
R["no_referer"] = (g["requests"] >= 15) & (g["noref_frac"] > 0.95) & (g["page_frac"] >= 0.5)
_ua = g[g["agent_class"] == "Browser-like"].groupby("ua").agg(ips=("requests", "size"), asset=("asset_frac", "mean"))
_bad_ua = set(_ua[(_ua["ips"] >= 10) & (_ua["asset"] < 0.05)].index)
R["shared_ua_no_assets"] = g["ua"].isin(_bad_ua) & (g["asset_frac"] < 0.05)
R["clockwork_timing"] = (g["n_gaps"] >= 15) & ((g["gap_cv"] < 0.3) | (g["gap_mode_share"] > 0.6))
R["high_rate"] = (g["max_rpm"] >= 60) | (g["max_rps"] >= 10)
R["probing"] = (g["attack_frac"] > 0.05) | (g["attack_hits"] >= 3)
R["many_errors"] = (g["requests"] >= 10) & (g["error_rate"] > 0.4)
R["broad_crawl"] = (g["requests"] >= 50) & (g["path_diversity"] > 0.9) & (g["asset_frac"] < 0.1)
R["stale_browser"] = [bool(f in ref_major and m and m < ref_major[f] - 20)
                      for f, m in zip(g["browser"], g["browser_major"])]
R["ua_rotation"] = (g["unique_uas"] >= 3) & (g["requests"] >= 10)
R["http10"] = g["http10_frac"] >= 0.5
if HAVE_GEO:
    R["datacenter_ip"] = g["datacenter"]

g["judged"] = (g["requests"] >= MIN_REQ) & ~g["ip_private"]
browser_like = g["agent_class"] == "Browser-like"
pool = browser_like & g["judged"]

# Rules that fire for most ordinary visitors are baseline for THIS site, not evidence: switch them off.
head("1. RULE CALIBRATION (does each red flag actually separate visitors?)")
prev = R[pool].mean() if pool.any() else pd.Series(0.0, index=R.columns)
DISABLED = [c for c in R.columns if prev[c] > 0.30]
print(f"Share of judged browser-like IPs (>= {MIN_REQ} requests) tripping each rule:")
for c in R.columns:
    print(f"  {c:<22} {100 * prev[c]:5.1f}%" + ("   <- too common on this site, ignored as evidence" if c in DISABLED else ""))
for c in DISABLED:
    R[c] = False

# Count independent families of evidence, not individual rules (several rules describe the same behavior).
FAMILIES = {
    "realism": ["no_assets", "no_referer", "shared_ua_no_assets"],
    "timing": ["clockwork_timing", "high_rate"],
    "content": ["probing", "many_errors", "broad_crawl"],
    "ua": ["stale_browser", "ua_rotation", "http10"],
    "network": ["datacenter_ip"],
}
fam_hits = pd.DataFrame({fam: R[[c for c in cols if c in R.columns]].any(axis=1) for fam, cols in FAMILIES.items()})
g["rule_points"] = fam_hits.sum(axis=1)
print(f"\nIndependent evidence families hit per browser-like judged IP: "
      f"{pool.sum() and int((g.loc[pool, 'rule_points'] >= 1).sum())} IPs with >=1, "
      f"{int((g.loc[pool, 'rule_points'] >= 2).sum())} with >=2, {int((g.loc[pool, 'rule_points'] >= 3).sum())} with >=3")

# =====================================================================
# 4. MACHINE LEARNING: anomaly detectors + weakly supervised classifier
# =====================================================================
FEATS = ["log_requests", "log_rpm", "log_max_rpm", "log_max_rps", "asset_frac", "noref_frac", "error_rate",
         "r404_rate", "redirect_rate", "path_diversity", "path_entropy", "gap_cv", "gap_mode_share",
         "burstiness", "mean_depth", "query_frac", "page_frac", "head_frac", "post_frac", "http10_frac",
         "robots", "favicon", "attack_frac", "log_unique_uas", "mean_log_size", "active_ratio"]
g["anomaly"] = 0.0
g["p_botlike"] = 0.0
g["cluster"] = -1
Z = None
MODEL = None
sub_idx = g.index[g["judged"]]
auc = None
importances = None


@step
def run_ml():
    global Z, auc, importances, MODEL
    head("2. MACHINE LEARNING ON IP BEHAVIOR")
    print(f"IPs total: {n_ips}; analyzable (>= {MIN_REQ} requests, not private): {len(sub_idx)}; "
          f"browser-like among them: {int(pool.sum())}")
    if len(sub_idx) < 30:
        print("Too few analyzable IPs for machine learning; relying on rule-based tests only.")
        return
    X = g.loc[sub_idx, FEATS].astype(float).replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median()).fillna(0)  # unknown timing = typical timing, never "suspiciously regular"
    Z = np.clip(StandardScaler().fit_transform(X), -6, 6)
    n = len(Z)
    is_pool = pool.reindex(sub_idx).values
    Zp = Z[is_pool]

    # (a) anomaly detectors, fitted ONLY on browser-like IPs (the group we are trying to judge)
    if len(Zp) >= 30:
        s_iso = -IsolationForest(n_estimators=400, random_state=42, n_jobs=N_JOBS).fit(Zp).score_samples(Zp)
        lof = LocalOutlierFactor(n_neighbors=min(25, len(Zp) - 1), n_jobs=N_JOBS)
        lof.fit_predict(Zp)
        s_lof = -lof.negative_outlier_factor_
        gmm = GaussianMixture(n_components=min(4, max(1, len(Zp) // 30)), reg_covar=1e-3, random_state=42).fit(Zp)
        s_gmm = -gmm.score_samples(Zp)
        cov = np.cov(Zp, rowvar=False) + 1e-3 * np.eye(Zp.shape[1])
        diff = Zp - Zp.mean(axis=0)
        s_mah = np.sqrt(np.einsum("ij,jk,ik->i", diff, np.linalg.pinv(cov), diff))

        def rz(v):  # robust z-score: no fixed share of IPs is forced to be "anomalous"
            mad = np.median(np.abs(v - np.median(v))) * 1.4826
            return (v - np.median(v)) / (mad + 1e-9)
        ens = np.mean([rz(s) for s in (s_iso, s_lof, s_gmm, s_mah)], axis=0)
        g.loc[sub_idx[is_pool], "anomaly"] = ens
        print("Anomaly detectors (Isolation Forest, LOF, Gaussian mixture, Mahalanobis) fitted on browser-like IPs only.")
        print(f"  score = average robust z; IPs above 3.0 count as unusual: {int((ens > 3).sum())} of {len(ens)}")

    # (b) classifier: do browser-UA IPs behave like IPs that announce themselves as bots?
    y = (g.loc[sub_idx, "agent_class"] != "Browser-like").astype(int).values
    counts = np.bincount(y, minlength=2)
    print(f"Weak labels: {counts[1]} IPs announce themselves as bots/tools, {counts[0]} look like browsers")
    if counts.min() >= 6:
        if lgb is not None:
            model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                       class_weight="balanced", n_jobs=N_JOBS, random_state=42, verbose=-1)
            mname = "LightGBM"
        else:
            model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
                                           n_jobs=N_JOBS, random_state=42)
            mname = "Random forest"
        groups = pd.factorize(g.loc[sub_idx, "subnet"])[0]
        try:  # IPs from the same /24 never sit on both sides of a split (no leakage between near-identical IPs)
            cv = StratifiedGroupKFold(n_splits=min(5, counts.min()), shuffle=True, random_state=42)
            p = cross_val_predict(model, Z, y, cv=cv, groups=groups, method="predict_proba")[:, 1]
        except Exception:  # noqa: BLE001
            cv = StratifiedKFold(n_splits=min(5, counts.min()), shuffle=True, random_state=42)
            p = cross_val_predict(model, Z, y, cv=cv, method="predict_proba")[:, 1]
        auc = roc_auc_score(y, p)
        g.loc[sub_idx, "p_botlike"] = p
        model.fit(Z, y)
        MODEL = model
        imp = model.booster_.feature_importance("gain") if lgb is not None else model.feature_importances_
        importances = pd.Series(imp / max(imp.sum(), 1e-9), index=FEATS).sort_values(ascending=False)
        print(f"{mname}, grouped cross-validation by /24 network: AUC = {auc:.3f}")
        print("  CAUTION: this AUC says how different declared bots look from browsers. It is NOT the accuracy of")
        print("  hidden-bot detection (the 'browser' group contains the hidden bots we are hunting).")
        print("  Most informative behaviors:")
        print(importances.head(8).round(3).to_string())
    else:
        print("Not enough declared bots (or browsers) for the supervised model; skipping it.")

    best_k, best_s = 3, -1
    for k in range(2, min(7, n // 10 + 2)):
        lab = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(Z)
        s_k = silhouette_score(Z, lab, sample_size=min(n, 3000), random_state=42)
        if s_k > best_s:
            best_k, best_s = k, s_k
    g.loc[sub_idx, "cluster"] = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit_predict(Z)
    print(f"\nK-means behavior clusters: best k = {best_k} (silhouette {best_s:.2f})")
    try:
        from sklearn.cluster import HDBSCAN
        hl = HDBSCAN(min_cluster_size=max(5, n // 200)).fit_predict(Z)
        print(f"HDBSCAN density clusters: {len(set(hl)) - (1 if -1 in hl else 0)} (noise points: {int((hl == -1).sum())})")
    except Exception:  # noqa: BLE001
        pass


run_ml()

# ---- verdict: three independent detectors vote
g["anom_flag"] = g["anomaly"] > 3
g["votes"] = ((g["p_botlike"] >= 0.5).astype(int) + (g["rule_points"] >= 2).astype(int)
              + g["anom_flag"].astype(int))
g["final"] = g["agent_class"]
g.loc[browser_like & ~g["judged"], "final"] = "Browser-like, low volume"
g.loc[pool, "final"] = "Likely human"
g.loc[pool & (g["votes"] == 1), "final"] = "Hidden bot (possible)"
g.loc[pool & ((g["votes"] >= 2) | (g["rule_points"] >= 3)), "final"] = "Hidden bot (strong)"
# exploit signatures need no behavior history, so even a 1-request IP can be called out
g.loc[browser_like & R["probing"], "final"] = "Hidden bot (strong)"
g.loc[g["ip_private"], "final"] = "Internal / private"
df["final"] = df["ip"].map(g["final"])
df["rule_points"] = df["ip"].map(g["rule_points"])

# =====================================================================
# 5. HEADLINE: how much traffic is what
# =====================================================================
head("3. HEADLINE: WHO IS VISITING?")

# sessions (needs final labels)
s_df = df.sort_values(["ip", "ua", "time"]).reset_index(drop=True)
key = s_df["ip"] + "|" + s_df["ua"]
new_sess = (key != key.shift()) | (s_df["time"].diff().dt.total_seconds() > SESSION_GAP_MIN * 60)
s_df["session"] = new_sess.cumsum()
sess = s_df.groupby("session").agg(
    ip=("ip", "first"), final=("final", "first"), requests=("path", "size"),
    pages=("is_page", "sum"), assets=("is_asset", "sum"), start=("time", "min"), end=("time", "max"),
    unique_paths=("path", "nunique"), errors=("is_error", "mean"), entry=("path", "first"),
    exit=("path", "last"), bytes=("size", "sum"))
sess["duration_s"] = (sess["end"] - sess["start"]).dt.total_seconds()
sess["bounce"] = sess["requests"] == 1
n_sess = len(sess)

order = [c for c in FINAL_ORDER if c in set(g["final"])]
tbl = pd.DataFrame({
    "IPs": g["final"].value_counts(),
    "requests": df["final"].value_counts(),
    "sessions": sess["final"].value_counts(),
    "bytes": df.groupby("final")["size"].sum(),
}).reindex(order).fillna(0)
for c in ("IPs", "requests", "sessions", "bytes"):
    tbl[c + " %"] = 100 * tbl[c] / tbl[c].sum()
view = tbl[["IPs", "IPs %", "requests", "requests %", "sessions", "sessions %", "bytes %"]].round(1)
print(view.to_string())

R_ = tbl["requests"]
decl = R_.reindex(["AI bot"]).fillna(0).sum()
other_decl = R_.reindex(["Search engine bot", "SEO / marketing bot", "Link preview / social bot", "Monitor / uptime",
                         "Scanner / attack tool", "Script / HTTP library", "Other declared bot", "No user-agent"]).fillna(0).sum()
hid_s = R_.get("Hidden bot (strong)", 0)
hid_p = R_.get("Hidden bot (possible)", 0)
hum = R_.get("Likely human", 0)
low = R_.get("Browser-like, low volume", 0)
print("\nBy requests:")
print(f"  Self-identified AI crawlers:               {pct(decl, total):5.1f}%")
print(f"  Other self-identified bots / tools:        {pct(other_decl, total):5.1f}%")
print(f"  Browser-like but bot behavior (strong):    {pct(hid_s, total):5.1f}%")
print(f"  Browser-like, possible bot behavior:       {pct(hid_p, total):5.1f}%")
print(f"  Browser-like, passes every test:           {pct(hum, total):5.1f}%")
print(f"  Browser-like, too few requests to judge:   {pct(low, total):5.1f}%")
print(f"\n  Human share is at least {pct(hum, total):.1f}% and at most {pct(hum + low + hid_p, total):.1f}% of requests")
print(f"  (upper bound adds the undecidable and 'possible bot' groups; strong hidden bots are excluded)")
print(f"  Automated share is at least {pct(decl + other_decl, total):.1f}% (declared) and up to "
      f"{pct(total - hum - low, total):.1f}% (with all suspected hidden bots)")
if decl:
    print(f"  AI crawlers as a share of all declared bot traffic: {pct(decl, decl + other_decl):.1f}%")

fig, axes = plt.subplots(1, 3, figsize=(21, 7))
cols = [PALETTE[c] for c in order]
axes[0].pie(tbl["requests"], colors=cols, autopct=lambda v: f"{v:.1f}%" if v > 3 else "", startangle=90)
axes[0].set_title("Requests by final category")
axes[1].pie(tbl["IPs"], colors=cols, autopct=lambda v: f"{v:.1f}%" if v > 3 else "", startangle=90)
axes[1].set_title("IP addresses by final category")
axes[0].legend(order, loc="upper center", bbox_to_anchor=(1.1, 0.0), ncol=3, fontsize=8, frameon=False)
ai = df[df["agent_class"] == "AI bot"]
if len(ai):
    oc = ai["operator"].value_counts()
    axes[2].pie(oc.values, labels=oc.index, autopct="%1.1f%%", startangle=90)
else:
    axes[2].text(0.5, 0.5, "No AI requests", ha="center", va="center")
    axes[2].axis("off")
axes[2].set_title("AI requests by operator")
fig.suptitle(f"{df['time'].min():%d %b %H:%M} to {df['time'].max():%d %b %H:%M}  |  {total} requests, {n_ips} IPs, {n_sess} sessions")
savefig("01_headline_pies.png")

fig, ax = plt.subplots(figsize=(13, 5))
share = tbl[["requests %", "IPs %", "sessions %", "bytes %"]].T
bottom = np.zeros(len(share))
for c in order:
    vals = share[c].values
    ax.barh(share.index, vals, left=bottom, color=PALETTE[c], label=c)
    bottom += vals
ax.set_xlabel("Percent")
ax.set_title("Same traffic measured four ways")
ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
savefig("02_four_views.png")

# =====================================================================
# 6. SECTIONS
# =====================================================================
@step
def sec_ip_distribution():
    head("4. REQUESTS PER IP")
    req = g["requests"]
    print(f"Average requests per IP:  {req.mean():.2f}   median: {req.median():.1f}   max: {req.max()} "
          f"({pct(req.max(), total):.2f}% of all requests)")
    print(f"IPs with exactly 1 request: {100 * (req == 1).mean():.1f}%")
    print("Percentiles:", req.quantile([0.5, 0.75, 0.9, 0.95, 0.99]).round(1).to_dict())
    srt_desc = req.sort_values(ascending=False)
    for p in (0.01, 0.05, 0.10):
        k = max(1, int(np.ceil(n_ips * p)))
        print(f"  Top {int(p * 100)}% of IPs ({k}) send {pct(srt_desc.head(k).sum(), total):.1f}% of requests")
    srt = np.sort(req.values)
    idx = np.arange(1, n_ips + 1)
    gini = (2 * np.sum(idx * srt)) / (n_ips * srt.sum()) - (n_ips + 1) / n_ips
    print(f"  Gini coefficient: {gini:.3f}")
    ct = g.groupby("final")["requests"].agg(ips="count", total="sum", mean="mean", median="median", p95=lambda s: s.quantile(.95))
    ct["pct_of_requests"] = 100 * ct["total"] / total
    print("\nPer-IP volume by final category:")
    print(ct.reindex(order).round(2).to_string())
    groups = [g.loc[g["final"] == c, "requests"].values for c in order if (g["final"] == c).sum() >= 5]
    if len(groups) >= 2:
        h, _p = stats.kruskal(*groups)
        N_, k_ = sum(len(x) for x in groups), len(groups)
        eps2 = (h - k_ + 1) / (N_ - k_)
        print(f"\nHow much do categories differ in requests per IP? Kruskal-Wallis epsilon-squared = {eps2:.2f} "
              f"(0.01 small, 0.06 medium, 0.14+ large). p-values are not shown: with this many IPs they are always tiny.")
    top = g.sort_values("requests", ascending=False).head(15)[["requests", "final", "agent_name", "browser"]].copy()
    top["pct_total"] = 100 * top["requests"] / total
    top["cum_pct"] = top["pct_total"].cumsum()
    print("\nTop 15 IPs:")
    print(mi(top).round(2).to_string())

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    sns.histplot(req, log_scale=True, bins=40, ax=axes[0, 0])
    axes[0, 0].set_title("Requests per IP (log scale)")
    lor = np.cumsum(srt) / srt.sum()
    axes[0, 1].plot(np.r_[0, idx / n_ips], np.r_[0, lor], label="Observed")
    axes[0, 1].plot([0, 1], [0, 1], "--", label="Equality")
    axes[0, 1].set_title(f"Lorenz curve (Gini {gini:.2f})")
    axes[0, 1].legend()
    sns.boxplot(data=g, x="requests", y="final", order=order, palette=PALETTE, ax=axes[1, 0], showfliers=False)
    axes[1, 0].set_xscale("log")
    axes[1, 0].set_title("Requests per IP by category")
    sns.scatterplot(data=g, x="requests", y="asset_frac", hue="final", hue_order=order, palette=PALETTE,
                    alpha=0.6, ax=axes[1, 1], legend=False)
    axes[1, 1].set_xscale("log")
    axes[1, 1].set_title("Volume vs static-asset share")
    savefig("03_ip_distribution.png")


@step
def sec_sessions():
    head("5. SESSIONS (30-minute inactivity rule, per IP + user agent)")
    print(f"Sessions: {n_sess}   avg requests/session: {sess['requests'].mean():.1f}   "
          f"median duration: {sess['duration_s'].median():.0f}s   bounce rate: {100 * sess['bounce'].mean():.1f}%")
    t = sess.groupby("final").agg(sessions=("requests", "size"), req_mean=("requests", "mean"),
                                  pages_mean=("pages", "mean"), dur_median_s=("duration_s", "median"),
                                  bounce_pct=("bounce", lambda s: 100 * s.mean()))
    print(t.reindex(order).round(1).to_string())
    print("\nTop 10 entry pages (all sessions):")
    print(sess["entry"].value_counts().head(10).to_string())
    h = sess[sess["final"] == "Likely human"]
    if len(h):
        print("\nTop 10 entry pages for 'Likely human' sessions:")
        print(h["entry"].value_counts().head(10).to_string())
    sess.to_csv(OUT / "sessions.csv")


@step
def sec_content():
    head("6. WHAT EACH GROUP REQUESTS")
    t = df.groupby("final").agg(
        requests=("path", "size"), page_pct=("is_page", lambda s: 100 * s.mean()),
        asset_pct=("is_asset", lambda s: 100 * s.mean()), no_referer_pct=("noref", lambda s: 100 * s.mean()),
        error_pct=("is_error", lambda s: 100 * s.mean()), mean_depth=("depth", "mean"),
        query_pct=("has_query", lambda s: 100 * s.mean()), mean_kb=("size", lambda s: s.mean() / 1024),
        http10_pct=("http10", lambda s: 100 * s.mean()))
    print(t.reindex(order).round(1).to_string())
    print("\nContent type mix (requests):")
    print(pd.crosstab(df["final"], df["content_group"], normalize="index").reindex(order).mul(100).round(1).to_string())
    print("\nHTTP methods:")
    print(df["method"].value_counts().head(8).to_string())
    print("\nProtocols:")
    print(df["proto"].value_counts().head(5).to_string())
    print("\nTop 10 paths overall:")
    print(df["path"].value_counts().head(10).to_string())
    for cat in ("Likely human", "Hidden bot (strong)", "AI bot"):
        sub = df[df["final"] == cat]
        if len(sub):
            print(f"\nTop 8 paths for {cat}:")
            print(sub["path"].value_counts().head(8).to_string())
    print("\nStatus codes by category (% of that category's requests):")
    ct = pd.crosstab(df["final"], df["status"], normalize="index").reindex(order).mul(100)
    print(ct.loc[:, ct.max() >= 0.5].round(1).to_string())
    x = pd.crosstab(df["final"], df["status_class"])
    chi2, p, dof, _ = stats.chi2_contingency(x)
    v = np.sqrt(chi2 / (x.values.sum() * (min(x.shape) - 1)))
    print(f"Association between category and status class: Cramer's V = {v:.2f} (0.1 weak, 0.3 moderate, 0.5+ strong)")
    plt.figure(figsize=(12, 7))
    sns.heatmap(ct.loc[:, ct.max() >= 0.5], annot=True, fmt=".0f", cmap="viridis")
    plt.title("Status codes by category (% of category's requests)")
    savefig("04_status_by_category.png")


@step
def sec_ai():
    head("7. AI CRAWLERS IN DETAIL")
    a = df[df["agent_class"] == "AI bot"]
    if a.empty:
        print("No self-identified AI crawler requests found.")
        return
    print(f"AI requests: {len(a)} ({pct(len(a), total):.2f}%) from {a['ip'].nunique()} IPs, {human_bytes(a['size'].sum())} served")
    print("\nBy purpose:")
    print(a["purpose"].value_counts().to_string())
    byb = a.groupby(["operator", "agent_name"]).agg(
        requests=("path", "size"), ips=("ip", "nunique"), ok_pct=("status", lambda s: 100 * (s < 300).mean()),
        err_pct=("is_error", lambda s: 100 * s.mean()), mb=("size", lambda s: s.sum() / 1e6),
        first=("time", "min"), last=("time", "max")).sort_values("requests", ascending=False)
    print("\nBy bot:")
    print(byb.round(1).to_string())
    rob = a.groupby("agent_name").apply(lambda x: 100 * g.loc[x["ip"].unique(), "robots"].mean())
    print("\n% of each bot's IPs that fetched /robots.txt (a sign of crawler etiquette):")
    print(rob.round(0).sort_values(ascending=False).to_string())
    print("\nTop 10 paths AI crawlers request:")
    print(a["path"].value_counts().head(10).to_string())
    print("\nFile types they request (%):")
    print((100 * a["ext"].replace("", "(none)").value_counts(normalize=True)).head(8).round(1).to_string())
    h = df[df["ref_kind"] == "AI assistant"]
    print(f"\nHumans arriving from AI assistants (referrer chatgpt.com, perplexity.ai, claude.ai...): {len(h)} requests from {h['ip'].nunique()} IPs")
    if len(h):
        print(h["ref_domain"].value_counts().to_string())


@step
def sec_referrers_devices():
    head("8. REFERRERS, BROWSERS, DEVICES")
    print("Referrer kinds (all requests, %):")
    print((100 * df["ref_kind"].value_counts(normalize=True)).round(1).to_string())
    print("\nTop 10 external referring domains:")
    ext = df[~df["ref_kind"].isin(["none", "internal (own site)"])]
    print(ext["ref_domain"].value_counts().head(10).to_string())
    h = df[df["final"].isin(["Likely human", "Browser-like, low volume"])]
    if len(h):
        print("\nBrowser mix, human-like requests (%):")
        print((100 * h["browser"].value_counts(normalize=True)).head(8).round(1).to_string())
        print("\nOperating system mix (%):")
        print((100 * h["os"].value_counts(normalize=True)).head(8).round(1).to_string())
        print(f"\nMobile share: {100 * h['is_mobile'].mean():.1f}%   tablet: {100 * h['is_tablet'].mean():.1f}%   desktop: {100 * h['is_pc'].mean():.1f}%")
    print("\nTop 10 user agents overall:")
    print(df["ua"].str.slice(0, 90).value_counts().head(10).to_string())


@step
def sec_attacks():
    head("9. ATTACKS AND PROBES")
    a = df[df["is_attack"]]
    print(f"Requests matching attack/probe signatures: {len(a)} ({pct(len(a), total):.2f}%) from {a['ip'].nunique()} IPs")
    if a.empty:
        return
    for c in ATK_COLS:
        n = int(df[c].sum())
        if n:
            print(f"  {c[4:]:<12} {n:6d} requests, {df.loc[df[c], 'ip'].nunique()} IPs")
    ok = a[(a["status"] == 200) & ~a["atk_malformed"]]
    print(f"\nProbes answered with 200 OK: {len(ok)}  <- check these first, a sensitive file may be exposed "
          f"(some may be your site's catch-all page returning 200 for everything)")
    if len(ok):
        print(ok.groupby(["path", "status"]).size().sort_values(ascending=False).head(15).to_string())
    wk = int(df["weak_probe"].sum())
    print(f"\nWeak hints (/admin, backup, cgi-bin: often legitimate, NOT used as bot evidence): {wk} requests")
    print("\nTop 10 attacking IPs:")
    print(mi(a["ip"].value_counts().head(10).to_frame("requests")).to_string())
    print("\nWho launches attacks (final category):")
    print(a["final"].value_counts().to_string())


@step
def sec_time():
    head("10. TIME PATTERNS")
    idx = pd.date_range(df["minute"].min(), df["minute"].max(), freq="min")
    tot = df.groupby("minute").size().reindex(idx, fill_value=0)
    med = tot.rolling(60, center=True, min_periods=10).median()
    mad = (tot - med).abs().rolling(60, center=True, min_periods=10).median()
    z = (tot - med) / (1.4826 * mad).clip(lower=1)
    spikes = z[z > 6].sort_values(ascending=False).head(8)
    print(f"Peak minute: {tot.idxmax()} with {tot.max()} requests (median minute: {tot.median():.0f})")
    if len(spikes):
        print("Traffic spikes (robust z-score > 6) and who caused them:")
        for ts, zz in spikes.items():
            m = df[df["minute"] == ts]
            ti = m["ip"].value_counts().head(1)
            print(f"  {ts}  z={zz:.1f}  requests={len(m)}  top IP {mask_ip(ti.index[0])} ({ti.iloc[0]} req, {g.loc[ti.index[0], 'final']})")
    else:
        print("No strong spikes.")
    byc = df.groupby(["minute", "final"]).size().unstack(fill_value=0).reindex(idx, fill_value=0)
    print("\nBurstiness of request arrivals per category (index of dispersion = variance/mean of requests per minute; 1 = Poisson, >1 = bursty):")
    disp = (byc.var() / byc.mean().replace(0, np.nan)).dropna().sort_values(ascending=False)
    print(disp.round(1).to_string())
    hourly = df.groupby(["hour", "final"]).size().unstack(fill_value=0).reindex(range(24), fill_value=0)
    print("\nDiurnal amplitude (max-min)/mean of hourly counts. Humans follow the sun, bots tend to be flat:")
    amp = ((hourly.max() - hourly.min()) / hourly.mean().replace(0, np.nan)).dropna().sort_values(ascending=False)
    print(amp.round(2).to_string())
    if len(idx) > 240:
        bots = byc[[c for c in byc.columns if c not in ("Likely human", "Browser-like, low volume", "Internal / private")]].sum(axis=1)
        res = (bots - bots.rolling(61, center=True, min_periods=1).mean()).values  # remove the slow trend first
        print("\nRepeating schedules in bot traffic (trend removed, so slow daily swings are not mistaken for cycles):")
        found = False
        if acf is not None:
            a_ = acf(res, nlags=min(120, len(res) // 3), fft=True)
            lim = 3 / np.sqrt(len(res))
            cand_ = [(i, a_[i]) for i in range(5, len(a_) - 1)
                     if a_[i] > max(0.2, lim) and a_[i] > a_[i - 1] and a_[i] >= a_[i + 1]]  # true peaks only
            if cand_:
                i_, v_ = max(cand_, key=lambda t: t[1])
                print(f"  Autocorrelation peak at a {i_}-minute lag (r = {v_:.2f})")
                found = True
        f_, pxx = signal.periodogram(res)
        per = np.where(f_ > 0, 1 / np.where(f_ > 0, f_, 1), np.inf)
        okp = (per >= 3) & (per <= 120)
        if okp.any():
            j = np.argmax(np.where(okp, pxx, 0))
            ratio = pxx[j] / max(np.median(pxx[okp]), 1e-12)
            if ratio >= 15:
                print(f"  Spectral peak at a period of {per[j]:.1f} minutes ({ratio:.0f}x the typical power)")
                found = True
        if not found:
            print("  none significant")
    fig, axes = plt.subplots(2, 1, figsize=(15, 10))
    byc.rolling(5, min_periods=1).mean().plot.area(ax=axes[0], color=[PALETTE.get(c) for c in byc.columns], linewidth=0)
    axes[0].set_title("Requests per minute by category (5-min smoothing)")
    axes[0].legend(fontsize=7, ncol=2)
    axes[0].set_xlabel("")
    hn = hourly.div(hourly.sum(axis=0).replace(0, np.nan), axis=1).T
    hn = hn.reindex([c for c in order if c in hn.index])
    sns.heatmap(hn * 100, cmap="mako", ax=axes[1], cbar_kws={"label": "% of category's requests"})
    axes[1].set_title("Hour-of-day profile by category (server time)")
    savefig("05_time_patterns.png")


@step
def sec_embedding():
    head("11. BEHAVIOR MAP AND CLUSTERS")
    if Z is None:
        print("Skipped (machine learning section did not run).")
        return
    sub = g.loc[sub_idx].copy()
    pca = PCA(n_components=2, random_state=42)
    P = pca.fit_transform(Z)
    sub["pc1"], sub["pc2"] = P[:, 0], P[:, 1]
    print(f"PCA: first two components explain {100 * pca.explained_variance_ratio_.sum():.1f}% of behavior variance")
    n = len(sub)
    take = np.arange(n) if n <= 3000 else np.random.default_rng(1).choice(n, 3000, replace=False)
    emb_name = "UMAP"
    try:
        import umap
        T = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(Z[take])
    except Exception:  # noqa: BLE001
        emb_name = "t-SNE"
        T = TSNE(n_components=2, perplexity=min(30, max(5, len(take) // 4)), random_state=42, init="pca").fit_transform(Z[take])
    ts = sub.iloc[take].copy()
    ts["tx"], ts["ty"] = T[:, 0], T[:, 1]
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    for ax, data, x, y, title in ((axes[0], sub, "pc1", "pc2", "PCA of IP behavior"), (axes[1], ts, "tx", "ty", f"{emb_name} of IP behavior")):
        sns.scatterplot(data=data, x=x, y=y, hue="final", hue_order=[c for c in order if c in set(data["final"])],
                        palette=PALETTE, size="requests", sizes=(15, 200), alpha=0.7, ax=ax)
        ax.set_title(title)
        ax.legend(fontsize=7, loc="best")
    savefig("06_behavior_map.png")
    print("\nBehavior clusters: category composition (% of IPs in each cluster):")
    comp = pd.crosstab(sub["cluster"], sub["final"], normalize="index").mul(100).round(0)
    print(comp[[c for c in order if c in comp.columns]].to_string())
    print("\nCluster profiles (mean feature values):")
    prof = sub.groupby("cluster")[["requests", "asset_frac", "noref_frac", "error_rate", "path_diversity", "gap_cv", "max_rpm"]].mean().round(2)
    prof["ips"] = sub.groupby("cluster").size()
    print(prof.to_string())
    if importances is not None:
        plt.figure(figsize=(9, 8))
        importances.head(15).iloc[::-1].plot.barh()
        plt.title(f"What separates bots from browsers (random forest, AUC {auc:.2f})")
        savefig("07_feature_importance.png")
    return sub


@step
def sec_suspects():
    head("12. HIDDEN-BOT SUSPECTS")
    print("Behavioral tests failed by browser-like IPs (count of IPs, count of requests):")
    bl = g[browser_like]
    for c in R.columns:
        m = R.loc[bl.index, c]
        print(f"  {c:<18} {int(m.sum()):6d} IPs  {int(bl.loc[m, 'requests'].sum()):8d} requests")
    print(f"\nDetector votes (p_botlike>=0.5, rule_points>=2, anomaly>=0.95), browser-like judged IPs:")
    print(bl[bl["judged"]]["votes"].value_counts().sort_index().to_string())
    sus = g[g["final"].isin(["Hidden bot (strong)", "Hidden bot (possible)"])].copy()
    sus["tests_failed"] = R.loc[sus.index].apply(lambda r: ",".join(r.index[r.values]), axis=1)
    sus = sus.sort_values(["votes", "rule_points", "requests"], ascending=False)
    cols = ["final", "requests", "votes", "rule_points", "anomaly", "p_botlike", "asset_frac", "noref_frac", "gap_cv", "browser", "tests_failed"]
    print("\nTop 20 suspects:")
    print(mi(sus[cols]).head(20).round(2).to_string())
    sus[cols + ["subnet", "country", "asn_org", "ua"]].to_csv(OUT / "ip_suspects.csv")
    uat = d[browser_like.reindex(d["ip"]).values].groupby("ua").agg(
        ips=("ip", "nunique"), reqs=("ip", "size"), asset=("is_asset", "mean"), noref=("noref", "mean"))
    shared = uat[(uat["ips"] >= 10) & (uat["reqs"] >= 50) & (uat["asset"] < 0.05)].sort_values("reqs", ascending=False)
    print("\nUser agents shared by 10+ IPs that almost never load assets (distributed scraper signature):")
    print(shared.head(10).round(2).to_string() if len(shared) else "  none")
    plt.figure(figsize=(11, 6))
    cnt = pd.Series({c: int(R.loc[bl.index, c].sum()) for c in R.columns}).sort_values()
    cnt.plot.barh()
    plt.title("Browser-like IPs failing each behavioral test")
    plt.xlabel("IPs")
    savefig("08_rule_tests.png")


@step
def sec_network():
    head("14. NETWORKS AND COORDINATED CRAWLING")
    sn = g.groupby("subnet").agg(ips=("requests", "size"), requests=("requests", "sum"),
                                 bot_ips=("final", lambda s: s.isin(["AI bot", "Hidden bot (strong)", "Hidden bot (possible)",
                                                                      "Script / HTTP library", "Scanner / attack tool"]).sum()),
                                 asset=("asset_frac", "mean"), uas=("ua", "nunique"))
    sn["pct_requests"] = 100 * sn["requests"] / total
    sn["bot_ip_pct"] = 100 * sn["bot_ips"] / sn["ips"]
    print("Top 10 networks (/24 IPv4, /48 IPv6) by requests:")
    print(sn.sort_values("requests", ascending=False).head(10).round(1).to_string())
    rot = sn[(sn["ips"] >= 5) & (sn["asset"] < 0.05) & (sn["uas"] <= 2)].sort_values("requests", ascending=False)
    print("\nNetworks with 5+ IPs that all skip assets and share 1-2 user agents (rotating proxy / botnet signature):")
    print(rot.head(10).round(1).to_string() if len(rot) else "  none")
    if HAVE_GEO:
        print("\nTop countries by requests:")
        print(g.groupby("country")["requests"].sum().sort_values(ascending=False).head(10).to_string())
        print("\nTop networks (ASN) by requests, with bot share of IPs:")
        asn = g.groupby("asn_org").agg(requests=("requests", "sum"), ips=("requests", "size"),
                                       bot_pct=("final", lambda s: 100 * s.isin(["AI bot", "Hidden bot (strong)"]).mean()))
        print(asn.sort_values("requests", ascending=False).head(10).round(1).to_string())
    else:
        print("\n(Country/ASN skipped. Put GeoLite2-Country.mmdb and GeoLite2-ASN.mmdb in ~/access_analysis/ to enable it.)")

    cand = g[(g["unique_paths"] >= 10) & ~g["ip_private"]].sort_values("requests", ascending=False).head(20000)
    if len(cand) < 5:
        print("\nToo few IPs for co-crawl analysis.")
        return
    pathsets = d[d["ip"].isin(cand.index)].groupby("ip")["path"].apply(lambda s_: set(s_))
    pairs = []
    if datasketch is not None:
        NP = 64
        lsh = datasketch.MinHashLSH(threshold=0.8, num_perm=NP)
        mh = {}
        for ip_, ps in pathsets.items():
            m_ = datasketch.MinHash(num_perm=NP)
            for pth in ps:
                m_.update(pth.encode("utf-8", "ignore"))
            mh[ip_] = m_
            lsh.insert(ip_, m_)
        for ip_, m_ in mh.items():
            for other in lsh.query(m_):
                if other > ip_:
                    pairs.append((ip_, other))
        how = f"MinHash LSH over {len(mh)} IPs with >= 10 distinct URLs (Jaccard >= 0.8)"
    else:
        top3 = cand.head(3000)
        docs = pathsets.reindex(top3.index).dropna().apply(lambda ps: " ".join(sorted(ps)))
        tf = TfidfVectorizer(token_pattern=r"\S+", lowercase=False, sublinear_tf=True).fit_transform(docs.values)
        sim = cosine_similarity(tf)
        np.fill_diagonal(sim, 0)
        arr = docs.index.to_numpy()
        ii, jj = np.where(np.triu(sim) >= 0.8)
        pairs = list(zip(arr[ii], arr[jj]))
        how = f"TF-IDF cosine over the top {len(arr)} IPs (cosine >= 0.8); install datasketch to cover all IPs"
    print(f"\nCo-crawl analysis: {how}; {len(pairs)} similar pairs")
    if nx is None:
        print("(networkx not installed; skipping graph clustering)")
        return
    G = nx.Graph()
    G.add_edges_from(pairs)
    comps = [c for c in sorted(nx.connected_components(G), key=len, reverse=True) if len(c) >= 3]
    print(f"Groups of 3+ IPs that crawl the same URLs: {len(comps)}")
    rows_ = []
    for k, c in enumerate(comps[:10], 1):
        sub = g.loc[list(c)]
        rows_.append(dict(group=k, ips=len(c), requests=int(sub["requests"].sum()),
                          main_category=sub["final"].mode().iat[0], networks=sub["subnet"].nunique(),
                          example_ip=mask_ip(sub["requests"].idxmax())))
    if rows_:
        print(pd.DataFrame(rows_).to_string(index=False))
        big = G.subgraph(list(comps[0])[:250])
        plt.figure(figsize=(11, 9))
        pos_ = nx.spring_layout(big, seed=1)
        colors = [PALETTE.get(g.loc[n_, "final"], "grey") for n_ in big.nodes]
        nx.draw_networkx(big, pos_, node_color=colors, node_size=60, with_labels=False, edge_color="#bbbbbb")
        plt.title(f"Largest co-crawling group ({len(comps[0])} IPs, node colors = category)")
        plt.axis("off")
        savefig("09_cocrawl_graph.png")
        pd.DataFrame([(k + 1, ip_) for k, c in enumerate(comps) for ip_ in c], columns=["group", "ip"]).to_csv(OUT / "cocrawl_groups.csv", index=False)
    bg = nx.Graph()
    ok_ = g[g["requests"] >= 5]
    for ip_, u_ in zip(ok_.index, ok_["ua"]):
        bg.add_edge("IP:" + ip_, "UA:" + u_)
    uas = sorted(((n_, bg.degree(n_)) for n_ in bg if n_.startswith("UA:")), key=lambda t: -t[1])[:5]
    print("\nUser agents used by the most IPs (bipartite IP-UA graph, degree):")
    for n_, dg in uas:
        cls_ = uaf.loc[n_[3:], "agent_class"] if n_[3:] in uaf.index else "?"
        print(f"  {dg:5d} IPs  [{cls_}]  ...{n_[3:][-70:]}")


@step
def sec_explain():
    head("13. WHY WERE THE TOP SUSPECTS FLAGGED? (SHAP)")
    if MODEL is None or Z is None:
        print("Skipped (no trained classifier).")
        return
    try:
        import shap
    except ImportError:
        print("shap not installed; skipping.")
        return
    c_ = g.loc[sub_idx]
    c_ = c_[(c_["agent_class"] == "Browser-like") & c_["final"].isin(["Hidden bot (strong)", "Hidden bot (possible)"])]
    if c_.empty:
        print("No hidden-bot suspects to explain.")
        return
    top_ = c_.sort_values(["votes", "p_botlike", "requests"], ascending=False).head(25)
    pos_ = sub_idx.get_indexer(top_.index)
    sv = shap.TreeExplainer(MODEL).shap_values(Z[pos_])
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    rows_ = []
    for k, ip_ in enumerate(top_.index):
        if g.loc[ip_, "p_botlike"] >= 0.5:
            why = "; ".join(f"{FEATS[j]}={g.loc[ip_, FEATS[j]]:.2f}" for j in np.argsort(sv[k])[::-1][:3] if sv[k][j] > 0)
        else:
            why = "classifier disagrees; flagged by: " + (",".join(R.columns[R.loc[ip_].values]) or "anomaly score")
        rows_.append(dict(ip=ip_, requests=int(g.loc[ip_, "requests"]), p_botlike=round(float(g.loc[ip_, "p_botlike"]), 2),
                          main_reasons=why))
    ex_ = pd.DataFrame(rows_)
    ex_.to_csv(OUT / "ip_suspects_explained.csv", index=False)
    ex_["ip"] = ex_["ip"].map(mask_ip)
    print("Top features pushing each suspect toward 'behaves like a declared bot' (SHAP):")
    print(ex_.head(12).to_string(index=False))


@step
def sec_dns():
    if RESOLVE_DNS is False:
        return
    head("15. DNS CHECKS (verify claimed search bots; look up suspects)")
    try:
        import dns.resolver
        import dns.reversename
    except ImportError:
        print("dnspython not installed; skipping DNS checks.")
        return
    try:
        res = dns.resolver.Resolver()
    except Exception as e:  # noqa: BLE001
        print(f"No DNS resolver configured on this node ({type(e).__name__}); skipping DNS checks.")
        return
    res.timeout = res.lifetime = 2.5
    budget = {"n": 0, "fail": 0}

    def ptr(ip_):
        if budget["n"] >= MAX_DNS_LOOKUPS or budget["fail"] >= 6:
            return None
        budget["n"] += 1
        try:
            ans = res.resolve(dns.reversename.from_address(ip_), "PTR")
            budget["fail"] = 0
            return str(ans[0]).rstrip(".").lower()
        except (dns.resolver.NXDOMAIN, dns.resolver.NoAnswer):
            budget["fail"] = 0
            return ""
        except Exception:  # noqa: BLE001
            budget["fail"] += 1
            return None

    def fwd_ok(host, ip_):
        for rtype in ("A", "AAAA"):
            if budget["n"] >= MAX_DNS_LOOKUPS:
                return False
            budget["n"] += 1
            try:
                if ip_ in {str(r) for r in res.resolve(host, rtype)}:
                    return True
            except Exception:  # noqa: BLE001
                pass
        return False

    probe = ptr("8.8.8.8")
    if not probe:
        print("DNS is not usable from this node (a reverse lookup of 8.8.8.8 should return dns.google but gave "
              f"{'no answer' if probe is None else 'an empty answer'}). Skipping DNS checks; the script makes no other network requests.")
        return
    print(f"DNS works (8.8.8.8 resolves to {probe}). Budget: {MAX_DNS_LOOKUPS} lookups.")
    suffixes = {"googlebot": (".googlebot.com", ".google.com"), "bingbot": (".search.msn.com",),
                "applebot": (".applebot.apple.com",), "yandexbot": (".yandex.ru", ".yandex.net", ".yandex.com"),
                "baiduspider": (".baidu.com", ".baidu.jp")}
    print("\nDo IPs that claim to be a search engine really belong to it? (forward-confirmed reverse DNS, random sample)")
    rng = random.Random(42)
    for name, suf in suffixes.items():
        cl = g[g["agent_name"] == name]
        if cl.empty:
            continue
        ips_ = list(cl.index)
        sample = rng.sample(ips_, min(25, len(ips_)))
        ok = 0
        done = 0
        for ip_ in sample:
            h_ = ptr(ip_)
            if h_ is None:
                break
            done += 1
            if h_ and h_.endswith(suf) and fwd_ok(h_, ip_):
                ok += 1
        if done:
            rate = ok / done
            print(f"  {name:<12} claimed by {len(ips_):5d} IPs ({int(cl['requests'].sum())} requests); "
                  f"{ok}/{done} sampled verified ({100 * rate:.0f}%)"
                  + ("   <- many impostors" if rate < 0.8 else ""))
    print("\nReverse DNS of the 25 busiest 'Hidden bot (strong)' IPs (cloud / hosting names are a strong hint):")
    rows_ = []
    for ip_ in g[g["final"] == "Hidden bot (strong)"].sort_values("requests", ascending=False).head(25).index:
        h_ = ptr(ip_)
        if h_ is None:
            break
        tag = "cloud/hosting" if any(w in h_ for w in ("amazonaws", "googleusercontent", "compute", "azure", "cloud",
                                                         "ovh", "hetzner", "digitalocean", "linode", "vultr", "contabo")) else ""
        rows_.append(dict(ip=ip_, rdns=h_ or "(none)", tag=tag, requests=int(g.loc[ip_, "requests"])))
    if rows_:
        r_ = pd.DataFrame(rows_)
        r_.to_csv(OUT / "ip_suspects_rdns.csv", index=False)
        r_["ip"] = r_["ip"].map(mask_ip)
        print(r_.to_string(index=False))
        print(f"  {sum(1 for x in rows_ if x['tag'])} of {len(rows_)} resolve to cloud/hosting names")
    print(f"\nDNS lookups used: {budget['n']} of {MAX_DNS_LOOKUPS}")


@step
def sec_dashboard():
    if px is None:
        print("\n(plotly not installed; skipping interactive dashboard)")
        return
    figs = []
    byc = df.groupby(["minute", "final"]).size().reset_index(name="requests")
    figs.append(px.area(byc, x="minute", y="requests", color="final", color_discrete_map={k: matplotlib.colors.to_hex(v) for k, v in PALETTE.items()},
                        title="Requests per minute by category"))
    sd = df.copy()
    sd["bot"] = np.where(sd["agent_name"] != "", sd["agent_name"], "(no named bot)")
    sd = sd.groupby(["final", "bot"]).size().reset_index(name="n")
    figs.append(px.sunburst(sd, path=["final", "bot"], values="n", title="Category, then named bot (requests)"))
    sc = g.reset_index().sort_values("requests", ascending=False, kind="stable").head(6000)
    sc["ip"] = sc["ip"].map(mask_ip)
    figs.append(px.scatter(sc, x="requests", y="asset_frac", color="final", log_x=True, hover_data=["ip", "browser", "rule_points", "anomaly", "p_botlike"],
                           color_discrete_map={k: matplotlib.colors.to_hex(v) for k, v in PALETTE.items()},
                           title="IPs: volume vs static-asset share (hover for details)"))
    tp = df.groupby(["final", "path"]).size().reset_index(name="n").sort_values("n", ascending=False).groupby("final").head(8)
    figs.append(px.treemap(tp, path=["final", "path"], values="n", title="Top paths per category"))
    html = ["<html><head><meta charset='utf-8'><title>Access log dashboard</title></head><body>",
            f"<h2>Access log dashboard: {total} requests, {n_ips} IPs</h2>"]
    for i, f_ in enumerate(figs):
        html.append(f_.to_html(full_html=False, include_plotlyjs=True if i == 0 else False))
    html.append("</body></html>")
    (OUT / "dashboard.html").write_text("\n".join(html), encoding="utf-8")


sec_ip_distribution()
sec_sessions()
sec_content()
sec_ai()
sec_referrers_devices()
sec_attacks()
sec_time()
sec_embedding()
sec_suspects()
sec_explain()
sec_network()
sec_dns()
sec_dashboard()

# =====================================================================
# 7. EXPORTS
# =====================================================================
g.to_csv(OUT / "ip_table.csv")
keep = ["time", "ip", "method", "path", "proto", "status", "size", "ref_kind", "ref_domain", "agent_class",
        "agent_name", "operator", "purpose", "browser", "os", "device", "content_group", "is_attack", "final"]
df[keep].to_csv(OUT / "requests_enriched.csv.gz", index=False)
_summary_file.flush()
head("FILES WRITTEN")
for fn in sorted(OUT.iterdir()):
    print(f"  {fn.name:<28} {human_bytes(fn.stat().st_size)}")
print("\nPrivacy: all files are owner-only (mode 600). Printed tables and dashboard.html mask the last IP octet; "
      "these CSVs hold full IPs:")
print("  ip_table.csv, ip_suspects.csv, ip_suspects_explained.csv, ip_suspects_rdns.csv, sessions.csv, cocrawl_groups.csv, "
      "requests_enriched.csv.gz")
print("Delete them when you are done. Undetermined/low-volume browser-like IPs cannot be judged from a log alone; treat the human share as a range.")
_summary_file.flush()
