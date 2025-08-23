# app.py
import os
import io
import time
import json
import math
import sqlite3
from datetime import datetime, timedelta
from typing import List, Dict, Any
import nltk

import streamlit as st
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk

import nltk

# Download required resources if not already present
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')


# --- External APIs ---
# X/Twitter v2 via tweepy
try:
    import tweepy
except Exception:
    tweepy = None

# Reddit via PRAW
try:
    import praw
except Exception:
    praw = None

# Google Trends via pytrends
try:
    from pytrends.request import TrendReq
except Exception:
    TrendReq = None

# PDF report (pure-Python)
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors


# ----------------------------
# CONFIG & CONSTANTS
# ----------------------------
st.set_page_config(page_title="Marketing Trend Extractor", layout="wide")

DB_PATH = "trends.db"
DEFAULT_KEYWORDS = [
    "marketing", "digital marketing", "social media", "seo", "sem", "content",
    "tiktok", "instagram", "facebook ads", "google ads", "email marketing",
    "performance marketing", "influencer", "ugc", "brand", "campaign",
    "conversion rate", "funnel", "remarketing", "retargeting", "programmatic",
    "ai marketing", "growth marketing", "paid media"
]

CATEGORY_RULES = {
    "Social Media Marketing": [
        "social media", "instagram", "facebook", "tiktok", "x", "twitter",
        "linkedin", "reels", "shorts", "influencer", "ugc", "community"
    ],
    "Content Marketing": [
        "content", "blog", "newsletter", "podcast", "video", "storytelling",
        "editorial", "repurpos", "copy", "content strategy", "thought leadership"
    ],
    "SEO": [
        "seo", "organic", "backlink", "schema", "search console",
        "keyword", "core web vitals", "crawler", "serp"
    ],
    "Paid Media / Performance": [
        "sem", "cpc", "ppc", "google ads", "facebook ads", "paid media",
        "performance marketing", "remarketing", "retargeting", "programmatic",
        "cac", "roas"
    ],
    "Email / CRM": [
        "email", "crm", "marketing automation", "lifecycle", "deliverability",
        "segmentation", "cdp"
    ],
    "Analytics & Data": [
        "analytics", "attribution", "ga4", "conversion rate", "cro", "funnel",
        "mixpanel", "amplitude", "mta", "incrementality"
    ],
    "AI in Marketing": [
        "ai marketing", "genai", "chatgpt", "gpt", "llm", "personalization",
        "recommendation", "agent", "automation"
    ],
    "Brand & Strategy": [
        "brand", "positioning", "campaign", "creative", "media mix", "go to market",
        "pricing", "growth marketing"
    ],
}

PLATFORMS = ["x", "reddit", "google_trends"]

# Make sure NLTK VADER lexicon is ready
try:
    nltk.data.find("sentiment/vader_lexicon.zip")
except LookupError:
    nltk.download("vader_lexicon", quiet=True)
SIA = SentimentIntensityAnalyzer()


# ----------------------------
# UTILITIES: DB
# ----------------------------
def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.cursor()
        cur.execute("""
        CREATE TABLE IF NOT EXISTS posts (
            id TEXT PRIMARY KEY,
            platform TEXT,
            created_at TEXT,
            title TEXT,
            text TEXT,
            url TEXT,
            author TEXT,
            category TEXT,
            sentiment REAL,
            engagement REAL,
            meta JSON,
            fetched_at TEXT
        )
        """)
        cur.execute("""
        CREATE TABLE IF NOT EXISTS trend_points (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            platform TEXT,
            topic TEXT,
            category TEXT,
            score REAL,
            sentiment REAL,
            engagement REAL,
            period_start TEXT,
            period_end TEXT,
            computed_at TEXT
        )
        """)
        conn.commit()


def upsert_post(row: Dict[str, Any]):
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.cursor()
        cur.execute("""
        INSERT OR REPLACE INTO posts (id, platform, created_at, title, text, url, author,
                                      category, sentiment, engagement, meta, fetched_at)
        VALUES (:id, :platform, :created_at, :title, :text, :url, :author,
                :category, :sentiment, :engagement, :meta, :fetched_at)
        """, {**row, "meta": json.dumps(row.get("meta", {}))})
        conn.commit()


def insert_trend_point(row: Dict[str, Any]):
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.cursor()
        cur.execute("""
        INSERT INTO trend_points (platform, topic, category, score, sentiment, engagement,
                                  period_start, period_end, computed_at)
        VALUES (:platform, :topic, :category, :score, :sentiment, :engagement,
                :period_start, :period_end, :computed_at)
        """, row)
        conn.commit()


def fetch_posts_df(start_date=None, end_date=None) -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        q = "SELECT * FROM posts"
        params = []
        if start_date and end_date:
            q += " WHERE datetime(created_at) BETWEEN datetime(?) AND datetime(?)"
            params = [start_date, end_date]
        return pd.read_sql_query(q, conn, params=params)


def fetch_trends_df(period_start=None, period_end=None) -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        q = "SELECT * FROM trend_points"
        params = []
        if period_start and period_end:
            q += " WHERE datetime(period_start) >= datetime(?) AND datetime(period_end) <= datetime(?)"
            params = [period_start, period_end]
        return pd.read_sql_query(q, conn, params=params)


# ----------------------------
# UTILITIES: TEXT, CATEG, SENTIMENT
# ----------------------------
def score_sentiment(text: str) -> float:
    if not text:
        return 0.0
    s = SIA.polarity_scores(text)
    return s["compound"]


def categorize(title: str, text: str) -> str:
    hay = f"{title or ''} {text or ''}".lower()
    best_cat, best_hits = "Other", 0
    for cat, keys in CATEGORY_RULES.items():
        hits = sum(k in hay for k in keys)
        if hits > best_hits:
            best_hits = hits
            best_cat = cat
    return best_cat


def contains_keywords(title: str, text: str, keywords: List[str]) -> bool:
    hay = f"{title or ''} {text or ''}".lower()
    return any(k.lower() in hay for k in keywords)


# ----------------------------
# FETCHERS
# ----------------------------
def fetch_x_recent(bearer_token: str, keywords: List[str], max_results: int = 50) -> List[Dict[str, Any]]:
    """
    Uses Twitter API v2 recent search to grab posts containing any keyword.
    Requires Elevated access. Fields: public_metrics for engagement.
    """
    if not tweepy:
        st.warning("tweepy is not installed. Skipping X fetch.")
        return []
    if not bearer_token:
        st.info("No X (Twitter) BEARER_TOKEN provided.")
        return []

    client = tweepy.Client(bearer_token=bearer_token, wait_on_rate_limit=True)
    query = " OR ".join([f'"{k}"' if " " in k else k for k in keywords]) + " lang:en -is:retweet"
    tweets = client.search_recent_tweets(
        query=query,
        tweet_fields=["created_at", "public_metrics", "lang"],
        user_fields=["username"],
        expansions=["author_id"],
        max_results=min(max_results, 100)
    )

    users = {u["id"]: u for u in tweets.includes.get("users", [])} if hasattr(tweets, "includes") else {}
    results = []
    if tweets.data:
        for t in tweets.data:
            u = users.get(t.author_id, {})
            title = None
            text = t.text
            engagement = 0.0
            if t.public_metrics:
                pm = t.public_metrics
                # Simple engagement heuristic
                engagement = pm.get("like_count", 0) + 2 * pm.get("retweet_count", 0) + 0.5 * pm.get("reply_count", 0)
            if contains_keywords(title, text, keywords):
                results.append({
                    "id": f"x_{t.id}",
                    "platform": "x",
                    "created_at": t.created_at.isoformat() if t.created_at else datetime.utcnow().isoformat(),
                    "title": title,
                    "text": text,
                    "url": f"https://x.com/{u.get('username', 'i')}/status/{t.id}",
                    "author": u.get("username", ""),
                    "meta": {"public_metrics": t.public_metrics},
                    "engagement": engagement
                })
    return results


def fetch_reddit(client_id: str, client_secret: str, user_agent: str,
                 subreddits: List[str], keywords: List[str], limit_per_sub: int = 50) -> List[Dict[str, Any]]:
    if not praw:
        st.warning("praw is not installed. Skipping Reddit fetch.")
        return []
    if not (client_id and client_secret and user_agent):
        st.info("Reddit API keys missing.")
        return []

    reddit = praw.Reddit(client_id=client_id, client_secret=client_secret, user_agent=user_agent)
    results = []
    for sub in subreddits:
        try:
            for post in reddit.subreddit(sub).hot(limit=limit_per_sub):
                title = post.title or ""
                text = post.selftext or ""
                if not contains_keywords(title, text, keywords):
                    continue
                engagement = float(post.score) + 0.5 * float(post.num_comments)
                results.append({
                    "id": f"reddit_{post.id}",
                    "platform": "reddit",
                    "created_at": datetime.utcfromtimestamp(post.created_utc).isoformat(),
                    "title": title,
                    "text": text[:10000],
                    "url": f"https://www.reddit.com{post.permalink}",
                    "author": str(post.author) if post.author else "",
                    "meta": {"subreddit": sub, "score": post.score, "num_comments": post.num_comments},
                    "engagement": engagement
                })
        except Exception as e:
            st.warning(f"Reddit subreddit fetch failed for r/{sub}: {e}")
    return results


def fetch_google_trends(kw_list: List[str], geo: str = "") -> List[Dict[str, Any]]:
    """
    Pulls interest over the past 7 days for keyword list; also today's trending searches.
    """
    results = []
    if not TrendReq:
        st.warning("pytrends is not installed. Skipping Google Trends fetch.")
        return results
    try:
        pytrends = TrendReq(hl='en-US', tz=0)
        # Interest over time for curated marketing terms
        chunk = kw_list[:5]  # keep request small; rotate if you want
        pytrends.build_payload(chunk, timeframe='now 7-d', geo=geo)
        iot = pytrends.interest_over_time()
        if not iot.empty:
            for ts, row in iot.iterrows():
                for kw in chunk:
                    val = float(row.get(kw, 0.0))
                    if math.isnan(val):
                        val = 0.0
                    results.append({
                        "id": f"gtrends_{kw}_{int(ts.timestamp())}",
                        "platform": "google_trends",
                        "created_at": ts.isoformat(),
                        "title": kw,
                        "text": f"Interest score: {val}",
                        "url": "",
                        "author": "GoogleTrends",
                        "meta": {"interest": val},
                        "engagement": val  # treat interest as engagement proxy
                    })
        # Trending searches today (if available by region)
        try:
            trending_df = pytrends.trending_searches(pn='united_states')
            if not trending_df.empty:
                for idx, row in trending_df.head(30).iterrows():
                    topic = str(row[0])
                    # Only keep marketing-ish
                    if contains_keywords(topic, "", DEFAULT_KEYWORDS):
                        results.append({
                            "id": f"gtrends_daily_{topic}_{idx}",
                            "platform": "google_trends",
                            "created_at": datetime.utcnow().isoformat(),
                            "title": topic,
                            "text": "Daily trending search",
                            "url": "",
                            "author": "GoogleTrends",
                            "meta": {"type": "trending_search"},
                            "engagement": 1.0
                        })
        except Exception:
            pass
    except Exception as e:
        st.warning(f"Google Trends fetch failed: {e}")
    return results


# ----------------------------
# PIPELINE: ENRICH, STORE
# ----------------------------
def enrich_and_store(raw_items: List[Dict[str, Any]], keywords: List[str]):
    now_iso = datetime.utcnow().isoformat()
    for item in raw_items:
        title = item.get("title", "") or ""
        text = item.get("text", "") or ""
        if not contains_keywords(title, text, keywords):
            continue
        sent = score_sentiment(f"{title}. {text}")
        cat = categorize(title, text)
        row = {
            "id": item["id"],
            "platform": item["platform"],
            "created_at": item.get("created_at", now_iso),
            "title": title[:280],
            "text": text[:5000],
            "url": item.get("url", ""),
            "author": item.get("author", ""),
            "category": cat,
            "sentiment": float(sent),
            "engagement": float(item.get("engagement", 0.0)),
            "meta": item.get("meta", {}),
            "fetched_at": now_iso
        }
        upsert_post(row)


def compute_weekly_trends(start: datetime, end: datetime):
    df = fetch_posts_df(start.isoformat(), end.isoformat())
    if df.empty:
        return pd.DataFrame()

    # Topic = title (or main keyword for gtrends)
    df["topic"] = df["title"].fillna("")
    agg = df.groupby(["platform", "topic", "category"]).agg(
        sentiment=("sentiment", "mean"),
        engagement=("engagement", "sum"),
        count=("id", "count")
    ).reset_index()

    # Simple composite "score"
    # Normalize per platform to reduce bias
    def norm_series(s: pd.Series) -> pd.Series:
        if s.max() == s.min():
            return pd.Series([0.0] * len(s), index=s.index)
        return (s - s.min()) / (s.max() - s.min())

    agg["sentiment_n"] = agg.groupby("platform")["sentiment"].transform(norm_series)
    agg["engagement_n"] = agg.groupby("platform")["engagement"].transform(norm_series)
    agg["volume_n"] = agg.groupby("platform")["count"].transform(norm_series)
    agg["score"] = 0.5 * agg["engagement_n"] + 0.3 * agg["volume_n"] + 0.2 * agg["sentiment_n"]

    # Save to trend_points
    for _, r in agg.iterrows():
        insert_trend_point({
            "platform": r["platform"],
            "topic": r["topic"],
            "category": r["category"],
            "score": float(r["score"]),
            "sentiment": float(r["sentiment"]),
            "engagement": float(r["engagement"]),
            "period_start": start.isoformat(),
            "period_end": end.isoformat(),
            "computed_at": datetime.utcnow().isoformat()
        })
    return agg.sort_values("score", ascending=False)


# ----------------------------
# REPORT GENERATION
# ----------------------------
def dataframe_to_html(df: pd.DataFrame, title: str) -> str:
    styles = """
    <style>
    body { font-family: Inter, system-ui, -apple-system, Arial; padding: 24px; }
    h1 { font-size: 26px; margin-bottom: 6px; }
    h2 { margin-top: 28px; }
    .meta { color: #666; font-size: 12px; margin-bottom: 18px; }
    table { border-collapse: collapse; width: 100%; }
    th, td { border: 1px solid #ddd; padding: 8px; font-size: 13px; }
    th { background: #f7f7f8; text-align: left; }
    .pill { display:inline-block; padding:3px 8px; border-radius:999px; background:#eef; }
    </style>
    """
    head = f"<h1>{title}</h1><div class='meta'>Generated at {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}</div>"
    tbl = df.to_html(index=False, escape=False)
    return f"<!doctype html><html><head><meta charset='utf-8'>{styles}</head><body>{head}{tbl}</body></html>"


def build_pdf_report(topics_df: pd.DataFrame, start: datetime, end: datetime) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4)
    styles = getSampleStyleSheet()
    elems = []

    elems.append(Paragraph("Weekly Marketing Trend Report", styles["Title"]))
    elems.append(Paragraph(f"Period: {start.date()} to {end.date()}", styles["Normal"]))
    elems.append(Spacer(1, 12))

    if topics_df.empty:
        elems.append(Paragraph("No data available for this period.", styles["Normal"]))
    else:
        # limit columns for readability
        view = topics_df[["platform", "topic", "category", "score", "sentiment", "engagement", "count"]].copy()
        view = view.sort_values("score", ascending=False).head(50)
        data = [list(view.columns)] + view.values.tolist()
        t = Table(data, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f7f7f8")),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.gray),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ALIGN", (3, 1), (5, -1), "RIGHT"),
        ]))
        elems.append(t)

    doc.build(elems)
    buf.seek(0)
    return buf.read()


# ----------------------------
# UI
# ----------------------------
def sidebar_config():
    st.sidebar.header("API Keys & Settings")

    st.sidebar.subheader("X (Twitter)")
    x_bearer = st.sidebar.text_input("X BEARER_TOKEN", value=os.getenv("X_BEARER_TOKEN", ""), type="password")

    st.sidebar.subheader("Reddit")
    r_id = st.sidebar.text_input("REDDIT_CLIENT_ID", value=os.getenv("REDDIT_CLIENT_ID", ""), type="password")
    r_secret = st.sidebar.text_input("REDDIT_CLIENT_SECRET", value=os.getenv("REDDIT_CLIENT_SECRET", ""), type="password")
    r_agent = st.sidebar.text_input("REDDIT_USER_AGENT", value=os.getenv("REDDIT_USER_AGENT", "trend-app/0.1"))

    st.sidebar.subheader("Google Trends")
    geo = st.sidebar.text_input("Google Trends GEO (optional, e.g., US, IN)", value="")

    st.sidebar.subheader("Keywords & Subs")
    kw_str = st.sidebar.text_area("Marketing Keywords (comma-separated)", value=", ".join(DEFAULT_KEYWORDS))
    subs_str = st.sidebar.text_input("Subreddits (comma-separated)", value="marketing, digital_marketing, SEO, PPC, socialmedia, ContentMarketing")

    st.sidebar.subheader("Controls")
    max_x = st.sidebar.slider("Max X posts per fetch", 20, 100, 50, 10)
    max_reddit = st.sidebar.slider("Max Reddit posts per subreddit", 20, 100, 50, 10)

    return {
        "x_bearer": x_bearer,
        "r_id": r_id,
        "r_secret": r_secret,
        "r_agent": r_agent,
        "geo": geo,
        "keywords": [k.strip() for k in kw_str.split(",") if k.strip()],
        "subreddits": [s.strip() for s in subs_str.split(",") if s.strip()],
        "max_x": max_x,
        "max_reddit": max_reddit
    }


def main():
    st.title("📈 Trend Extraction Workflow — Digital Marketing")
    st.caption("Monitor X, Reddit, and Google Trends → filter, analyze sentiment & engagement → categorize → weekly reports → historical comparison (SQLite).")

    init_db()
    cfg = sidebar_config()

    tab_fetch, tab_explore, tab_report, tab_export = st.tabs(["Fetch Data", "Explore & Analyze", "Generate Report", "Export & Admin"])

    with tab_fetch:
        st.subheader("Fetch from APIs")
        col1, col2, col3 = st.columns(3)
        fetched = []

        with col1:
            if st.button("Fetch X (Twitter)"):
                items = fetch_x_recent(cfg["x_bearer"], cfg["keywords"], max_results=cfg["max_x"])
                enrich_and_store(items, cfg["keywords"])
                st.success(f"Fetched & stored {len(items)} X items.")
                fetched.extend(items)

        with col2:
            if st.button("Fetch Reddit"):
                items = fetch_reddit(cfg["r_id"], cfg["r_secret"], cfg["r_agent"], cfg["subreddits"], cfg["keywords"], cfg["max_reddit"])
                enrich_and_store(items, cfg["keywords"])
                st.success(f"Fetched & stored {len(items)} Reddit items.")
                fetched.extend(items)

        with col3:
            if st.button("Fetch Google Trends"):
                items = fetch_google_trends(cfg["keywords"], geo=cfg["geo"])
                enrich_and_store(items, cfg["keywords"])
                st.success(f"Fetched & stored {len(items)} Google Trends items.")
                fetched.extend(items)

        if fetched:
            st.write(pd.DataFrame(fetched)[["platform", "title", "url", "engagement"]].head(20))

        st.info("Tip: Run these daily (or via a scheduler) to build your historical dataset.")

    with tab_explore:
        st.subheader("Explore")
        df = fetch_posts_df()
        if df.empty:
            st.warning("No posts yet. Fetch data first.")
        else:
            colf1, colf2, colf3 = st.columns(3)
            platforms = colf1.multiselect("Platforms", options=PLATFORMS, default=PLATFORMS)
            cats = colf2.multiselect("Categories", options=list(CATEGORY_RULES.keys()) + ["Other"], default=list(CATEGORY_RULES.keys()))
            min_eng = colf3.slider("Min Engagement", 0.0, 5000.0, 0.0, 10.0)

            mask = df["platform"].isin(platforms) & df["category"].isin(cats) & (df["engagement"] >= min_eng)
            view = df[mask].copy()
            view["created_at"] = pd.to_datetime(view["created_at"])
            view = view.sort_values("created_at", ascending=False)

            st.write(f"Rows: {len(view)}")
            st.dataframe(view[["platform", "created_at", "category", "title", "url", "sentiment", "engagement"]], use_container_width=True)

            st.markdown("#### Top Topics (weekly, computed on demand)")
            days = st.slider("Window (days)", 3, 14, 7)
            end = datetime.utcnow()
            start = end - timedelta(days=days)
            if st.button("Compute Weekly Trends from Historical"):
                agg = compute_weekly_trends(start, end)
                if agg.empty:
                    st.warning("No data in this window.")
                else:
                    st.dataframe(agg.head(50), use_container_width=True)

    with tab_report:
        st.subheader("Generate Weekly Report")
        end = datetime.utcnow()
        start = end - timedelta(days=7)
        st.write(f"Period: **{start.date()}** → **{end.date()}**")

        if st.button("Aggregate & Build Report"):
            agg = compute_weekly_trends(start, end)
            if agg.empty:
                st.warning("No trends to report.")
            else:
                # 15–20 current trends with analysis (top rows become the list)
                top_list = agg.sort_values("score", ascending=False).head(20).copy()
                top_list["analysis"] = top_list.apply(
                    lambda r: f"{r['topic']} — {r['category']}. Sentiment {r['sentiment']:.2f}. Engagement {r['engagement']:.0f}. Score {r['score']:.2f}.",
                    axis=1
                )

                st.markdown("##### Top 15–20 Trends (auto-analysis)")
                st.dataframe(top_list[["platform", "topic", "category", "sentiment", "engagement", "score", "analysis"]], use_container_width=True)

                # Build HTML report
                html = dataframe_to_html(top_list[["platform", "topic", "category", "sentiment", "engagement", "score", "analysis"]],
                                         f"Weekly Marketing Trend Report ({start.date()} → {end.date()})")
                html_bytes = html.encode("utf-8")
                st.download_button("⬇️ Download HTML Report", data=html_bytes, file_name=f"trend_report_{start.date()}_{end.date()}.html", mime="text/html")

                # Build PDF report
                pdf_bytes = build_pdf_report(agg, start, end)
                st.download_button("⬇️ Download PDF Report", data=pdf_bytes, file_name=f"trend_report_{start.date()}_{end.date()}.pdf", mime="application/pdf")

    with tab_export:
        st.subheader("Export & Admin")
        df_all = fetch_posts_df()
        if df_all.empty:
            st.info("No data to export yet.")
        else:
            st.write("All posts (sample):")
            st.dataframe(df_all.sort_values("created_at", ascending=False).head(200), use_container_width=True)

            csv = df_all.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download All Data (CSV)", data=csv, file_name="trends_all.csv", mime="text/csv")

        if st.button("Reset Database (danger)"):
            if os.path.exists(DB_PATH):
                os.remove(DB_PATH)
            init_db()
            st.success("Database reset.")


if __name__ == "__main__":
    main()
