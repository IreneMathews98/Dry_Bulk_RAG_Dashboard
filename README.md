# Osprey: dry bulk market dashboard + AI assistant

A local dashboard for the dry bulk shipping market:

- **Opening page**: interactive charts of Baltic spot timecharter averages and FFA forward prices for Capesize, Panamax and Supramax, with daily, week-on-week and month-on-month % changes, and the latest market news underneath.
- **Osprey AI**: a ChatGPT-style chat (opened with the **Ask Osprey AI** button). Ask a question in plain English and get a short answer grounded in news articles, with numbered, clickable citations and links to the source articles.

The question answering is a retrieval-augmented generation (RAG) pipeline:

- **Hybrid search** over ~49,000 shipping news articles (BM25 keyword search + dense embeddings with FAISS), merged with Reciprocal Rank Fusion and re-ranked by a cross-encoder.
- **A local LLM** (`qwen3:4b-instruct` through [Ollama](https://ollama.com)) writes the answer using only the retrieved passages, and cites every claim.
- **Date-aware answers**: questions about "recent", "current" or "latest" developments only search the most recent period that has data, and the page says which period that was.
- **Everything runs locally**: no API keys and no data leaves your machine.

Example questions:

- *How is the current dry bulk market?*
- *Any recent capesize newbuilding orders?*
- *What drove Panamax rates in March 2025?*
- *Has the Baltic Dry Index been falling recently?*

---

## Contents

- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Requirements](#requirements)
- [Setup](#setup)
- [Data](#data)
- [Running the app](#running-the-app)
- [Configuration](#configuration)
- [The system prompt](#the-system-prompt)
- [How "recent" questions are handled](#how-recent-questions-are-handled)
- [Evaluation](#evaluation)
- [FFA vs spot notebook](#ffa-vs-spot-notebook)
- [Performance](#performance)
- [Limitations](#limitations)

---

## How it works

```
                    ┌──────────────────────────── startup (once) ────────────────────────────┐
 data/*.csv  ──►  load + parse dates  ──►  dedupe  ──►  drop short texts  ──►  chunk (200 words, 50 overlap)
                                                                                     │
                                                         ┌───────────────────────────┴───────────────┐
                                                         ▼                                           ▼
                                                  BM25 index (rank_bm25)             bge-small-en-v1.5 embeddings
                                                                                     → FAISS index (cached in cache/)
                    └────────────────────────────────────────────────────────────────────────────────┘

 question ──► recency check ──► BM25 top-k ─┐
                                            ├─► Reciprocal Rank Fusion ─► cross-encoder rerank ─┬─► top 5 chunks ─► Ollama LLM ─► answer + [n] citations
                               dense top-k ─┘                                                   └─► top N articles ─► "Sources" list
```

### 1. Data loading and cleaning (`rag_engine.py`)

- Three sources are loaded and put into one table with the columns `source, title, date, author, link, text`:
  Hellenic Shipping News, Splash247 and Breakwave Advisors.
- Dates are parsed per source (Hellenic uses day-first dates, the others month-first).
- Duplicates are removed: first by exact link, then by near-identical titles (titles sharing their first six words are compared with `difflib.SequenceMatcher`, threshold 0.92).
- Articles with less than 50 characters of text are dropped.
- Each article is flagged as a **market report** if it mentions a Baltic index (BDI, BCI, C5TC, ...), FFAs, rate or earnings levels, or a `$/day` figure. This flag is used for recent market questions (see below).

### 2. Chunking

Each article (`title + ". " + text`) is split into overlapping chunks of 200 words with a 50-word overlap. With the current data this gives ~92,000 chunks.

### 3. Indexing

| Index | Model / library | Notes |
|---|---|---|
| Keyword | `rank_bm25.BM25Okapi` | lower-cased alphanumeric tokens, stopwords removed |
| Dense | `BAAI/bge-small-en-v1.5` + `faiss.IndexFlatIP` | normalised embeddings (cosine similarity); queries get the BGE query prefix |

The FAISS index and embeddings are saved to `cache/prod_faiss.index` and `cache/prod_embeddings.npy`. On the next start they are reused if the number of chunks hasn't changed, and rebuilt automatically if it has.

### 4. Retrieval

Two retrieval passes run for every question:

| Pass | Purpose | BM25 top-k | Dense top-k | After fusion | Final |
|---|---|---|---|---|---|
| Chunk-level | context passages given to the LLM | 100 | 100 | 30 | 5 chunks |
| Article-level | "Sources" list on the page | 200 | 200 | 50 | 5–10 articles (user choice), newest first |

Both passes merge the BM25 and dense rankings with **Reciprocal Rank Fusion** (k = 60) and then re-rank the candidates with the cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`. Article-level scores are the best score of any chunk in the article.

### 5. Answer generation

The top 5 chunks are numbered `[1]`–`[5]`, each with a header giving its title, source and publication date. They are sent to the local Ollama model with:

- the **system prompt** from `rag_system_prompt.py` (rules + dry bulk terminology reference), and
- a short **reminder** after the passages repeating the key rules (stay under 150 words, cite every claim, answer partially or refuse when the passages don't cover the question).

If nothing relevant is retrieved, the model answers with a fixed sentence:
*"The articles don't contain enough information to answer this question."*

The citation numbers in the answer are extracted so the page can link each `[n]` to its passage.

### 6. Web app (`app.py`)

| Route | Page |
|---|---|
| `/` | Opening dashboard: price charts, latest news, **Ask Osprey AI** button |
| `/chat` | Osprey AI chat. `?q=...` asks that question straight away; `/ask?q=...` (old links) redirects here |
| `/article/<id>` | One article in Osprey: its text, a **Show original source** button, a side chat about the article, and links to articles from the same and previous days |
| `/api/article/<id>/answer?q=...&rid=...` | Answers a question from that article only; returns `{html}` (the rendered `_article_answer.html`), `{cancelled}` or `{error}` |
| `/api/answer?q=...&n=8&rid=...` | Works out the answer; returns `{html}` (the rendered `_result.html`), `{cancelled}` or `{error}` |
| `/api/cancel` (POST `rid`) | Stops the question with that request id |
| `/status` | JSON `{ready, status}` of the search engine, polled while it warms up |
| `/loading/<frame>.png` | frames of the loading animation, served from `loading/` |
| `/logo.png` | the site logo, `loading/Ship-logo.png`, trimmed to a square |

**The chat** works like ChatGPT: questions appear on the right, answers on the left. Enter sends (Shift+Enter for a new line), the example questions on an empty chat are clickable, and **New chat** clears the thread. Each answer shows any spelling corrections, the answer with clickable [n] citation chips (they open and highlight that passage), and folded **Sources** and **Passages used** sections. Each question is answered on its own: the chat has no memory of earlier questions, and the thread is not saved when the page is closed.

**Article pages.** News items on the dashboard (and in the "more news" lists) open in Osprey at `/article/<id>`:

- The article text, split into numbered paragraphs (the scraped text has no line breaks, so sentences are grouped into paragraphs of ~60+ words; Splash's trailing "Tags ..." line is removed). **Show original source** opens the publisher's page.
- **A side chat** (*Ask about this article*) answers from that article only, with its own prompt (`ARTICLE_SYSTEM_PROMPT` in `rag_system_prompt.py`, which shares the terminology section with the main prompt). Citations like [3] point at the article's paragraph numbers; clicking one scrolls to and highlights that paragraph. Articles over 2,000 words send only the paragraphs the cross-encoder ranks most relevant to the question.
- **More news from the same and previous days**: up to 8 articles from each of the three most recent days with articles up to the article's date, market reports first; each opens the same kind of page.

**While an answer is being worked out**, the chat shows the frames in `loading/` played in numeric order (1, 2, ..., 10, then looping) and a seconds counter in place of the answer, and the send button turns into **Stop**. Users who have "reduce motion" switched on see a still frame.

**Stopping**: Stop (or asking a new question, or leaving the page) sends `/api/cancel`. The engine checks for it between retrieval steps and between generated tokens; the LLM call is streamed, so closing the stream ends the generation in Ollama. The page shows "Stopped" straight away; the server needs at most a few seconds to wind down (it can't interrupt the model while it is still reading the prompt). **Ask again** reruns the question.

### 8. Spelling correction

Misspelled words in a question are replaced by the closest word the articles use often, before searching. This matters for the keyword search (BM25) and for detecting "recent" and "market" questions, which need exact words; the dense search and the LLM cope with typos anyway.

- The vocabulary is built from the article chunks at start-up (the number of chunks each word appears in).
- A word is left alone if it is short (under 4 letters), a stopword, or appears in at least 3 chunks.
- Otherwise it is replaced by the most similar word (`difflib`, similarity >= 0.8, same first letter, appearing in at least 20 chunks). Among equally close words, the most common wins, so "markt" becomes "market", not "markit".
- Examples: *"curent dry bulk markt"* -> *"current dry bulk market"*, *"recetly capesise newbuilding ordres"* -> *"recently capesize newbuilding orders"*, *"panamx"* -> *"panamax"*.
- The chat shows "Searched for ..." with each correction, so a wrong correction is easy to spot.

Grammar mistakes need no handling: the search works on words and meaning, and the LLM reads the question as written.

The data load and index build start in a background thread when the app starts, so the pages open right away. The price charts are available immediately; the news list and the chat show a "getting ready" status and refresh themselves until the engine is ready.

### 7. Price dashboard (`prices.py`, `templates/home.html`)

`prices.py` builds the price table the same way as `FFA_spot.ipynb`: the spot timecharter averages **C5TC, P4TC and S10TC** from `Freight data.csv`, next to the Baltic Forward Assessments for the matching contracts (**5TC, 4TC, 10TC**: current month, +1 month, +2 months) from the `bfa_*.csv` files. Unlike the notebook it merges outer, so FFA dates after the last spot date are kept. It loads once (under a second) and is cached.

On the page:

- **One tile per vessel class** shows the latest spot level with its daily, week-on-week and month-on-month change (▲ green for rises, ▼ red for falls). Clicking a tile switches the chart and table to that class.
- **The chart** (plain SVG + JavaScript, no chart library or CDN) shows spot and the three FFA contracts. Choose the time range (1M, 3M, 6M, 1Y, 5Y, All) and the measure: price in $/day, or the daily, week-on-week or month-on-month % change. Hovering shows every series' value at that date (and its three changes in price view). Click legend items to hide or show a series.
- **The table** under the chart lists the latest value and changes for each series of the selected class.
- **Changes** compare each series with its own previous trading day, the last value at least 7 days earlier, and the last value at least one calendar month earlier, so holidays and missing days don't distort them.
- **Latest news** lists the 12 newest market reports (articles mentioning indices, FFAs or rate levels), with a tab for all news.

---

## Project structure

```
dry_bulk_rag_dashboard/
├── app.py                 # Flask app: routes, background engine start-up, /status endpoint
├── rag_engine.py          # data cleaning, chunking, BM25 + FAISS retrieval, RRF, reranking, Ollama call
├── rag_system_prompt.py   # system prompt, refusal sentence and the reminder added after the passages
├── prices.py              # spot + FFA price table for the opening page (same logic as FFA_spot.ipynb)
├── requirements.txt
├── templates/
│   ├── home.html          # opening dashboard: price charts, latest news, Ask Osprey AI button
│   ├── chat.html          # Osprey AI chat
│   ├── article.html       # one article: text, original-source link, side chat, related news
│   ├── _article_answer.html  # one answer in an article's side chat
│   ├── _result.html       # one answer with its sources and passages; rendered by /api/answer
│   └── _topbar.html       # Osprey logo + name and the page navigation
├── loading/               # frames 1.png ... 10.png of the sailing-ship loading animation, and Ship-logo.png
├── static/
│   ├── style.css
│   └── chat.js            # chat behaviour shared by the chat page and the article side chat
├── data/                  # input CSVs (not in the repo, see "Data")
├── cache/                 # FAISS index + embeddings, built automatically (not in the repo)
├── prompt_info/           # reference glossaries the terminology section of the prompt was written from (not in the repo)
├── eval/
│   ├── questions.jsonl    # 40 test questions by category, with the articles that answer them (once labelled)
│   ├── label.py           # interactive labelling of relevant articles per question
│   ├── run_eval.py        # runs the questions through the engine and scores them
│   ├── metrics.py         # scoring: retrieval hit/MRR/recall, refusals, citations, invented figures
│   ├── report.py          # writes the Markdown report
│   ├── test_eval.py       # tests for the harness (no data or models needed)
│   ├── report.md          # report of the latest run
│   └── results/           # raw answers and scores per run (not in the repo)
├── FFA_spot.ipynb         # side analysis: FFA forward prices vs spot timecharter averages
└── FFA_with_Spot.csv      # output of that notebook (not in the repo)
```

---

## Requirements

- **Python 3.10+**
- **[Ollama](https://ollama.com/download)** installed and running
- About **6 GB of free disk space** (Python packages, embedding/reranking models, the Ollama model, the FAISS cache)
- **8 GB+ RAM**; 16 GB or more is more comfortable, since the dense index and all articles are held in memory
- A GPU is optional. With a 4 GB GPU (tested on a GTX 1650), answers take about 20 seconds; CPU-only is slower.

---

## Setup

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/dry_bulk_rag_dashboard.git
cd dry_bulk_rag_dashboard

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install the Python dependencies
pip install -r requirements.txt

# 4. Download the LLM (optional: the app pulls it automatically on first start)
ollama pull qwen3:4b-instruct
```

The embedding model (`BAAI/bge-small-en-v1.5`) and the reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) are downloaded from Hugging Face automatically the first time the app runs.

Then put your article CSVs in `data/` (next section).

---

## Data

The article data is **not included** in this repository. It is scraped full-text news, which is copyrighted by the publishers. To run the app, put three CSV files in `data/`:

| File | Source | Required columns | Date format |
|---|---|---|---|
| `Hellenic_df_full_with_articles.csv` | Hellenic Shipping News | `source`, `title`, `date`, `author`, `link`, `text` | day-first (e.g. `09/09/2026`) |
| `splash_df_full_with_articles.csv` | Splash247 | `source`, `title`, `date`, `author`, `link`, `text` | month-first / ISO |
| `extracted_articles_new.csv` | Breakwave Advisors | `Title`, `Date`, `Link`, `Content` | month-first / ISO |

Notes:

- The `source` column must contain `Hellenic` and `splash` respectively (the date parser chooses the date format by source name). Breakwave's source name is added by the code.
- `author` may be empty.
- To use different sources, edit `load_sources()` and `parse_dates()` in `rag_engine.py`.

When the data changes, the FAISS cache is rebuilt automatically on the next start, because the chunk count no longer matches. You can also delete the `cache/` folder to force a rebuild.

**Price data** for the opening page (licensed Baltic Exchange data, also not included) goes in the same folder:

| File | Required columns |
|---|---|
| `Freight data.csv` | `Date` (`MM-DD-YY`), `C5TC`, `P4TC`, `S10TC` |
| `bfa_cape.csv`, `bfa_panamax.csv`, `bfa_supramax.csv` | `ArchiveDate` (`DD-Mon-YYYY`), `RouteIdentifier` (e.g. `5TC_CCURMON`, `4TC_P+1MON`, `10TC_S+2MON`), `RouteAverage` |

Without these files the opening page still works; it just shows a note in place of the charts.

---

## Running the app

1. Make sure Ollama is running (open the Ollama app, or run `ollama serve`).
2. Start the dashboard:

   ```bash
   python app.py
   ```

3. Open **http://127.0.0.1:5000** in your browser. The opening page shows the price charts and the latest news.
4. Press **Ask Osprey AI** to open the chat. Type a question (or pick an example), choose how many source articles to show (5–10) and press Enter. Press **Stop** to cancel a question, **New chat** to start over and **Dashboard** to go back.

The first start is slow: the app loads and cleans all articles, builds the BM25 index, builds or loads the FAISS index, and loads the models. Building the embeddings from scratch (no cache) for ~92,000 chunks can take a long time on CPU. Later starts reuse the cache. The page shows the current step while it warms up.

Stop the app with `Ctrl+C` in the terminal.

---

## Configuration

All settings are constants at the top of `rag_engine.py`:

| Setting | Default | What it does |
|---|---|---|
| `OLLAMA_MODEL` | `qwen3:4b-instruct` | Ollama model used for answers. Use a non-thinking/instruct model: the plain `qwen3:4b` "thinks" first and was ~15× slower in testing. |
| `EMBED_MODEL_NAME` | `BAAI/bge-small-en-v1.5` | Dense embedding model. Changing it requires deleting `cache/`. |
| `RERANK_MODEL_NAME` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder used for re-ranking. |
| `RECENT_MIN_ARTICLES` | `20` | Minimum number of articles in the "recent" window. |
| `RECENT_MIN_MARKET_ARTICLES` | `30` | Minimum number of market reports in the "recent" window. |

LLM call options (in `generate_answer`):

| Option | Value | Why |
|---|---|---|
| `num_ctx` | `8192` | Context window large enough for the system prompt (~1,000 tokens) + 5 passages + the answer. Without it, Ollama's default can silently cut off the start of the prompt. |
| `num_predict` | `400` | Hard cap on answer length, so a small model can't run on for minutes. |

---

## The system prompt

`rag_system_prompt.py` holds three things:

- **`RAG_SYSTEM_PROMPT`**: rules plus a compact dry bulk **terminology reference** (vessel classes, Baltic indices and route codes, FFAs, chartering terms, port operations, regions, market language). The terminology helps a small model read the passages correctly, e.g. that index points and `$/day` are different units, or that `C5` (a route) is not `C5TC` (the Capesize average). The model is told never to cite the terminology or use it as a source of facts.
- **`RAG_REFUSAL_PHRASE`**: the exact sentence used when the passages contain nothing relevant.
- **`RAG_USER_REMINDER`**: the key rules repeated after the passages, where a small model is most likely to follow them.

Main rules the model must follow:

- answer only from the passages, and cite every claim (`[1]`, `[2]`, ...);
- when passages disagree, prefer the newest, and interpret "this week", "Friday" and similar against the passage's own date;
- quote numbers exactly with unit and period, with no unsupported calculations;
- keep **spot** (today's index or route levels) and **forward** (FFA prices for future months/quarters) separate;
- answer the covered part of a question and say what is missing, and refuse only when nothing relevant is present.

The terminology section was written from the glossaries in `prompt_info/` (chartering and maritime glossaries; not included in the repo).

---

## How "recent" questions are handled

A question counts as a *recent* question if it contains words like *recent, lately, latest, current, nowadays, this week, past few weeks*, and doesn't name a year other than the current one.

For these questions:

1. **The time window starts from the newest article, not today's date.** It is the latest calendar month that has data: today's month, or the month of the newest article if the data is behind.
2. **The window is widened** back one month at a time until it has at least `RECENT_MIN_ARTICLES` articles **and** `RECENT_MIN_MARKET_ARTICLES` market reports.
3. **Words like "current" and "lately" are removed** from the search query, since the date window already handles them.
4. **If the question is about the market** (it mentions *market, rates, index, earnings, freight*), only market reports in the window are searched, so company news that happens to say "dry bulk market" doesn't crowd them out.
5. The page states which months were searched, how many articles and market reports they contained, and, if the data is behind, the date of the newest article. The LLM is told the same, so it describes the market "as of" that date.

---

## Evaluation

`eval/` measures how well the app answers, so a change (prompt, model, chunk size, retrieval settings) can be shown to help instead of looking like it helps on a few hand-picked questions.

### The question set

`eval/questions.jsonl` holds 40 questions in 11 categories: recent market, market history, FFAs, commodities, ports and routes, fleet, regulation, companies, terminology traps (units, `C5` vs `C5TC`, a misspelled question) and 5 questions the app **should refuse** (no article can answer them). Each line looks like:

```json
{"id": "h1", "category": "market_history", "question": "What drove Panamax rates in March 2025?",
 "expect": "answer", "time_sensitive": false, "relevant_links": ["https://..."]}
```

`relevant_links` lists the articles a good answer could be written from. They are stored by link, so they survive index rebuilds.

### What is measured

| Group | Metric | Needs labels |
|---|---|---|
| Retrieval | relevant article among the 5 passages (hit@5), MRR, recall; same for the Sources list | yes |
| Refusals | refuses when it should; doesn't refuse when it shouldn't | no |
| Citations | every `[n]` points to a real passage; every sentence with a figure has a citation | no |
| Invented figures | every number ≥ 10 in the answer appears in a passage, its date, or the question | no |
| Format | answer within 150 words | no |
| Support (optional) | a judge model says whether each cited sentence is supported by the passages it cites | no |
| Speed | retrieval and generation time (median, 90th percentile) | no |

The invented-figures check is a cheap, deterministic stand-in for a faithfulness check: a 4B model's most harmful error is a wrong number. It also flags reformatted numbers ("20k" for "20,000"), so review its hits by hand.

### Running it

```bash
# once: label the relevant articles for each question (search only, no LLM)
python eval/label.py

# retrieval only: a few minutes, good for tuning search settings
python eval/run_eval.py --retrieval-only

# full run: retrieval + answers, ~15 minutes for 40 questions on a GTX 1650
python eval/run_eval.py

# compare with an earlier run
python eval/run_eval.py --compare eval/results/<earlier run>/summary.json

# subsets, and an optional judge model for citation support
python eval/run_eval.py --category ffa
python eval/run_eval.py --ids m1,h1,x2 --judge qwen3:4b-instruct
```

Each run writes `eval/results/<timestamp>/` (answers, scores, `summary.json`, `report.md`) and copies the report to `eval/report.md`. The report records the git commit, the models, a hash of the system prompt and the data size, so two runs can be compared fairly. Don't run it while the app is open: both load the same models and compete for Ollama.

Notes:

- Questions marked `time_sensitive` ("current", "recent") depend on the newest data, and their labels go stale when new articles are added. Compare them only between runs on the same data, and relabel them after a data refresh (`python eval/label.py --ids m1,m2,... `).
- Run `python eval/test_eval.py` after changing the harness; it needs no data or models.

---

## FFA vs spot notebook

`FFA_spot.ipynb` is the analysis the opening page's charts are based on (`prices.py` repeats its logic, so the app doesn't need the notebook or its output). It combines Baltic Forward Assessment (BFA) data for Capesize (5TC), Panamax (4TC) and Supramax (10TC) contracts with the spot timecharter averages (C5TC, P4TC, S10TC). It writes a daily table to `FFA_with_Spot.csv`: spot vs current-month, +1 month and +2 month forward prices, from 2010 onward.

It expects `data/bfa_cape.csv`, `data/bfa_panamax.csv`, `data/bfa_supramax.csv` and `data/Freight data.csv`. These are licensed Baltic Exchange data and are not included.

---

## Performance

Measured on a laptop with 24 GB RAM and a GTX 1650 (4 GB VRAM):

| Step | Time |
|---|---|
| Start-up with an existing cache | about a minute (loading ~49,000 articles, building BM25, loading the models) |
| Retrieval (both passes) | a few seconds |
| Answer generation (`qwen3:4b-instruct`, ~100–150 words) | ~15–25 seconds |

`qwen3:4b-instruct` doesn't fully fit in 4 GB of VRAM with an 8k context (about 20% runs on the CPU). A smaller model such as `qwen3:1.7b` would be faster but follows the citation and refusal rules less reliably.

---

## Limitations

- **Answers are only as current as the data.** If the scrape is behind, "current" questions are answered as of the newest article, and the page says so.
- **A 4B model makes mistakes.** It can occasionally misread a passage, for example attributing a vessel count to the wrong ship type. Check the cited passages for anything important; they are shown below every answer.
- **Market report detection is a keyword heuristic** (`MARKET_PATTERN` in `rag_engine.py`), so it can include articles that only mention a rate in passing.
- **Only 5 passages** are given to the LLM, so broad questions ("summarise 2025") get a narrow answer.
- **English only**, and tuned for dry bulk shipping terminology.
- **Not financial advice.** The dashboard summarises news coverage; it doesn't forecast markets.

---

## Acknowledgements

- News sources: [Hellenic Shipping News](https://www.hellenicshippingnews.com), [Splash247](https://splash247.com), [Breakwave Advisors](https://www.breakwaveadvisors.com)
- Models: [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2), [Qwen3](https://ollama.com/library/qwen3) via Ollama
- Libraries: Flask, pandas, NumPy, FAISS, rank-bm25, sentence-transformers
