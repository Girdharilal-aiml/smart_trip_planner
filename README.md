# AI-Based Smart Trip Planner (Hybrid Recommendation System)

A trip planner that recommends tourist attractions and builds a **day-by-day itinerary** within your
budget, daily time limit and the weather. It combines **collaborative filtering** (matrix factorisation),
**content-based filtering** (TF-IDF + cosine similarity) and a **hybrid** that also works for new users.
It supports two datasets side by side: Indonesian attractions (Kaggle tourism data, prices in IDR) and the
original Pakistani activities (Karachi, Lahore, Islamabad; prices in PKR).

Everything in this README about results comes from code in this repository (`scripts/evaluate.py`).

## Features
- Destination, dates, duration, budget (any currency, converted live), travel style and interests.
- **Hybrid recommendations** with a 0-100 score, a bar showing each part (collaborative / content / public rating) and a plain-language reason.
- **Cold-start handling**: unknown users, users with only a few ratings, interests-only visitors.
- **Itinerary**: start times, visit durations, travel time between stops, price per stop, daily cost; never exceeds the budget; outdoor stops avoided on rainy days.
- **Weather** for the trip dates (Open-Meteo, within its 16-day forecast window); **currency conversion**; **expense tracker** (original `ExpenseTracker`).
- Three ways to use it: web interface (`app.py`), command line (`python -m recsys.cli`), and the original CLI (`main.py`, unchanged).

## Architecture
![Architecture](docs/architecture.svg)

```mermaid
flowchart LR
  D[(CSV + JSON data)] --> L[data_loader / catalog]
  L --> T[scripts/train_models.py]
  T --> M[(models/*.npz, *.joblib, *.json)]
  M --> H[hybrid.py]
  L --> H
  CF[collaborative.py] --> H
  CB[content_based.py] --> H
  H --> S[service.py]
  W[services.py: weather + currency APIs] --> S
  S --> I[itinerary.py]
  I --> S
  S --> UI[app.py web UI / recsys.cli]
```

**Data flow for one request** (`recsys/service.py`): validate input -> convert the budget to the destination's
currency -> split the budget (25% food, 10% transport, 65% attractions; original `planner.allocate_budget`) ->
rank attractions with the hybrid (city and price filtered) -> fetch the weather for the trip dates (failure is
non-fatal) -> build the itinerary -> return JSON for the interface.

Separation of concerns: data loading (`data_loader.py`, `catalog.py`), preprocessing (`text_processing.py`), model
training (`scripts/train_models.py`), recommendation logic (`collaborative.py`, `content_based.py`, `hybrid.py`),
itinerary (`itinerary.py`), external APIs (`services.py`, original), validation (`validation.py`, original, extended),
interface (`app.py`, `templates/`, `static/`).

## Datasets
| | Indonesia (Kaggle) | Pakistan (original app) |
|---|---|---|
| Attractions | 437 in Jakarta, Bandung, Yogyakarta, Semarang, Surabaya | 30 in Karachi, Lahore, Islamabad |
| Prices | IDR (137 attractions are free) | PKR |
| Ratings | 9,597 cleaned ratings from 300 users | none |
| Visit duration | `Time_Minutes` (232 of 437 were missing and filled with the category median in the notebook; these are flagged **est.**) | **estimates written for this project** (`data/pakistan/activity_details.json`), flagged **est.** |
| Coordinates | yes (used for travel time) | none (flat 30 min between stops) |
| Descriptions | Indonesian | short English descriptions written for this project |

Both datasets are kept as they were; `recsys/catalog.py` merges them into one table with a currency per row, so a
trip is always planned in the destination's currency. Notebook statistics: 10,000 original ratings, 9,597 after removing
duplicates, split 7,677 train / 1,920 test (`random_state=42`), rating-matrix sparsity about 92.7%.

**Setting (indoor/outdoor) of Indonesian attractions** is a heuristic from the category and name keywords (the dataset has no such field), marked as estimated in the code.

## Preprocessing
- Ratings: duplicates removed and missing values handled in the notebook (cleaned files in `data/processed/`).
- Text (`recsys/text_processing.py`): lowercase, remove URLs/digits/punctuation, remove short English + Indonesian stop-words, no stemming. Each attraction document = name (twice) + English category terms + tags + city + description. Price, rating and coordinates are deliberately **not** in the text.

## Recommendation algorithms
**Collaborative filtering** (`recsys/collaborative.py`): biased matrix factorisation, `rating(u,i) = mu + bu + bi + qi . pu`, clipped to 1-5, trained on **observed ratings only** (missing ratings are never zeros). Unknown users/items follow Surprise's rule (unknown parts contribute nothing). New users with a few ratings get a profile by *fold-in* (regularised least squares with item factors fixed).

**The original Surprise SVD was recovered** (see next section) and is the default collaborative model. A NumPy SGD re-implementation (`fit_numpy_mf`) is also included so models can be retrained without Surprise; it is *not* Surprise and gives slightly different numbers.

**Content-based** (`recsys/content_based.py`): TF-IDF (unigrams + bigrams, sublinear tf) and cosine similarity. A user profile is the weighted average of the vectors of places they rated >= 4 plus their stated interests (expanded with English synonyms, e.g. *culture* -> museum, heritage, art).

**Hybrid** (`recsys/hybrid.py`): `score = w_cf*CF + w_cb*CB + w_prior*PRIOR`, all parts scaled to 0-1.
- CF = predicted rating rescaled; CB = cosine to the profile (min-max over the candidates); PRIOR = the dataset's public rating (0.5 when unknown).
- **Weights depend on user confidence:** `w_cf = cf_max * n / (n + cf_halfway)` with n = number of ratings. A new user (n = 0) gets no CF weight; a heavy user leans on CF. The rest goes to content (share `content_share`) and the public rating. If a part cannot be computed for an item (e.g. Pakistani places have no ratings, so no CF), its weight is redistributed to the other parts for that item.
- Parameters were chosen on a **validation split taken from the training data**, never on the test set (`models/hybrid_params.json`).
- Filters: city, categories ("only these interests"), maximum price; rated places are excluded by default.

| User situation | Mode | Parts used |
|---|---|---|
| Dataset user with ratings | personalised | CF + content + public rating |
| Not in dataset, rated a few places | limited_history | fold-in CF + content + public rating |
| Not in dataset, interests only | interests_only | content + public rating |
| Nothing known | prior_only | public rating |
| Pakistani destination | (any) | content + interests only; CF not applicable |

## Recovering the original Surprise SVD (Windows Application Control)
`models/svd_model.pkl` cannot be loaded on the project's Windows machine because Application Control blocks Surprise's
compiled module. **No security setting is touched.** Instead, `scripts/recover_svd.py` was run on a Linux machine where
Surprise imports; it copied the learned parameters (mu, bu, bi, pu, qi) into `models/svd_recovered.npz`, which needs only NumPy.
Verified: the NumPy predictions equal Surprise's exactly (maximum difference 0.0) and re-evaluating on the notebook's test split gives
RMSE 1.374804 / MAE 1.174871, identical to `data/processed/svd_evaluation.csv`. The original pickle was not modified.
(If you need to redo this: `pip install -r requirements-optional.txt` on a machine where Surprise works, then `python scripts/recover_svd.py`.)

**Note on the recorded numbers:** `svd_evaluation.csv` records Optimized SVD as RMSE 1.3748 / MAE 1.1749. Your project brief quoted 1.3776 / 1.1781. The saved model reproduces the CSV values exactly, so those are the authoritative ones for the saved model. The saved model's `random_state` is `None` (training was not seeded), so a different run of the same search can plausibly give slightly different numbers such as the ones in the brief.

## Model evaluation
Split = the notebook's split (7,677 train / 1,920 test). Relevant item for ranking = held-out test rating >= 4. Full definitions and assumptions are in `recsys/evaluation.py` and `reports/evaluation_report.md`.

Previously recorded (unchanged): 
| Model | RMSE | MAE |
|---|---|---|
| SVD - Baseline | 1.4101 | 1.2045 |
| SVD - Optimized | 1.3748 | 1.1749 |

**Rating prediction (test split)**

| Model | RMSE | MAE |
|---|---|---|
| Baseline: global mean | 1.3590 | 1.1453 |
| Baseline: item mean | 1.4031 | 1.1982 |
| Baseline: user mean | 1.3781 | 1.1777 |
| Collaborative: Surprise SVD (optimized, recovered) | 1.3748 | 1.1749 |
| Collaborative: NumPy MF (re-implementation) | 1.3877 | 1.1868 |
| Content-based (similarity-weighted own ratings) | 1.3783 | 1.1784 |
| Hybrid (recovered SVD + content) | 1.3760 | 1.1767 |
| Hybrid (NumPy MF + content) | 1.3769 | 1.1776 |

**Ranking, protocol A (rank the whole catalogue minus the user's training items), K=10**

| Model | P@10 | R@10 | F1@10 | P@10 95% CI |
|---|---|---|---|---|
| Baseline: random | 0.0051 | 0.0227 | 0.0077 | [0.0025, 0.0079] |
| Baseline: most-rated (popularity) | 0.0051 | 0.0160 | 0.0074 | [0.0025, 0.0079] |
| Baseline: public rating | 0.0069 | 0.0261 | 0.0100 | [0.0040, 0.0097] |
| Collaborative: Surprise SVD (recovered) | 0.0072 | 0.0252 | 0.0107 | [0.0043, 0.0105] |
| Collaborative: NumPy MF | 0.0087 | 0.0270 | 0.0126 | [0.0054, 0.0123] |
| Content-based (TF-IDF profile) | 0.0051 | 0.0124 | 0.0069 | [0.0029, 0.0076] |
| Hybrid (recovered SVD + content + prior) | 0.0051 | 0.0129 | 0.0070 | [0.0029, 0.0079] |
| Hybrid (NumPy MF + content + prior) | 0.0051 | 0.0129 | 0.0070 | [0.0029, 0.0079] |

**Ranking, protocol B (re-rank each user's own held-out items), K=3** - random baseline = share of relevant items

| Model | P@3 | R@3 | F1@3 |
|---|---|---|---|
| Baseline: random | 0.4354 | 0.4980 | 0.4352 |
| Baseline: most-rated (popularity) | 0.4256 | 0.4730 | 0.4186 |
| Baseline: public rating | 0.4391 | 0.5071 | 0.4386 |
| Collaborative: Surprise SVD (recovered) | 0.4207 | 0.4824 | 0.4211 |
| Collaborative: NumPy MF | 0.4305 | 0.5080 | 0.4351 |
| Content-based (TF-IDF profile) | 0.4440 | 0.5132 | 0.4435 |
| Hybrid (recovered SVD + content + prior) | 0.4342 | 0.5071 | 0.4351 |
| Hybrid (NumPy MF + content + prior) | 0.4330 | 0.5034 | 0.4333 |

**Limited-history simulation** (each user keeps only 3 training ratings and is treated as a new user), protocol A, K=10

| Model | P@10 | R@10 | F1@10 | P@10 95% CI |
|---|---|---|---|---|
| Baseline: public rating | 0.0061 | 0.0247 | 0.0091 | [0.0032, 0.0090] |
| Content-based (3 ratings) | 0.0061 | 0.0204 | 0.0089 | [0.0032, 0.0094] |
| Hybrid (3 ratings, fold-in CF + content + prior) | 0.0058 | 0.0190 | 0.0083 | [0.0032, 0.0090] |

### How to read these results (important)
1. **A constant global-mean predictor (RMSE 1.3590) is better than every learned model, including the original SVD (1.3748).** The dataset's ratings carry almost no personal or item signal: the public `Rating` column has about zero correlation (-0.03) with users' ratings, the distribution is nearly uniform, and an average user rated places in about five different cities. This is a property of the data, not a coding error, and it means collaborative filtering has little to learn here.
2. In protocol A the confidence intervals of all models overlap with the random baseline; in protocol B every model is within noise of random (about 0.43-0.44). **No model can be called reliably better than random on this dataset.** Differences such as NumPy MF 0.0087 vs content-based 0.0051 are not statistically meaningful.
3. The hybrid is therefore justified by its **design properties** (works for new users, honours interests, city, price, explanations), not by an accuracy gain on this dataset. It was not "tuned until it won": its parameters come from a validation split, and validation F1 differences between settings were also within noise (0.008-0.012).
4. To demonstrate real gains you would need a dataset with genuine preference structure (real user histories).

## Installation
Python 3.9+ (developed on 3.12).
```
python -m venv venv
venv\Scripts\activate        # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```
`requirements.txt` has no compiled-extension dependency beyond NumPy/pandas/scikit-learn. Surprise is optional (`requirements-optional.txt`) and is needed only to recover the original Surprise model on a compatible machine; the current notebook and application do not require it.

## Run
**Web interface**
```
python app.py
```
open http://127.0.0.1:5000. Choose a destination, dates, budget, interests and (optionally) a dataset user or a few ratings, then **Plan my trip**. Tabs: Itinerary, Recommendations (score breakdown), Budget & expenses.

**Command line**
```
python -m recsys.cli recommend --city Yogyakarta --interests culture,nature --user 5 --top 8
python -m recsys.cli plan --city Bandung --days 2 --budget 800000 --interests nature
python -m recsys.cli plan --city Lahore --days 2 --budget 60000 --interests history,food
```
**Retrain / re-evaluate** (optional; trained files are included)
```
python scripts/train_models.py      # tunes on a validation split, saves models/
python scripts/evaluate.py          # writes reports/*.csv and reports/evaluation_report.md
```
**Original CLI** (Pakistan only, unchanged): `python main.py`

## API configuration
No API keys are needed. Weather and geocoding use Open-Meteo, currency uses open.er-api.com (both free, public). Optional web-server variables are listed in `.env.example` (`TRIP_PLANNER_HOST`, `TRIP_PLANNER_PORT`, `TRIP_PLANNER_DEBUG`). Nothing secret is stored in the project.
If an API fails: weather -> the plan is produced and clearly marked *not weather-checked*; display currency -> amounts shown in the local currency only; budget conversion -> the request is rejected with a message asking you to enter the budget in the local currency (an exchange rate is never invented).

### Example (JSON API)
```
POST /api/plan
{"city": "Yogyakarta", "days": 3, "budget": "800000", "budget_currency": "IDR",
  "start_date": "2026-12-01", "interests": ["culture"], "travel_style": "balanced",
  "user_id": 5, "display_currency": "USD"}
```
Other endpoints: `GET /api/destinations`, `GET /api/users`, `GET /api/popular?city=...`, `POST /api/recommend`, `POST /api/expenses/summary`.

## Itinerary rules (`recsys/itinerary.py`)
- Total cost never exceeds the attraction budget; each day may spend at most *remaining budget / remaining days* (leftovers carry over).
- Stops per day follow the travel style (relaxed 1, balanced 2, packed 3) and a daily time limit (4 h / 7 h / 10 h) that includes travel; day starts 09:00.
- Outdoor places are never planned on a bad-weather day; each place is used once; nearby places are preferred (distance penalty).
- Travel time: straight-line distance x 1.3 at 25 km/h + 10 min when coordinates exist; otherwise a flat 30 min.
- Attractions longer than the day limit are never scheduled.

## Tests
```
python -m unittest discover
```
The suite contains 282 tests (no internet is needed; external API calls are mocked). Tests cover data loading, model evaluation, unknown users/items, cold start, fold-in, budget constraints, itinerary rules, invalid inputs, API-failure handling, stale-model detection and web endpoints. The front-end JavaScript was additionally exercised against the live server using jsdom (not part of the repository's test suite).

## Project structure
| Path | Purpose |
|---|---|
| `app.py`, `templates/`, `static/` | Flask web interface |
| `recsys/` | recommender, itinerary, service layer, CLI (see `recsys/__init__.py`) |
| `scripts/` | `recover_svd.py`, `train_models.py`, `evaluate.py` |
| `models/` | original `svd_model.pkl` (untouched) + `svd_recovered.npz`, `numpy_mf.npz`, `content_tfidf.joblib`, `hybrid_params.json` |
| `data/raw`, `data/processed` | Kaggle data and cleaned files (untouched) |
| `data/pakistan/activity_details.json` | descriptions and estimated durations for Pakistani activities |
| `reports/` | generated evaluation CSVs and report |
| `notebooks/` | data exploration, preprocessing, current model loading, example recommendations and saved evaluation results |
| `main.py`, `services.py`, `planner.py`, `scoring.py`, `validation.py`, `expenses.py`, `models.py`, `activities.json`, `test_*.py` | original application and its tests (`services.py` and `validation.py` only gained optional start-date support) |
| `tests/` | new tests |

(Note: `models.py` is the original constants module and `models/` holds model files; Python imports the module, so keep both names as they are.)

## Known limitations
- **The rating data is nearly signal-free** (see evaluation), so personalisation from ratings cannot be shown to beat simple baselines. Results should be presented honestly as such.
- Pakistani attractions have no ratings, so collaborative filtering does not apply to them; descriptions and visit durations for them are **project estimates**, and they have no coordinates.
- Indonesian visit durations were imputed (category median) for 232 of 437 attractions; indoor/outdoor is a heuristic; prices are dataset values, not live quotes.
- **Opening hours are not in either dataset**, so closed days/times are not checked (the planner supports an optional `closed_weekdays` field, unused by the shipped data).
- Weather is only available for dates within 16 days; later dates are planned without weather and labelled so.
- Travel times are straight-line estimates, not real routes; food and transport are budget reserves (25% / 10%), not itemised.
- Evaluation treats unrated places as not relevant (pessimistic) and uses a single seeded split.
- Tested only with the library versions listed in `requirements.txt` on Linux; the web UI was not opened in a real browser or on Windows by me. The Google Fonts link needs internet (system fonts are used otherwise).
- Expenses in the web UI are stored in the browser (localStorage) per plan.
- `content_tfidf.joblib` is tied to the scikit-learn version; if it mismatches or the catalog text changes, the app refits the content model and saves the replacement automatically.

---
## Original command-line application (kept, still works)

A Python command-line application that builds a personalised trip itinerary
from your interests, budget and travel style, using a live weather forecast
and live currency exchange rates.

#### Features
- **Travel style** changes the plan: *relaxed* = 1 activity per day, *balanced* = 2, *packed* = 3. The other parts of the day are shown as free time.
- **Weather-aware itinerary**: outdoor activities are never planned on rainy/foggy/extreme-temperature days.
- **Budget allocation**: food reserve (25%), transport reserve (10%) and an activity budget (the rest). The itinerary never costs more than the activity budget.
- **Adaptive replanning**: simulate a forecast change; outdoor activities are swapped for unused indoor ones that match your interests and fit the remaining budget. If nothing suitable exists, the activity is removed and the reason is shown.
- **Currency conversion**: your PKR budget is converted with a live exchange rate, shown with the rate's date. If the rate cannot be fetched, the app shows PKR only.
- **Expense tracker**: enter what you actually spend, by category (food, transportation, activities, accommodation, shopping, other). See total spent, remaining budget, and a clear warning if you go over. Estimates and actual expenses are always kept separate.
- **Input validation**: every answer is checked and you are asked again if it is invalid.

#### Requirements
- Python 3.9 or newer (developed and tested on Python 3.12)
- Internet connection (for weather, location and exchange rates)

#### Setup
```
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

#### Run
```
python main.py
```
You will be asked for: destination, number of days (1-16), total budget in PKR,
interests, travel style and the currency to convert into (blank = default).
After the plan is shown you can optionally simulate bad weather on one day, and
then enter your actual expenses from a small menu.

#### Run the tests
The tests need no internet connection (all API responses are mocked).
```
python -m unittest discover
```
(`python -m pytest` also works if you have pytest installed.)

#### Data sources
- **Weather & geocoding**: Open-Meteo (free, no API key)
- **Currency exchange**: open.er-api.com (free, no API key; rates update about once a day)
- **Activities**: local `activities.json` (3 cities x 10 activities)

#### How the main rules work
| Topic | Rule |
|-------|------|
| Budget | food 25% + transport 10% + activities = remaining 65%. Parts always add up to the total. |
| Slot budget | Each activity may cost at most *remaining activity budget / remaining slots*. Unspent money carries over to later slots. |
| Weather | "Bad" = rain >= 1 mm, fog/drizzle/rain/snow/thunder codes, max temp >= 40 C or <= 5 C. Unknown weather is never guessed. |
| Not enough activities / money | The slot is left as free time and a NOTE explains why. |
| Over budget | Remaining budget is shown as 0 and the amount over budget is shown separately. |
| API problems | Timeouts (10 s), connection errors, HTTP 429 (rate limit, waits `Retry-After`) and HTTP 5xx are retried up to 3 times, then a clear message is shown. Invalid or incomplete API data is rejected, never guessed. |
| Old exchange rate | A warning is shown if the rate is more than 48 hours old or its age is unknown. |

#### Project structure
| File | Purpose |
|------|---------|
| `main.py` | CLI: prompts, printing, expense menu |
| `services.py` | Weather, geocoding and currency API calls (only file that uses `requests`) |
| `planner.py` | Budget allocation, itinerary building, weather adaptation |
| `scoring.py` | Preference/weather/budget scoring |
| `validation.py` | Input validation and `activities.json` checks |
| `expenses.py` | Actual expense tracking (`ExpenseTracker`) |
| `models.py` | Shared constants and data-structure documentation |
| `activities.json` | Local activity dataset |
| `test_*.py`, `fake_responses.py` | Automated tests and their fake API responses |

#### Known limitations
- Activity costs in `activities.json` are rough estimates. Verify prices before booking.
- Each city has only 10 activities. A long or *packed* trip runs out of activities; the remaining slots are shown as free time with a note.
- Only Karachi, Lahore and Islamabad are available (the cities in `activities.json`).
- The location lookup uses the first match Open-Meteo returns for the city name; the country is shown in the plan header so you can check it.
- Weather forecasts cover at most 16 days.
- The weather change in "adaptive replanning" is a what-if simulation that you trigger. The app does not monitor the live forecast on its own.
- Expenses are kept only while the program runs (they are not saved to disk), are entered in PKR, and cannot be edited or deleted after entry.
- Exchange rates are indicative only. The app calls the rate service once per run and does not cache rates.
- No booking or payment handling.

