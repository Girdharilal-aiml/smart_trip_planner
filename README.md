# AI-Based Smart Trip Planner

A Python command-line application that builds a personalised trip itinerary
from your interests, budget and travel style, using a live weather forecast
and live currency exchange rates.

## Features
- **Travel style** changes the plan: *relaxed* = 1 activity per day, *balanced* = 2, *packed* = 3. The other parts of the day are shown as free time.
- **Weather-aware itinerary**: outdoor activities are never planned on rainy/foggy/extreme-temperature days.
- **Budget allocation**: food reserve (25%), transport reserve (10%) and an activity budget (the rest). The itinerary never costs more than the activity budget.
- **Adaptive replanning**: simulate a forecast change; outdoor activities are swapped for unused indoor ones that match your interests and fit the remaining budget. If nothing suitable exists, the activity is removed and the reason is shown.
- **Currency conversion**: your PKR budget is converted with a live exchange rate, shown with the rate's date. If the rate cannot be fetched, the app shows PKR only.
- **Expense tracker**: enter what you actually spend, by category (food, transportation, activities, accommodation, shopping, other). See total spent, remaining budget, and a clear warning if you go over. Estimates and actual expenses are always kept separate.
- **Input validation**: every answer is checked and you are asked again if it is invalid.

## Requirements
- Python 3.9 or newer (developed and tested on Python 3.12)
- Internet connection (for weather, location and exchange rates)

## Setup
```
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

## Run
```
python main.py
```
You will be asked for: destination, number of days (1-16), total budget in PKR,
interests, travel style and the currency to convert into (blank = default).
After the plan is shown you can optionally simulate bad weather on one day, and
then enter your actual expenses from a small menu.

## Run the tests
The tests need no internet connection (all API responses are mocked).
```
python -m unittest discover
```
(`python -m pytest` also works if you have pytest installed.)

## Data sources
- **Weather & geocoding**: Open-Meteo (free, no API key)
- **Currency exchange**: open.er-api.com (free, no API key; rates update about once a day)
- **Activities**: local `activities.json` (3 cities x 10 activities)

## How the main rules work
| Topic | Rule |
|-------|------|
| Budget | food 25% + transport 10% + activities = remaining 65%. Parts always add up to the total. |
| Slot budget | Each activity may cost at most *remaining activity budget / remaining slots*. Unspent money carries over to later slots. |
| Weather | "Bad" = rain >= 1 mm, fog/drizzle/rain/snow/thunder codes, max temp >= 40 C or <= 5 C. Unknown weather is never guessed. |
| Not enough activities / money | The slot is left as free time and a NOTE explains why. |
| Over budget | Remaining budget is shown as 0 and the amount over budget is shown separately. |
| API problems | Timeouts (10 s), connection errors, HTTP 429 (rate limit, waits `Retry-After`) and HTTP 5xx are retried up to 3 times, then a clear message is shown. Invalid or incomplete API data is rejected, never guessed. |
| Old exchange rate | A warning is shown if the rate is more than 48 hours old or its age is unknown. |

## Project structure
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

## Known limitations
- Activity costs in `activities.json` are rough estimates. Verify prices before booking.
- Each city has only 10 activities. A long or *packed* trip runs out of activities; the remaining slots are shown as free time with a note.
- Only Karachi, Lahore and Islamabad are available (the cities in `activities.json`).
- The location lookup uses the first match Open-Meteo returns for the city name; the country is shown in the plan header so you can check it.
- Weather forecasts cover at most 16 days.
- The weather change in "adaptive replanning" is a what-if simulation that you trigger. The app does not monitor the live forecast on its own.
- Expenses are kept only while the program runs (they are not saved to disk), are entered in PKR, and cannot be edited or deleted after entry.
- Exchange rates are indicative only. The app calls the rate service once per run and does not cache rates.
- No booking or payment handling.
