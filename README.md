# BiteBalance Buddy

A small dietary assistant for university students. It chats about what you ate, can read a photo of
your meal, collects four structured fields (dish, serving size, cooking style, condiments) and then
estimates the nutrition of that meal.

Two front ends share the same idea:

- **`main_web.py`** – a WeChat-desktop-style web app with photo upload, a live record sidebar and a
  meal history. This is the main one.
- **`main_cli.py`** – a plain terminal chat, useful for quick testing.

The model is called through the **Volcengine Ark** OpenAI-compatible endpoint.

## Features

- Multi-turn, single-question-at-a-time dialogue driven by an explicit state machine
- Photo input: the model identifies the dish, then continues asking about serving size, cooking style
  and condiments
- Nutrition estimate from a built-in food table (kcal / protein / fat / carbs), adjusted for cooking
  style and added condiments
- Everything collected is shown in the sidebar; each finished conversation is logged to a meal
  history (stored in `localStorage`)
- No web framework: the HTTP server is Python's standard `http.server`, so the only dependency is
  `openai`

## Project layout

| File | Purpose |
| --- | --- |
| `main_web.py` | Web server + single-page UI (HTML/CSS/JS embedded) |
| `main_cli.py` | Terminal version of the same agent |
| `nutrition.py` | Food table and nutrition calculation (also runnable on its own) |
| `main.py` | Early FastAPI prototype, kept for reference only |
| `requirements.txt` | The single third-party dependency |

## Requirements

- Python 3.9 or newer (developed on 3.9 and 3.13)
- `openai` (see `requirements.txt`)

## Setup

```powershell
git clone <your-repo-url>
cd ISA_finalproject
python -m pip install -r requirements.txt
```

Then provide your Ark API key through an environment variable. **Do not put it in the source code.**

```powershell
# Windows PowerShell (current session)
$env:ARK_API_KEY = "ark-xxxxxxxx"

# Windows (persist for your user, reopen the terminal afterwards)
setx ARK_API_KEY "ark-xxxxxxxx"

# macOS / Linux
export ARK_API_KEY="ark-xxxxxxxx"
```

Optional variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `ARK_API_KEY` | – | required, your Ark key |
| `ARK_MODEL` | `ep-m-20261106154325-tnt9n` | model name or inference endpoint id |
| `ARK_BASE_URL` | `https://ark.cn-beijing.volces.com/api/v3` | API base URL |

> `ep-...` is an **inference endpoint id**, not a model name. Create one in the Ark console under
> "Online inference → Endpoints", then copy it into `ARK_MODEL`.

## Run

Web edition:

```powershell
python main_web.py              # opens http://127.0.0.1:8000
python main_web.py --port 8001  # if 8000 is busy
python main_web.py --no-browser
```

Command line edition:

```powershell
python main_cli.py --check      # verify key + endpoint
python main_cli.py --demo       # scripted self test
python main_cli.py              # interactive chat
```

Nutrition module on its own (no network, no model call):

```powershell
python nutrition.py
```

## How it works

1. `SYSTEM_PROMPT` describes the role, the guardrails and a strict JSON output format.
2. On every turn the agent sends the current state to the model as an extra system message, so the
   model always knows which field is still missing.
3. The reply is parsed as JSON; only the four whitelisted fields are written back to the state.
4. Once all four fields are filled, `/api/nutrition` looks the dish up in `nutrition.py`, applies
   cooking-style and condiment adjustments, and asks the model for a one-line comment. The numbers
   always come from the table; the model only writes the wording.
5. Images are resized to 1024 px in the browser, sent as a base64 data URL and forwarded to the model
   as an `image_url` content part.

## Notes and limitations

- The nutrition numbers are approximate, based on common entries of the China Food Composition
  Table. Home cooking varies by roughly ±20%, so treat them as demo-grade, not clinical data.
- The food table covers about 37 common dishes; anything else falls back to a generic estimate and is
  marked as such.
- Sessions live in memory: restarting the server clears them. The meal history lives in the browser.
- No API key, token or password is stored in this repository.

## Licence

Course project. Add a licence here if you plan to publish it widely.
