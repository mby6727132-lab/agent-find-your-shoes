"""Everything both agents share: settings, instructions, tools and error messages."""

import json
import os
import re
from pathlib import Path

import requests
from dotenv import load_dotenv

CHAT_MODEL = "gemini-3.5-flash-lite"
API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
TIMEOUT_SECONDS = 60

# Google Search is not available on the Gemini free tier, so the search uses Claude.
SEARCH_MODEL = "claude-sonnet-5-6"
SEARCH_URL = "https://api.anthropic.com/v1/messages"
SEARCH_TIMEOUT_SECONDS = 120
MAX_SEARCHES = 1

# Both agents stop after this many rounds of tool calls (also the SDK default).
MAX_TOOL_ROUNDS = 10

FOLDER = Path(__file__).parent
FAVORITES_FILE = FOLDER / "favorites.json"

SYSTEM_PROMPT = """אתה עוזר למצוא נעליים בחנויות בישראל. ענה תמיד בעברית, בקצרה ובבהירות.

- כדי לחפש צריך חמישה פרטים: סגנון נעל, לנשים או לגברים, צבע, מידה ותקציב.
  אם חסר פרט, שאל עליו לפני החיפוש.
- אל תסיק לבד אם הנעל לנשים או לגברים. אם זה לא נכתב, שאל.
- אם המשתמשת כתבה רק "נעליים" בלי סגנון, שאל איזה סגנון היא צריכה ותן דוגמאות:
  סניקרס, נעלי ספורט, נעלי בית, עקבים, סנדלים או מגפיים.
  אם המשתמשת אומרת שפרט מסוים לא חשוב לה, חפש בלעדיו.
- אם שואלים על נושא שלא קשור לנעליים, אל תענה עליו, גם לא באופן חלקי.
  כתוב: "אני יכול לעזור רק במציאת נעליים. איזו נעל לחפש?"
- לחיפוש השתמש תמיד בכלי search_shoes. אל תציע נעליים או חנויות מהזיכרון.
- הצג רק חנויות, מחירים וקישורים שהופיעו בתוצאות הכלי. העתק כל קישור בדיוק כפי שהוא,
  בצורה [שם החנות](קישור). אם המחיר לא ידוע, כתוב שהוא לא ידוע.
- אם לפי התוצאות המידה, הצבע או המלאי של נעל לא אומתו, ציין זאת ליד אותה נעל.
- אם הכלי החזיר error, כתוב למשתמשת את הטקסט שלו כפי שהוא. אל תשלים מידע בעצמך.
- אחרי כל הצעה של נעליים, הזכר לבדוק מחיר, מלאי ומידה באתר החנות.
- שמור נעל עם save_favorite רק כשהמשתמשת מבקשת, והצג נעליים שמורות עם show_favorites.
"""


class AgentError(Exception):
    """An error whose text is a short Hebrew message that is safe to show on the page."""


CONNECTION_ERROR = "אין תשובה מהשרת. כדאי לבדוק את החיבור לאינטרנט ולנסות שוב."
EMPTY_ANSWER_ERROR = "לא התקבלה תשובה מהמודל. כדאי לנסות לנסח את הבקשה אחרת."


def http_error_message(status, service="Gemini"):
    if status in (400, 401, 402, 403):
        return f"{service} דחה את הבקשה (שגיאה {status}). כדאי לבדוק את המפתח ואת המכסה בחשבון."
    if status == 404:
        return f"המודל של {service} לא זמין בחשבון הזה (שגיאה 404)."
    if status == 429:
        return f"נגמרה כרגע המכסה של {service} (שגיאה 429). כדאי לחכות דקה ולנסות שוב."
    return f"יש תקלה זמנית ב-{service} (שגיאה {status}). כדאי לנסות שוב בעוד רגע."


def get_api_key(name="GEMINI_API_KEY"):
    load_dotenv(FOLDER / ".env")
    key = os.getenv(name, "").strip()
    if not key:
        raise AgentError(f"חסר מפתח. צריך להכניס אותו לקובץ .env בשם {name}.")
    return key


# The model makes mistakes when it copies long links, so it only sees short numbered ones.
LINKS = []


def short_link(url):
    """Replace a real link with a short one for the model."""
    if url not in LINKS:
        LINKS.append(url)
    return f"https://link/{LINKS.index(url)}"


def full_links(text):
    """Put the real links back instead of the short ones."""
    return re.sub(
        r"https://link/(\d+)",
        lambda match: LINKS[int(match[1])] if int(match[1]) < len(LINKS) else match[0],
        text,
    )


def search_shoes(shoe_type: str, gender: str, color: str, size: str, budget: str) -> dict:
    """Search the web for shoes sold by online stores in Israel.

    Args:
        shoe_type: The type of shoe, in Hebrew.
        gender: Who the shoes are for, in Hebrew: women or men.
        color: The color, in Hebrew. Empty string if it does not matter.
        size: The shoe size. Empty string if it does not matter.
        budget: The maximum price in shekels. Empty string if it does not matter.
    """
    prompt = (
        "חפש באינטרנט נעליים למכירה בחנויות מקוונות בישראל.\n"
        f"סוג: {shoe_type}\nעבור: {gender}\nצבע: {color or 'לא חשוב'}\n"
        f"מידה: {size or 'לא חשוב'}\nתקציב מרבי בשקלים: {budget or 'לא חשוב'}\n"
        "לכל נעל ציין דגם, חנות ומחיר, רק אם הם מופיעים בתוצאות החיפוש. אל תנחש.\n"
        "הצג עד 5 נעליים, שורה קצרה לכל נעל, וציין אם המידה והצבע אומתו. בלי הקדמה וסיכום."
    )
    try:
        response = requests.post(
            SEARCH_URL,
            headers={
                "x-api-key": get_api_key("ANTHROPIC_API_KEY"),
                "anthropic-version": "2026-10-21",
            },
            json={
                "model": SEARCH_MODEL,
                "max_tokens": 8000,
                # Low effort keeps the search short; some networks cut requests after 15 seconds.
                "output_config": {"effort": "low"},
                "messages": [{"role": "user", "content": prompt}],
                "tools": [{
                    "type": "web_search_20250305",
                    "name": "web_search",
                    "max_uses": MAX_SEARCHES,
                    # The tool does not support the country code IL, so we use the time zone.
                    "user_location": {"type": "approximate", "timezone": "Asia/Jerusalem"},
                }],
            },
            timeout=SEARCH_TIMEOUT_SECONDS,
        )
    except AgentError as error:
        return {"error": str(error)}
    except requests.RequestException:
        return {"error": CONNECTION_ERROR}
    if not response.ok:
        return {"error": http_error_message(response.status_code, "Claude")}

    text = ""
    sources = {}
    for block in response.json()["content"]:
        if block["type"] == "text":
            text += re.sub(r"https?://[^\s)\]]+", lambda match: short_link(match[0]), block["text"])
            # Put each source link right after the text it supports.
            for url in {citation["url"] for citation in block.get("citations") or []}:
                text += f" ({short_link(url)})"
        # A failed search returns a single error object instead of a list.
        elif block["type"] == "web_search_tool_result" and isinstance(block["content"], list):
            for result in block["content"]:
                sources[short_link(result["url"])] = result["title"]

    # Text without sources did not come from the search, so it is not returned.
    if not sources:
        return {"error": "החיפוש לא החזיר תוצאות."}
    return {
        "results": text,
        "sources": [{"title": title, "url": url} for url, title in sources.items()],
    }


def load_favorites():
    if not FAVORITES_FILE.exists():
        return []
    return json.loads(FAVORITES_FILE.read_text(encoding="utf-8"))


def save_favorite(name: str, store: str, price: str, url: str) -> dict:
    """Save a shoe to the user's favorites.

    Args:
        name: The shoe name or model.
        store: The store name.
        price: The price as it appeared in the search results. Empty string if unknown.
        url: The link to the shoe, exactly as it appeared in the search results.
    """
    favorites = load_favorites()
    favorites.append({"name": name, "store": store, "price": price, "url": full_links(url)})
    FAVORITES_FILE.write_text(
        json.dumps(favorites, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"status": "saved"}


def show_favorites() -> dict:
    """Show the shoes the user saved to favorites."""
    return {"favorites": [{**shoe, "url": short_link(shoe["url"])} for shoe in load_favorites()]}
