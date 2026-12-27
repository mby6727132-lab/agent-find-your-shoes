"""The agent with direct HTTP requests. The agent loop is written here by hand."""

import requests

from tools import (
    API_URL, CHAT_MODEL, CONNECTION_ERROR, EMPTY_ANSWER_ERROR, MAX_TOOL_ROUNDS,
    SYSTEM_PROMPT, TIMEOUT_SECONDS, AgentError, get_api_key, http_error_message,
    save_favorite, search_shoes, show_favorites,
)

TOOLS = {
    "search_shoes": search_shoes,
    "save_favorite": save_favorite,
    "show_favorites": show_favorites,
}


def text_field(description):
    return {"type": "STRING", "description": description}


# Without an SDK, we describe every tool to the model ourselves.
TOOL_DECLARATIONS = [
    {
        "name": "search_shoes",
        "description": "Search the web for shoes sold by online stores in Israel.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "shoe_type": text_field("The type of shoe, in Hebrew."),
                "gender": text_field("Who the shoes are for, in Hebrew: women or men."),
                "color": text_field("The color, in Hebrew. Empty string if it does not matter."),
                "size": text_field("The shoe size. Empty string if it does not matter."),
                "budget": text_field(
                    "The maximum price in shekels. Empty string if it does not matter."
                ),
            },
            "required": ["shoe_type", "gender", "color", "size", "budget"],
        },
    },
    {
        "name": "save_favorite",
        "description": "Save a shoe to the user's favorites.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "name": text_field("The shoe name or model."),
                "store": text_field("The store name."),
                "price": text_field(
                    "The price as it appeared in the search results. Empty string if unknown."
                ),
                "url": text_field(
                    "The link to the shoe, exactly as it appeared in the search results."
                ),
            },
            "required": ["name", "store", "price", "url"],
        },
    },
    {
        "name": "show_favorites",
        "description": "Show the shoes the user saved to favorites.",
    },
]


def call_gemini(contents):
    """Send the whole conversation and return the model's reply."""
    try:
        response = requests.post(
            API_URL.format(model=CHAT_MODEL),
            headers={"x-goog-api-key": get_api_key()},
            json={
                "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": contents,
                "tools": [{"functionDeclarations": TOOL_DECLARATIONS}],
            },
            timeout=TIMEOUT_SECONDS,
        )
    except requests.RequestException:
        raise AgentError(CONNECTION_ERROR)
    if not response.ok:
        raise AgentError(http_error_message(response.status_code))

    content = (response.json().get("candidates") or [{}])[0].get("content", {})
    if not content.get("parts"):
        raise AgentError(EMPTY_ANSWER_ERROR)
    return content


def run_tool(call):
    """Run one tool the model asked for and wrap the result for the model."""
    try:
        result = TOOLS[call["name"]](**call.get("args", {}))
    except Exception as error:
        # Let the model know the tool failed instead of crashing the chat.
        result = {"error": str(error)}
    reply = {"name": call["name"], "response": result}
    if "id" in call:
        reply["id"] = call["id"]
    return {"functionResponse": reply}


class ApiAgent:
    def __init__(self):
        # The API remembers nothing, so we keep the conversation ourselves.
        self.contents = []

    def send(self, text):
        """Return the answer and the list of tools used as (name, args)."""
        contents = self.contents + [{"role": "user", "parts": [{"text": text}]}]
        used_tools = []

        # The agent loop: ask the model, run the tools it wants, ask again.
        for _ in range(MAX_TOOL_ROUNDS):
            content = call_gemini(contents)
            # The reply goes back unchanged because it holds the model's thought signatures.
            contents.append(content)
            calls = [part["functionCall"] for part in content["parts"] if "functionCall" in part]

            if not calls:
                answer = "".join(
                    part.get("text", "") for part in content["parts"] if not part.get("thought")
                )
                if not answer:
                    raise AgentError(EMPTY_ANSWER_ERROR)
                # Saved only on success, so a failed turn does not break the conversation.
                self.contents = contents
                return answer, used_tools

            used_tools += [(call["name"], call.get("args", {})) for call in calls]
            contents.append({"role": "user", "parts": [run_tool(call) for call in calls]})

        raise AgentError(EMPTY_ANSWER_ERROR)
