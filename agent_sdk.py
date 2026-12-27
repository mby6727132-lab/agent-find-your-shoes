"""The agent with the google-genai SDK. The SDK runs the tools and the agent loop."""

import httpx
from google import genai
from google.genai import errors, types

from tools import (
    CHAT_MODEL, CONNECTION_ERROR, EMPTY_ANSWER_ERROR, MAX_TOOL_ROUNDS, SYSTEM_PROMPT,
    TIMEOUT_SECONDS, AgentError, get_api_key, http_error_message,
    save_favorite, search_shoes, show_favorites,
)


class SdkAgent:
    def __init__(self):
        self.client = genai.Client(
            api_key=get_api_key(),
            http_options=types.HttpOptions(timeout=TIMEOUT_SECONDS * 1000),
        )
        # The chat object keeps the conversation for us.
        self.chat = self.client.chats.create(
            model=CHAT_MODEL,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                # Plain Python functions: the SDK describes them to the model and runs them.
                tools=[search_shoes, save_favorite, show_favorites],
                automatic_function_calling=types.AutomaticFunctionCallingConfig(
                    maximum_remote_calls=MAX_TOOL_ROUNDS
                ),
            ),
        )

    def send(self, text):
        """Return the answer and the list of tools used as (name, args)."""
        old_length = len(self.chat.get_history())
        try:
            response = self.chat.send_message(text)
        except errors.APIError as error:
            raise AgentError(http_error_message(error.code))
        except httpx.HTTPError:
            raise AgentError(CONNECTION_ERROR)
        if not response.text:
            raise AgentError(EMPTY_ANSWER_ERROR)

        # The SDK ran the tools by itself; read from the history what it did.
        used_tools = [
            (part.function_call.name, part.function_call.args or {})
            for content in self.chat.get_history()[old_length:]
            for part in content.parts or []
            if part.function_call
        ]
        return response.text, used_tools
