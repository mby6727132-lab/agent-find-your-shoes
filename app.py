"""The chat page. It only displays; the agent logic is in agent_api.py and agent_sdk.py."""

import streamlit as st

from agent_api import ApiAgent
from agent_sdk import SdkAgent
from tools import AgentError, full_links

AGENTS = {"API": ApiAgent, "SDK": SdkAgent}


def show_message(message):
    with st.chat_message(message["role"]):
        st.markdown(message["text"])
        if message["role"] == "assistant":
            tools = " | ".join(
                f"{name}({', '.join(f'{key}={value}' for key, value in args.items())})"
                for name, args in message["tools"]
            )
            st.caption(full_links(f"כלים שהופעלו: {tools or 'אין'}"))


st.set_page_config(page_title="מוצאת נעליים")
# Right-to-left page, with larger chat text. The tools line stays small.
st.markdown(
    """<style>
    .stApp, .stChatInput textarea {direction: rtl; text-align: right;}
    .stChatMessage p, .stChatMessage li, .stChatInput textarea {font-size: 1.25rem;}
    .stChatMessage [data-testid="stCaptionContainer"] p {font-size: 0.9rem;}
    </style>""",
    unsafe_allow_html=True,
)
st.title("הנעל שלך מחכה לך!")

version = st.radio("גרסה", list(AGENTS), horizontal=True)

# Switching the version starts a new conversation.
if st.session_state.get("version") != version:
    st.session_state.version = version
    st.session_state.messages = []
    st.session_state.agent = None

for message in st.session_state.messages:
    show_message(message)

if text := st.chat_input("איזו נעל לחפש? (סגנון, נשים או גברים, צבע, מידה, תקציב)"):
    user_message = {"role": "user", "text": text}
    st.session_state.messages.append(user_message)
    show_message(user_message)
    try:
        with st.spinner("רגע, בודק..."):
            if st.session_state.agent is None:
                st.session_state.agent = AGENTS[version]()
            answer, used_tools = st.session_state.agent.send(text)
    except AgentError as error:
        st.error(str(error))
    else:
        reply = {"role": "assistant", "text": full_links(answer), "tools": used_tools}
        st.session_state.messages.append(reply)
        show_message(reply)
