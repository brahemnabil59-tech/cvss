import os
import uuid
import certifi
import requests
import streamlit as st
from dotenv import load_dotenv

from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

# ==========================================
# ENV
# ==========================================
os.environ["SSL_CERT_FILE"] = certifi.where()
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")
# TAVILY_API_KEY بيتقرا تلقائي من البيئة

MODELS = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.1-flash-lite"]
SYSTEM_PROMPT = (
    "You are a helpful travel & geography assistant. "
    "You have tools: get_country_info, get_weather, convert_currency, and tavily_search. "
    "Decide yourself which tools to call, and in what order, to answer the question. "
    "Always call tools with English names. "
    "If the question needs several facts (e.g. capital + weather + currency), "
    "call all the tools you need before answering. "
    "Reply in the same language as the user (Arabic or English). "
    "Be concise and well formatted."
)


# ==========================================
# TOOLS
# ==========================================
@tool
def get_country_info(country: str) -> str:
    """Get basic info about a country: capital, population, region, currencies, languages.
    Use the English country name, e.g. 'Egypt'."""
    try:
        base = "https://restcountries.com/v3.1/name/" + country
        fields = "name,capital,population,region,currencies,languages"
        r = requests.get(base, params={"fields": fields, "fullText": "true"}, timeout=15)
        if r.status_code != 200:
            r = requests.get(base, params={"fields": fields}, timeout=15)
        if r.status_code != 200:
            return f"No data found for country: {country}"

        d = r.json()[0]
        currencies = ", ".join(
            f"{code} ({c.get('name', '')})" for code, c in d.get("currencies", {}).items()
        )
        languages = ", ".join(d.get("languages", {}).values())
        return (
            f"Country: {d['name']['common']}\n"
            f"Capital: {', '.join(d.get('capital', ['N/A']))}\n"
            f"Region: {d.get('region', 'N/A')}\n"
            f"Population: {d.get('population', 'N/A'):,}\n"
            f"Currencies: {currencies}\n"
            f"Languages: {languages}"
        )
    except Exception as e:
        return f"Error getting country info: {e}"


@tool
def get_weather(city: str) -> str:
    """Get the current weather of a city. Use the English city name, e.g. 'Cairo'."""
    try:
        r = requests.get(
            "https://api.weatherstack.com/current",
            params={"access_key": WEATHERSTACK_API_KEY, "query": city},
            timeout=15,
        ).json()
        if "current" not in r:
            return f"Could not fetch weather for {city}"
        cur = r["current"]
        return (
            f"City: {city}\n"
            f"Temperature: {cur['temperature']}°C\n"
            f"Weather: {cur['weather_descriptions'][0]}\n"
            f"Humidity: {cur['humidity']}%"
        )
    except Exception as e:
        return f"Error getting weather: {e}"


@tool
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Convert an amount between two currencies using 3-letter codes, e.g. USD to EGP."""
    try:
        base = from_currency.upper()
        target = to_currency.upper()
        r = requests.get(f"https://open.er-api.com/v6/latest/{base}", timeout=15).json()
        rate = r.get("rates", {}).get(target)
        if rate is None:
            return f"Could not find the exchange rate {base} -> {target}"
        return f"{amount} {base} = {amount * rate:,.2f} {target} (rate: {rate})"
    except Exception as e:
        return f"Error converting currency: {e}"


# ==========================================
# AGENT (memory + tools)
# ==========================================
@st.cache_resource
def get_memory():
    return MemorySaver()


@st.cache_resource
def build_agent(model_name: str):
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        temperature=0,
        google_api_key=GOOGLE_API_KEY,
    )
    tools = [get_country_info, get_weather, convert_currency, TavilySearch(max_results=3)]
    return create_react_agent(
        llm,
        tools,
        prompt=SYSTEM_PROMPT,
        checkpointer=get_memory(),
    )


def to_text(content):
    if isinstance(content, list):
        return "".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
        )
    return content


TOOL_ICONS = {
    "get_country_info": "🏛️",
    "get_weather": "☁️",
    "convert_currency": "💱",
    "tavily_search": "🔎",
}


def run_agent(agent, question: str, thread_id: str, status):
    """Stream the agent, show each tool call live, and return (answer, steps)."""
    config = {"configurable": {"thread_id": thread_id}}
    inputs = {"messages": [("user", question)]}

    steps, answer = [], ""
    for update in agent.stream(inputs, config, stream_mode="updates"):
        for node, data in update.items():
            for msg in data.get("messages", []):
                if node == "agent":
                    calls = getattr(msg, "tool_calls", None)
                    if calls:
                        for c in calls:
                            icon = TOOL_ICONS.get(c["name"], "🔧")
                            line = f"{icon} **{c['name']}** `{c['args']}`"
                            steps.append(line)
                            status.markdown(line)
                    else:
                        answer = to_text(msg.content)
                elif node == "tools":
                    out = str(msg.content)
                    short = out if len(out) <= 250 else out[:250] + "..."
                    line = f"↳ {short}"
                    steps.append(line)
                    status.code(short, language=None)
    return answer, steps


# ==========================================
# UI
# ==========================================
st.set_page_config(page_title="Travel AI Agent", page_icon="🧭", layout="centered")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("⚙️ الإعدادات")
    model_name = st.selectbox("الموديل", MODELS)
    st.caption("لو ظهر خطأ 429 (الحصة خلصت) غيّر الموديل.")

    if st.button("🗑️ محادثة جديدة", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

    st.divider()
    st.subheader("💡 جرّب")
    examples = [
        "إيه عاصمة اليابان وطقسها دلوقتي؟",
        "Compare Egypt and Saudi Arabia: capital, population, currency",
        "حوّلي 500 دولار لجنيه مصري",
        "ما هي آخر أخبار الذكاء الاصطناعي؟",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state.pending = ex

    st.divider()
    st.markdown("**الأدوات المتاحة:**")
    st.markdown("🏛️ معلومات الدول\n\n☁️ الطقس\n\n💱 العملات\n\n🔎 بحث الويب")

st.title("🧭 Travel AI Agent")
st.caption("Agent بيقرر بنفسه يستخدم أنهي أداة، وبيفتكر المحادثة")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m.get("steps"):
            with st.expander(f"🛠️ خطوات الـ Agent ({len(m['steps'])})"):
                for s in m["steps"]:
                    st.markdown(s)
        st.markdown(m["content"])

prompt = st.chat_input("اسأل عن أي دولة، طقس، عملة، أو أخبار...")
if "pending" in st.session_state:
    prompt = st.session_state.pop("pending")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        agent = build_agent(model_name)
        try:
            with st.status("🤔 الـ Agent بيفكر...", expanded=True) as status:
                answer, steps = run_agent(
                    agent, prompt, st.session_state.thread_id, status
                )
                status.update(label=f"✅ خلص ({len(steps)} خطوة)", state="complete")
            st.markdown(answer)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "steps": steps}
            )
        except Exception as e:
            st.error(f"حصل خطأ: {e}")