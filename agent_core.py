import os
import sqlite3
from dotenv import load_dotenv
import requests

# 1. تحميل متغيرات البيئة وتفعيل LangSmith قبل أي استيراد لـ LangChain
load_dotenv(override=True)

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from langgraph.checkpoint.sqlite import SqliteSaver

WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")


# 2. تعريف الأدوات
@tool
def get_weather_data(city: str) -> str:
  """Fetch current weather information for a specific city or governorate.
    Include the country name if ambiguous (e.g., 'Zagazig, Egypt' or 'Sharqia, Egypt').
    """
  if not WEATHERSTACK_API_KEY:
    return "WEATHERSTACK_API_KEY is missing in .env"

  url = "https://api.weatherstack.com/current"
  params = {
      "access_key": WEATHERSTACK_API_KEY,
      "query": city,
      "units": "m",
  }

  try:
    response = requests.get(url, params=params, timeout=15)
    data = response.json()
  except Exception as e:
    return f"Weather request failed for '{city}': {e}"

  if "current" not in data or "location" not in data:
    error_info = data.get("error", {}).get(
        "info", "Could not fetch weather data"
    )
    return f"Could not fetch weather data for '{city}': {error_info}"

  loc = data["location"]
  cur = data["current"]

  return (
      f"Matched Location: {loc.get('name')}, {loc.get('region')},"
      f" {loc.get('country')}\n"
      f"Temperature (°C): {cur.get('temperature')}°C\n"
      f"Weather Condition: {', '.join(cur.get('weather_descriptions', []))}\n"
      f"Humidity (%): {cur.get('humidity')}%"
  )


search_tool = TavilySearch(max_results=3)

# 3. إعداد الذاكرة الدائمة في SQLite
conn = sqlite3.connect("chat_memory.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)

# 4. تعريف الموديل والـ Agent مع الـ checkpointer
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
)

system_prompt = (
    "You are a precise AI assistant with conversation memory. Use tools for"
    " live data and never guess numbers.\n"
    "Rules:\n"
    "1. Use previous messages in the conversation to understand follow-ups"
    " and pronouns.\n"
    "2. When querying weather for a governorate or ambiguous place name,"
    " include the country (and prefer the main city if needed, e.g.,"
    " 'Zagazig, Egypt' for Sharqia).\n"
    "3. Report ONLY the exact temperature and humidity values returned by"
    " the tool. Never swap temperature with humidity.\n"
    "4. Check 'Matched Location' in the tool output; if it does not match"
    " what the user asked for, mention it clearly."
)

agent = create_agent(
    model=llm,
    tools=[get_weather_data, search_tool],
    system_prompt=system_prompt,
    checkpointer=checkpointer,
)


# 5. دالة مساعدة لاستخراج النص النظيف من رد الموديل
def extract_text(content) -> str:
  if isinstance(content, list):
    return "".join(
        part.get("text", "") if isinstance(part, dict) else str(part)
        for part in content
    )
  return str(content)