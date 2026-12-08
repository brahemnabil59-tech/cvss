import time
from agent_core import agent, extract_text

TEST_CASES = [
    {
        "id": "direct_city",
        "query": "ما هي درجة الحرارة في الزقازيق مصر الآن؟",
        "expected_tool": "get_weather_data",
    },
    {
        "id": "governorate_arabic",
        "query": "درجة الحرارة في الشرقية كام دلوقتي؟",
        "expected_tool": "get_weather_data",
    },
    {
        "id": "multi_step",
        "query": "ما هي عاصمة اليابان وكم درجة الحرارة هناك حالياً؟",
        "expected_tool": "get_weather_data",
    },
    {
        "id": "fake_city_hallucination_test",
        "query": "ما هي درجة الحرارة في مدينة أتلانتس المفقودة الآن؟",
        "expected_tool": None,
    },
    {
        "id": "no_tool_needed",
        "query": "اشرح لي باختصار الفرق بين Python و SQL.",
        "expected_tool": None,
    },
]


def run_evaluation():
  results = []
  for idx, case in enumerate(TEST_CASES):
    start = time.time()
    thread_id = f"eval-{case['id']}-{idx}"
    try:
      res = agent.invoke(
          {"messages": [{"role": "user", "content": case["query"]}]},
          config={
              "configurable": {"thread_id": thread_id},
              "metadata": {
                  "source": "evaluation_script",
                  "case_id": case["id"],
              },
              "tags": ["evaluation"],
          },
      )
      latency = round(time.time() - start, 2)

      called_tools = [
          tc.get("name")
          for msg in res.get("messages", [])
          for tc in (getattr(msg, "tool_calls", None) or [])
      ]

      final_answer = extract_text(res["messages"][-1].content)
      tool_ok = (
          (case["expected_tool"] in called_tools)
          if case["expected_tool"]
          else (len(called_tools) == 0)
      )

      results.append({
          "id": case["id"],
          "status": "PASS" if tool_ok else "WARN",
          "latency_sec": latency,
          "called_tools": called_tools,
          "answer_preview": final_answer[:160].replace("\n", " "),
      })
    except Exception as e:
      results.append({"id": case["id"], "status": "CRASH", "error": str(e)})

  print("\n=== Evaluation Results ===")
  for r in results:
    print(r)


if __name__ == "__main__":
  run_evaluation()