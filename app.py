import uuid
from agent_core import agent, checkpointer, extract_text
import streamlit as st

st.set_page_config(page_title="AI Search & Weather Agent", page_icon="🤖")
st.title("🤖 AI Search & Weather Assistant")

# توليد معرف جلسة فريد لكل مستخدم يفتح التطبيق
if "thread_id" not in st.session_state:
  st.session_state.thread_id = f"user-{uuid.uuid4().hex[:8]}"

with st.sidebar:
  st.subheader("🧠 إدارة الجلسة والذاكرة")
  st.caption(f"رقم الجلسة: `{st.session_state.thread_id}`")
  if st.button("🔄 محادثة جديدة"):
    st.session_state.thread_id = f"user-{uuid.uuid4().hex[:8]}"
    st.session_state.messages = []
    st.rerun()

config = {
    "configurable": {"thread_id": st.session_state.thread_id},
    "metadata": {
        "source": "streamlit_cloud",
        "thread_id": st.session_state.thread_id,
    },
    "tags": ["production", "streamlit"],
}

if "messages" not in st.session_state:
  st.session_state.messages = []
  saved_state = agent.get_state(config)
  saved_msgs = (
      saved_state.values.get("messages", []) if saved_state.values else []
  )
  for m in saved_msgs:
    msg_type = getattr(m, "type", None)
    if msg_type == "human":
      st.session_state.messages.append(
          {"role": "user", "content": extract_text(m.content)}
      )
    elif msg_type == "ai" and not getattr(m, "tool_calls", None):
      txt = extract_text(m.content).strip()
      if txt:
        st.session_state.messages.append({"role": "assistant", "content": txt})

for msg in st.session_state.messages:
  with st.chat_message(msg["role"]):
    st.markdown(msg["content"])

if prompt := st.chat_input("اسأل عن الطقس أو أي معلومة..."):
  st.session_state.messages.append({"role": "user", "content": prompt})
  with st.chat_message("user"):
    st.markdown(prompt)

  with st.chat_message("assistant"):
    with st.spinner("جاري البحث والتفكير..."):
      res = agent.invoke(
          {"messages": [{"role": "user", "content": prompt}]},
          config=config,
      )
      answer = extract_text(res["messages"][-1].content)
      st.markdown(answer)

      called_tools = []
      for m in res["messages"]:
        for tc in getattr(m, "tool_calls", None) or []:
          called_tools.append(f"{tc['name']}({tc['args']})")
      if called_tools:
        with st.expander("🔍 تفاصيل استدعاء الأدوات"):
          st.write(called_tools)

  st.session_state.messages.append({"role": "assistant", "content": answer})