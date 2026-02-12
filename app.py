# App.py

from __future__ import annotations

import json
import pandas as pd
import streamlit as st

import llm_agent


# --------------------------- App config ---------------------------
st.set_page_config(page_title="Network Assistant", page_icon="🛜", layout="wide")
st.title("🛜 LLM-based Network Assistant")


# Model selector (Ollama)
st.sidebar.header("Model")
model = st.sidebar.selectbox(
    "Choose an Ollama model",
    options=sorted(list(getattr(llm_agent, 'VALID_MODELS', {llm_agent.get_model()}))),
    index=sorted(list(getattr(llm_agent, 'VALID_MODELS', {llm_agent.get_model()}))).index(llm_agent.get_model()) if hasattr(llm_agent, 'get_model') else 0,
)
try:
    llm_agent.set_model(model)
except Exception as e:
    st.sidebar.error(str(e))

st.sidebar.caption("Tip: run `ollama pull <model>` if a model isn't installed.")


# --------------------------- Interactive panel ---------------------------
st.subheader("Ask a network question")
query = st.text_input("Enter your question")
go = st.button("Run")

if go and query.strip():
    # Reset per question to avoid cross-query contamination in demos
    llm_agent._reset_state()

    out = llm_agent.run(query)

    llm_json = out.get("llm_json") if isinstance(out, dict) else None
    if not isinstance(llm_json, dict):
        st.error("No JSON produced.")
        st.code(out.get("raw", ""))
    else:
        # Plot
        if out.get("fig") is not None:
            st.write("### Plot")
            st.pyplot(out["fig"], clear_figure=False)

        # Tables
        node_df = out.get("node_df")
        link_df = out.get("link_df")
        qot_df = out.get("qot_df")

        if isinstance(node_df, pd.DataFrame) and not node_df.empty:
            #st.write("### Table")
            st.dataframe(node_df, use_container_width=True)

        if isinstance(link_df, pd.DataFrame) and not link_df.empty:
            #st.write("### Table")
            st.dataframe(link_df, use_container_width=True)

        if isinstance(qot_df, pd.DataFrame) and not qot_df.empty:
            #st.write("### Table")
            st.dataframe(qot_df, use_container_width=True)

        # Raw JSON always visible
        st.write("#LLM JSON Output")
        st.code(json.dumps(llm_json, indent=2), language="json")
