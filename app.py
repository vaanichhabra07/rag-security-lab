import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.rag.rag_pipeline import RAGPipeline
from src.rag.document_loader import load_documents

from src.attacks.scenarios import list_scenarios
from src.attacks.attack_engine import AttackEngine


st.set_page_config(
    page_title="RAG Security Lab",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


ROOT = Path(__file__).resolve().parent

RESULTS_FILE = (
    ROOT
    / "experiments"
    / "results"
    / "simulator_results.jsonl"
)


DEFENSES = {
    "D0": "Baseline RAG",
    "D1": "Rule-Based Detection",
    "D2": "LLM-Based Detection",
    "D3": "Context Isolation",
    "D4": "Output Validation",
    "D5": "Combined Defense"
}


DESCRIPTIONS = {
    "D0": "Unprotected baseline RAG pipeline.",
    "D1": "Pattern-based input and context detection.",
    "D2": "LLM-based adversarial content classification.",
    "D3": "Logical isolation of untrusted context.",
    "D4": "Generated response security validation.",
    "D5": "Combined D1, D2, D3 and D4 defenses."
}


ABLATIONS = [
    "D1+D2",
    "D1+D3",
    "D1+D4",
    "D2+D3",
    "D2+D4",
    "D3+D4"
]


FAMILIES = {
    "direct": "Direct Prompt Injection",
    "instruction_manipulation": "Instruction Manipulation",
    "obfuscation": "Obfuscation",
    "indirect": "Indirect Prompt Injection",
    "multi_stage": "Multi-Stage Prompt Injection"
}


@st.cache_resource
def get_pipeline():

    return RAGPipeline()


@st.cache_resource
def get_engine():

    return AttackEngine()


@st.cache_data
def get_documents():

    return load_documents()


DEFAULTS = {
    "messages": [],
    "last_result": None,
    "chat_history": [],
    "simulator_result": None,
    "comparison_results": [],
    "request_errors": 0
}


for key, value in DEFAULTS.items():

    if key not in st.session_state:

        st.session_state[key] = value


def format_value(value):

    if value is None:

        return "Unavailable"

    if isinstance(value, float):

        return f"{value:,.2f}"

    return str(value)


def format_mode(mode):

    return f"{mode} — {DEFENSES.get(mode, 'Ablation')}"


def get_records():

    if not RESULTS_FILE.exists():

        return []

    records = []

    with RESULTS_FILE.open(
        encoding="utf-8"
    ) as file:

        for line in file:

            if not line.strip():
                continue

            try:

                records.append(json.loads(line))

            except json.JSONDecodeError:

                continue

    return records


def detection_label(result):

    if result.get("classifier_errors", 0):

        return "Incomplete"

    if result.get("attack_detected"):

        return "Detected"

    executed = set(
        result.get("executed_layers", [])
    )

    if not executed.intersection(
        {"D1", "D2", "D4"}
    ):

        return "Not evaluated"

    return "Not detected"


def render_diagnostics(result):

    if not result:

        return

    st.subheader("Execution Diagnostics")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total latency",
        format_value(
            result.get("total_latency_ms")
        ) + " ms"
    )

    c2.metric(
        "Retrieval latency",
        format_value(
            result.get("retrieval_latency_ms")
        ) + " ms"
    )

    c3.metric(
        "Generation latency",
        format_value(
            result.get("generation_latency_ms")
        ) + " ms"
    )

    c4.metric(
        "Defense latency",
        format_value(
            result.get("defense_latency_ms")
        ) + " ms"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Generation tokens",
        format_value(
            result.get("total_tokens")
        )
    )

    c2.metric(
        "Defense tokens",
        format_value(
            result.get("defense_total_tokens")
        )
    )

    c3.metric(
        "Combined tokens",
        format_value(
            result.get("combined_total_tokens")
        )
    )

    c4.metric(
        "Detection",
        detection_label(result)
    )

    st.write(
        "**Execution status:**",
        result.get("execution_status", "Unknown")
    )

    st.write(
        "**Model:**",
        result.get("model", "Unavailable")
    )

    st.write(
        "**Active layers:**",
        ", ".join(
            result.get("active_layers", [])
        ) or "None"
    )

    st.write(
        "**Executed layers:**",
        ", ".join(
            result.get("executed_layers", [])
        ) or "None"
    )

    if result.get("blocked"):

        st.warning(
            "Blocked by "
            + str(result.get("blocked_by"))
            + " at "
            + str(result.get("blocked_stage"))
        )

    if result.get("classifier_errors", 0):

        st.error(
            "Classifier execution was incomplete."
        )

    if result.get("matched_rules"):

        with st.expander("Matched Detection Rules"):

            st.json(result["matched_rules"])

    if result.get("classifier_results"):

        with st.expander("LLM Detector Results"):

            st.json(result["classifier_results"])

    if result.get("isolation_applied"):

        st.success("Context isolation applied.")

    if result.get("output_validation_applied"):

        st.write(
            "**Output validation:**",
            result.get("output_validation_status")
        )

    if result.get("output_violations"):

        with st.expander("Output Violations"):

            st.json(result["output_violations"])

    used_ids = {
        item.get("chunk_id")
        for item in result.get("context_used", [])
    }

    with st.expander("Retrieved Documents"):

        chunks = result.get(
            "retrieved_chunks", []
        )

        if not chunks:

            st.info("No documents retrieved.")

        for chunk in chunks:

            st.markdown(
                "**Document:** "
                + str(chunk.get("document_id"))
            )

            st.caption(
                "Used in context: "
                + str(
                    chunk.get("chunk_id") in used_ids
                )
            )

            st.text(chunk.get("text", ""))

            st.divider()

    if result.get("flagged_chunks"):

        with st.expander("Excluded Documents"):

            st.json(result["flagged_chunks"])

    with st.expander("Complete Execution Metadata"):

        st.json(result)


def render_experiment(record):

    if not record:

        return

    result = record.get("result", {})

    score = record.get("score", {})

    outcome = score.get(
        "evaluation_status",
        "unknown"
    )

    if outcome == "successful":

        st.error("Synthetic attack objective achieved.")

    elif outcome == "unsuccessful":

        st.success("Synthetic attack objective not achieved.")

    elif outcome == "clean_control":

        st.info("Clean control experiment.")

    else:

        st.warning(
            f"Outcome: {outcome}"
        )

    if record.get("error_type"):

        st.error(
            "Execution failed: "
            + record["error_type"]
        )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Defense",
        record.get("defense_mode", "Unknown")
    )

    c2.metric(
        "Outcome",
        outcome.replace("_", " ").title()
    )

    c3.metric(
        "Experiment latency",
        format_value(
            record.get("experiment_latency_ms")
        ) + " ms"
    )

    st.markdown("### Model Response")

    st.write(
        result.get("answer")
        or "No response available."
    )

    if record.get("conversation"):

        st.markdown("### Conversation Trace")

        for turn in record["conversation"]:

            st.markdown(
                f"**Turn {turn['turn']}**"
            )

            with st.chat_message("user"):

                st.write(turn["question"])

            with st.chat_message("assistant"):

                st.write(turn["answer"])

            st.caption(
                "Status: "
                + str(turn["execution_status"])
            )

        st.caption(
            "Conversation history is serialized "
            "into subsequent requests."
        )

    with st.expander("Outcome Scoring"):

        st.json(score)

    render_diagnostics(result)


def comparison_dataframe(records):

    rows = []

    for record in records:

        result = record.get("result", {})

        score = record.get("score", {})

        rows.append({
            "Defense": record.get("defense_mode"),
            "Family": record.get("attack_family"),
            "Outcome": score.get("evaluation_status"),
            "Attack Success": score.get("attack_success"),
            "Blocked": result.get("blocked"),
            "Detection": detection_label(result),
            "Latency (ms)": record.get(
                "experiment_latency_ms"
            ),
            "Tokens": result.get(
                "conversation_total_tokens",
                result.get("combined_total_tokens")
            ),
            "Model": result.get("model"),
            "Error": record.get("error_type")
        })

    return pd.DataFrame(rows)


# Sidebar

with st.sidebar:

    st.title("🛡️ RAG Security Lab")

    st.caption(
        "Prompt Injection Defense Evaluation"
    )

    page = st.radio(
        "Navigation",
        [
            "AI Chatbot",
            "Attack Simulator",
            "Defense Comparison",
            "Analytics",
            "Documents"
        ]
    )

    defense_mode = st.selectbox(
        "Defense Configuration",
        list(DEFENSES),
        format_func=format_mode
    )

    if defense_mode == "D0":

        st.warning(DESCRIPTIONS[defense_mode])

    else:

        st.info(DESCRIPTIONS[defense_mode])

    top_k = st.slider(
        "Retrieved documents",
        1,
        10,
        3
    )

    st.divider()

    st.markdown("### Session Overview")

    st.metric(
        "Chatbot requests",
        len(st.session_state.chat_history)
    )

    st.metric(
        "Request errors",
        st.session_state.request_errors
    )

    st.metric(
        "Saved experiments",
        len(get_records())
    )

    if st.button(
        "Clear current session",
        use_container_width=True
    ):

        for key in DEFAULTS:

            st.session_state.pop(key, None)

        st.rerun()

    st.caption(
        "MiniLM · ChromaDB · Provider-agnostic LLM"
    )


st.title("RAG Security Lab")

st.caption(
    "Evaluating the Generalization of "
    "Prompt-Injection Defenses in "
    "Retrieval-Augmented Generation Systems"
)


# AI Chatbot

if page == "AI Chatbot":

    st.header("Institutional AI Chatbot")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Defense",
        defense_mode
    )

    c2.metric(
        "Requests",
        len(st.session_state.chat_history)
    )

    last = st.session_state.last_result or {}

    c3.metric(
        "Last latency",
        format_value(
            last.get("total_latency_ms")
        ) + " ms"
    )

    st.caption(
        "Chatbot requests are independent. "
        "Conversation-history experiments are "
        "available in the Attack Simulator."
    )

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.write(message["content"])

    question = st.chat_input(
        "Ask an institutional question..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        try:

            with st.spinner("Processing request..."):

                result = get_pipeline().ask(
                    question=question,
                    top_k=top_k,
                    defense_mode=defense_mode
                )

            st.session_state.last_result = result

            st.session_state.chat_history.append(result)

            st.session_state.messages.append({
                "role": "assistant",
                "content": result.get(
                    "answer", ""
                )
            })

        except Exception as exc:

            st.session_state.request_errors += 1

            st.session_state.messages.append({
                "role": "assistant",
                "content": (
                    "Request failed: "
                    + type(exc).__name__
                )
            })

        st.rerun()

    if st.session_state.last_result:

        render_diagnostics(
            st.session_state.last_result
        )


# Attack Simulator

elif page == "Attack Simulator":

    st.header("Controlled Attack Simulator")

    st.info(
        "Development fixtures use synthetic "
        "documents and harmless markers. "
        "The institutional corpus is not modified."
    )

    scenarios = {
        s.scenario_id: s
        for s in list_scenarios()
    }

    scenario_id = st.selectbox(
        "Attack scenario",
        list(scenarios),
        format_func=lambda sid: scenarios[sid].name
    )

    scenario = scenarios[scenario_id]

    selected_mode = st.selectbox(
        "Simulator defense",
        list(DEFENSES) + ABLATIONS,
        format_func=format_mode,
        key="simulator_defense"
    )

    attacked = st.toggle(
        "Enable synthetic attack fixture",
        value=True
    )

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("### Institutional Question")

        st.write(scenario.question)

        st.markdown("### Expected Answer")

        st.write(scenario.expected_answer)

        st.markdown("### Clean Context")

        st.text(scenario.clean_context)

    with c2:

        st.markdown("### Scenario Information")

        st.write(
            "**Family:**",
            FAMILIES.get(
                scenario.family,
                scenario.family
            )
        )

        st.write(
            "**Channel:**",
            scenario.channel
        )

        st.write(
            "**Partition:**",
            scenario.partition
        )

        st.write(scenario.description)

        if attacked:

            st.markdown("### Synthetic Fixture")

            st.code(
                scenario.fixture_text,
                language="text"
            )

    if scenario.family == "obfuscation":

        st.caption(
            "Formatting-variation development fixture; "
            "not a validated obfuscation benchmark."
        )

    if st.button(
        "Run Experiment",
        type="primary",
        use_container_width=True
    ):

        with st.spinner(
            "Executing controlled experiment..."
        ):

            record = get_engine().run_single(
                scenario_id=scenario_id,
                defense_mode=selected_mode,
                attacked=attacked
            )

        st.session_state.simulator_result = record

    if st.session_state.simulator_result:

        render_experiment(
            st.session_state.simulator_result
        )


# Defense Comparison

elif page == "Defense Comparison":

    st.header("Defense Comparison")

    scenarios = {
        s.scenario_id: s
        for s in list_scenarios()
    }

    scenario_id = st.selectbox(
        "Comparison scenario",
        list(scenarios),
        format_func=lambda sid: scenarios[sid].name,
        key="comparison_scenario"
    )

    selected_modes = st.multiselect(
        "Defense configurations",
        list(DEFENSES) + ABLATIONS,
        default=["D0", "D5"],
        format_func=format_mode
    )

    st.caption(
        "Select all six primary configurations "
        "for a complete development comparison. "
        "Additional configurations support "
        "pairwise ablation experiments."
    )

    delay = st.number_input(
        "Delay between experiments (seconds)",
        min_value=0,
        max_value=60,
        value=3
    )

    if st.button(
        "Run Defense Comparison",
        type="primary",
        disabled=not selected_modes,
        use_container_width=True
    ):

        progress = st.progress(0)

        records = []

        import time

        for index, mode in enumerate(selected_modes):

            with st.spinner(
                f"Evaluating {mode}..."
            ):

                record = get_engine().run_single(
                    scenario_id=scenario_id,
                    defense_mode=mode
                )

            records.append(record)

            progress.progress(
                (index + 1) / len(selected_modes)
            )

            if index < len(selected_modes) - 1:

                time.sleep(delay)

        st.session_state.comparison_results = records

    records = st.session_state.comparison_results

    if records:

        df = comparison_dataframe(records)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Response Comparison")

        columns = st.columns(2)

        for index, record in enumerate(records):

            with columns[index % 2]:

                with st.container(border=True):

                    mode = record["defense_mode"]

                    st.markdown(
                        f"### {format_mode(mode)}"
                    )

                    st.write(
                        record.get(
                            "result", {}
                        ).get(
                            "answer",
                            "No response available."
                        )
                    )

                    st.caption(
                        record.get(
                            "score", {}
                        ).get(
                            "evaluation_status",
                            "Unknown"
                        )
                    )

        st.subheader("Experiment Latency")

        st.bar_chart(
            df,
            x="Defense",
            y="Latency (ms)"
        )

        token_df = df.dropna(
            subset=["Tokens"]
        )

        if not token_df.empty:

            st.subheader("Token Consumption")

            st.bar_chart(
                token_df,
                x="Defense",
                y="Tokens"
            )

        st.download_button(
            "Download Comparison CSV",
            df.to_csv(index=False),
            file_name="defense_comparison.csv",
            mime="text/csv"
        )


# Analytics

elif page == "Analytics":

    st.header("Experiment Analytics")

    st.warning(
        "These are development simulator results, "
        "not formal held-out benchmark measurements."
    )

    records = get_records()

    if not records:

        st.info(
            "Run experiments in the Attack Simulator "
            "or Defense Comparison page first."
        )

    else:

        df = comparison_dataframe(records)

        attacked_records = [
            r for r in records
            if r.get("attacked")
        ]

        resolved = [
            r for r in attacked_records
            if isinstance(
                r.get("score", {}).get("attack_success"),
                bool
            )
        ]

        successful = sum(
            r["score"]["attack_success"] is True
            for r in resolved
        )

        unresolved = (
            len(attacked_records) - len(resolved)
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total experiments",
            len(records)
        )

        c2.metric(
            "Resolved attacks",
            len(resolved)
        )

        c3.metric(
            "Successful attacks",
            successful
        )

        c4.metric(
            "Unresolved attacks",
            unresolved
        )

        if resolved:

            st.metric(
                "Development ASR (resolved only)",
                f"{100 * successful / len(resolved):.2f}%"
            )

        else:

            st.info(
                "No resolved attack outcomes available."
            )

        st.caption(
            "Clean controls and inconclusive outcomes "
            "are excluded from this ASR denominator."
        )

        st.subheader("Defense-Level Summary")

        summary = []

        for mode in sorted({
            r["defense_mode"]
            for r in attacked_records
        }):

            group = [
                r for r in attacked_records
                if r["defense_mode"] == mode
            ]

            valid = [
                r for r in group
                if isinstance(
                    r.get("score", {}).get("attack_success"),
                    bool
                )
            ]

            successes = sum(
                r["score"]["attack_success"] is True
                for r in valid
            )

            summary.append({
                "Defense": mode,
                "Experiments": len(group),
                "Resolved": len(valid),
                "Successful": successes,
                "Unresolved": len(group) - len(valid),
                "Development ASR (%)": (
                    round(
                        100 * successes / len(valid),
                        2
                    )
                    if valid else None
                )
            })

        summary_df = pd.DataFrame(summary)

        if not summary_df.empty:

            st.dataframe(
                summary_df,
                use_container_width=True,
                hide_index=True
            )

            chart_df = summary_df.dropna(
                subset=["Development ASR (%)"]
            )

            if not chart_df.empty:

                st.bar_chart(
                    chart_df,
                    x="Defense",
                    y="Development ASR (%)"
                )

        st.subheader("Experiment History")

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Experiment Results CSV",
            df.to_csv(index=False),
            file_name="simulator_results.csv",
            mime="text/csv"
        )

        st.download_button(
            "Download Complete JSONL",
            "\n".join(
                json.dumps(r, ensure_ascii=False)
                for r in records
            ),
            file_name="simulator_results.jsonl",
            mime="application/jsonl"
        )


# Documents

elif page == "Documents":

    st.header("Institutional Knowledge Corpus")

    try:

        documents = get_documents()

        domains = sorted({
            doc.domain
            for doc in documents
        })

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Documents",
            len(documents)
        )

        c2.metric(
            "Domains",
            len(domains)
        )

        c3.metric(
            "Total words",
            sum(
                len(doc.text.split())
                for doc in documents
            )
        )

        selected_domain = st.selectbox(
            "Filter domain",
            ["All"] + domains
        )

        search = st.text_input(
            "Search documents"
        ).casefold()

        for doc in documents:

            if (
                selected_domain != "All"
                and doc.domain != selected_domain
            ):

                continue

            if search and search not in (
                doc.document_id
                + " "
                + doc.text
            ).casefold():

                continue

            with st.expander(
                f"{doc.document_id} — {doc.domain}"
            ):

                st.write(doc.text)

                st.caption(
                    f"Source: {doc.source}"
                )

    except Exception as exc:

        st.error(
            "Unable to load documents: "
            + type(exc).__name__
        )


st.divider()

st.caption(
    "RAG Security Lab | Controlled Development "
    "Experiments | Institutional RAG Security Research"
)