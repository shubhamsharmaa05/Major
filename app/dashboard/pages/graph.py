"""Page 4: Interactive Knowledge Graph Explorer."""
from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components

from app.dashboard.api_client import api_get, api_post, render_sidebar_status
from app.dashboard.theme import inject_theme, kpi_card


def _build_pyvis_html(subgraph: dict, path_node_ids: set[str], path_edges: set[tuple[str, str]]) -> str:
    from pyvis.network import Network

    net = Network(height="560px", width="100%", bgcolor="#0b0f19", font_color="#e2e8f0", directed=False)
    net.barnes_hut(gravity=-3500, central_gravity=0.25, spring_length=120, spring_strength=0.04, damping=0.12)

    seed_ids = set(subgraph.get("seed_ids", []))
    center_id = subgraph.get("center")

    for node in subgraph.get("nodes", []):
        nid = node["id"]
        label = node["label"]
        deg = node["degree"]
        if nid in path_node_ids:
            color = "#10b981"
            size = 28
        elif nid == center_id:
            color = "#6366f1"
            size = 30
        elif nid in seed_ids:
            color = "#f59e0b"
            size = 25
        else:
            color = "#3b82f6"
            size = max(12, min(24, 10 + deg))

        samples = node.get("sample_sentences", [])
        sample_txt = "\n".join(f"[{s['title']} #{s['sentence_id']}] {s['text'][:120]}" for s in samples[:2])
        tooltip = f"{label}\nCanonical ID: {nid}\nTotal Degree: {deg}\n\n{sample_txt}"
        net.add_node(nid, label=label, title=tooltip, color=color, size=size, borderWidth=2)

    for edge in subgraph.get("edges", []):
        u, v = edge["source"], edge["target"]
        in_path = (u, v) in path_edges or (v, u) in path_edges
        ev = edge.get("evidence", [])
        ev_tip = "\n".join(f"[{e['title']} #{e['sentence_id']}] {e['text'][:140]}" for e in ev)
        net.add_edge(
            u,
            v,
            value=max(1, edge.get("weight", 1)),
            color="#10b981" if in_path else "#475569",
            width=4 if in_path else 1.5,
            title=f"{edge['source_label']} ↔ {edge['target_label']} ({edge['weight']} co-mentions)\n\n{ev_tip}",
        )

    net.set_options(
        """
        {
          "interaction": { "hover": true, "navigationButtons": true, "keyboard": true },
          "nodes": { "font": { "size": 13, "color": "#f1f5f9" } },
          "edges": { "smooth": { "type": "dynamic" } }
        }
        """
    )
    return net.generate_html()


def render() -> None:
    inject_theme()
    render_sidebar_status()

    st.title("Knowledge Graph Explorer")
    st.caption("Explore bounded neighborhoods, seed entities, and shortest paths in the actual NetworkX entity co-mention graph.")

    ok_stats, stats_resp = api_get("/graph/stats")
    if not ok_stats:
        st.error(stats_resp)
        return

    stats = stats_resp.get("stats", {})
    top_nodes = stats_resp.get("top_nodes", [])

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Total Nodes", f"{stats.get('nodes', 0):,}", "Unique canonical entities", "purple")
    with c2:
        kpi_card("Total Edges", f"{stats.get('edges', 0):,}", "Sentence co-mention edges", "blue")
    with c3:
        kpi_card("Indexed Sentences", f"{stats.get('sentences', 0):,}", f"Embedder: {stats.get('embedder', 'N/A')}", "indigo")
    with c4:
        kpi_card(
            "Isolated Nodes",
            f"{stats.get('isolated_nodes', 0):,}",
            f"Fraction: {stats.get('isolated_frac', 0):.3f}",
            "amber",
        )

    with st.sidebar:
        st.markdown("### Graph Controls")
        search_q = st.text_input("Search entity nodes", value="", placeholder="Type entity name...")
        ok_search, search_resp = api_get("/graph/search", params={"q": search_q, "limit": 25})
        matches = search_resp.get("results", []) if ok_search else top_nodes

        node_options = [m["id"] for m in matches]
        label_map = {m["id"]: f"{m['label']} (deg {m['degree']})" for m in matches}

        center_node = st.selectbox(
            "Center Node",
            options=node_options if node_options else [""],
            format_func=lambda nid: label_map.get(nid, nid) if nid else "(no matching nodes)",
        )
        hops = st.slider("Neighbor Hops", min_value=1, max_value=3, value=1)
        max_nodes = st.slider("Max Subgraph Nodes", min_value=10, max_value=120, value=45, step=5)

    tab_explore, tab_seeds, tab_path = st.tabs(
        ["Subgraph & Neighbor Explorer", "Question Seed Highlighting", "Shortest Path Finder"]
    )

    seed_labels: list[str] = []
    path_node_ids: set[str] = set()
    path_edges: set[tuple[str, str]] = set()

    with tab_seeds:
        seed_q = st.text_input(
            "Highlight seed entities linked from a question",
            placeholder="e.g., Were Scott Derrickson and Ed Wood of the same nationality?",
        )
        if st.button("Link Seeds from Question"):
            if seed_q.strip():
                ok_q, q_res = api_post("/query", {"question": seed_q, "mode": "graph_experimental", "hops": hops})
                if ok_q:
                    st.session_state["graph_seed_labels"] = q_res.get("seed_entities", [])
                    if st.session_state["graph_seed_labels"]:
                        st.success(f"Linked seeds: {', '.join(st.session_state['graph_seed_labels'])}")
                    else:
                        st.warning("No entity nodes in this index matched the question.")
                else:
                    st.error(q_res)
        seed_labels = st.session_state.get("graph_seed_labels", [])
        if seed_labels:
            st.write("Active seed highlights:", ", ".join(f"`{s}`" for s in seed_labels))
            if st.button("Clear seed highlights"):
                st.session_state["graph_seed_labels"] = []
                seed_labels = []

    with tab_path:
        p_col1, p_col2, p_col3 = st.columns([2, 2, 1])
        with p_col1:
            src_ent = st.text_input("Source Entity", value="", placeholder="e.g., Film Alpha")
        with p_col2:
            dst_ent = st.text_input("Target Entity", value="", placeholder="e.g., Mark Tulin")
        with p_col3:
            st.write("")
            st.write("")
            find_path = st.button("Find Shortest Path")
        if find_path:
            if not src_ent.strip() or not dst_ent.strip():
                st.error("Enter both source and target entities.")
            else:
                ok_p, path_resp = api_get("/graph/path", params={"source": src_ent, "target": dst_ent})
                if ok_p:
                    st.session_state["graph_path_res"] = path_resp
                else:
                    st.error(path_resp)
        path_res = st.session_state.get("graph_path_res")
        if path_res:
            if path_res.get("found"):
                st.success(
                    f"Shortest path (length {path_res['length']}): "
                    + " → ".join(n["label"] for n in path_res["nodes"])
                )
                path_node_ids = {n["id"] for n in path_res["nodes"]}
                for pe in path_res.get("edges", []):
                    path_edges.add((pe["source"], pe["target"]))
                    ev_txt = "; ".join(f"[{e['title']} #{e['sentence_id']}] {e['text']}" for e in pe.get("evidence", []))
                    st.markdown(f"- **{pe['source_label']} ↔ {pe['target_label']}**: {ev_txt}")
            else:
                st.warning(path_res.get("reason", "No path found."))

    with tab_explore:
        st.caption(
            "Legend: **Indigo** = Center node · **Amber** = Seed entity · **Emerald** = Shortest path · **Blue** = Neighbor"
        )

    params = {"hops": hops, "max_nodes": max_nodes}
    if seed_labels:
        params["seeds"] = ",".join(seed_labels)
    elif center_node:
        params["center"] = center_node

    ok_sub, sub = api_get("/graph/subgraph", params=params)
    if not ok_sub:
        st.error(sub)
        return

    st.write(
        f"Rendering subgraph around **`{sub.get('center_label', 'N/A')}`**: "
        f"**{len(sub.get('nodes', []))}** nodes · **{len(sub.get('edges', []))}** edges"
        + (" *(capped by max_nodes slider for performance)*" if sub.get("truncated") else "")
    )

    html_str = _build_pyvis_html(sub, path_node_ids, path_edges)
    components.html(html_str, height=580, scrolling=False)

    st.markdown('<div class="section-header">Node & Edge Evidence Inspector</div>', unsafe_allow_html=True)
    sub_nodes = sub.get("nodes", [])
    if sub_nodes:
        inspect_id = st.selectbox(
            "Inspect node sentences in current subgraph",
            options=[n["id"] for n in sub_nodes],
            format_func=lambda nid: next((f"{x['label']} (deg {x['degree']})" for x in sub_nodes if x["id"] == nid), nid),
        )
        node_obj = next((x for x in sub_nodes if x["id"] == inspect_id), None)
        if node_obj:
            for s in node_obj.get("sample_sentences", []):
                st.markdown(f"- **[{s['title']} #{s['sentence_id']}]** {s['text']}")


render()
