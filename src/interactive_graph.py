"""
interactive_graph.py
====================
Interactive HTML follow-graph (pyvis).

Rendering rules
---------------
- Drops low-degree nodes (< ``min_degree``) and keeps the top ``max_nodes``
  by degree so the graph is readable instead of a hairball.
- Layout is computed server-side (community-aware spring layout) and positions
  are baked into the HTML — the browser does not run physics at load time.
- Node fill encodes bot/human/unknown; border color encodes community.
- Clicking a node fades all non-neighbors; clicking empty space resets.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

logger = logging.getLogger(__name__)


FA_HEAD = (
    '<link rel="stylesheet" '
    'href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/5.15.4/css/all.min.css">\n'
)

LEGEND_HTML_TEMPLATE = """
<div style="position:fixed;top:8px;left:8px;background:#ffffff;
            border:1px solid #ddd;border-radius:4px;padding:6px 10px;
            font-family:Arial,sans-serif;font-size:11px;line-height:1.6;
            box-shadow:0 1px 3px rgba(0,0,0,0.1);z-index:1000;
            max-width:220px;">
  <div style="font-weight:bold;margin-bottom:4px;">Legend</div>
  <div><i class="fas fa-robot" style="color:{bot};margin-right:6px;
       width:14px;text-align:center;"></i>Bot</div>
  <div><i class="fas fa-user" style="color:{human};margin-right:6px;
       width:14px;text-align:center;"></i>Human</div>
  <div><i class="fas fa-square" style="color:#888;margin-right:6px;
       width:14px;text-align:center;"></i>Unknown</div>
  <div style="margin-top:4px;color:#666;font-size:10px;">
    Size &#8733; degree &middot; Wedge color = community
  </div>
  <div style="color:#666;font-size:10px;font-style:italic;">
    Click a node to see its links
  </div>
</div>
"""

HIGHLIGHT_JS = """
<script>
document.addEventListener("DOMContentLoaded", function () {
  var tries = 0;
  var iv = setInterval(function () {
    tries++;
    if (typeof network !== "undefined" && typeof nodes !== "undefined"
        && typeof edges !== "undefined") {
      clearInterval(iv);
      setup();
    } else if (tries > 60) { clearInterval(iv); }
  }, 100);

  function setup() {
    var allNodeIds = nodes.getIds();
    var hotEdgeIds = [];
    var origIcon = {};
    var titleUpdates = [];
    nodes.forEach(function (n) {
      if (n.icon) origIcon[n.id] = n.icon;
      if (typeof n.title === "string" && n.title.indexOf("<") !== -1) {
        var div = document.createElement("div");
        div.innerHTML = n.title;
        titleUpdates.push({ id: n.id, title: div });
      }
    });
    if (titleUpdates.length) nodes.update(titleUpdates);

    function fade(hex, a) {
      if (!hex || hex[0] !== "#" || hex.length < 7) return hex;
      var r = parseInt(hex.slice(1, 3), 16);
      var g = parseInt(hex.slice(3, 5), 16);
      var b = parseInt(hex.slice(5, 7), 16);
      return "rgba(" + r + "," + g + "," + b + "," + a + ")";
    }

    function applyFade(neigh) {
      nodes.update(allNodeIds.map(function (id) {
        var on = neigh ? neigh.has(String(id)) : true;
        var oi = origIcon[id];
        if (oi) {
          var color = on ? oi.color : fade(oi.color, 0.08);
          return { id: id, icon: Object.assign({}, oi, { color: color }) };
        }
        return { id: id, opacity: on ? 1.0 : 0.08 };
      }));
    }

    function highlight(nodeId) {
      var neighIds = network.getConnectedNodes(nodeId).map(String);
      var neigh = new Set(neighIds);
      neigh.add(String(nodeId));
      applyFade(neigh);
      hotEdgeIds = network.getConnectedEdges(nodeId);
      edges.update(hotEdgeIds.map(function (eid) {
        return { id: eid, color: { color: "#333333", opacity: 1.0 }, width: 1.2 };
      }));
    }

    function reset() {
      applyFade(null);
      if (hotEdgeIds.length) {
        edges.update(hotEdgeIds.map(function (eid) {
          return { id: eid, color: { color: "#999999", opacity: 0.25 }, width: 0.5 };
        }));
        hotEdgeIds = [];
      }
    }

    network.on("selectNode", function (p) {
      if (p.nodes.length > 0) highlight(p.nodes[0]);
    });
    network.on("deselectNode", reset);
    network.on("click", function (p) { if (p.nodes.length === 0) reset(); });

    if (window.WEDGES && window.WEDGE_R) {
      network.on("beforeDrawing", function (ctx) {
        for (var i = 0; i < window.WEDGES.length; i++) {
          var w = window.WEDGES[i];
          ctx.beginPath();
          ctx.moveTo(0, 0);
          ctx.arc(0, 0, window.WEDGE_R, w.a0, w.a1);
          ctx.closePath();
          ctx.fillStyle = w.color;
          ctx.globalAlpha = 0.15;
          ctx.fill();
          ctx.globalAlpha = 1.0;
        }
      });
      network.redraw();
    }
  }
});
</script>
"""


def _community_aware_layout(
    sub: nx.DiGraph,
    partition: Optional[Dict[str, int]],
    seed: int,
) -> Tuple[Dict, List[Tuple[int, float, float]]]:
    if not partition:
        return nx.spring_layout(sub, seed=seed, iterations=80), []

    rng = np.random.default_rng(seed)
    comm_members: Dict[int, List] = {}
    for n in sub.nodes():
        comm_members.setdefault(partition.get(n, -1), []).append(n)

    ordered = sorted(comm_members.items(), key=lambda kv: -len(kv[1]))
    total = sum(len(m) for _, m in ordered) or 1

    R_outer, R_inner = 1.0, 0.05
    gap = 0.04

    pos: Dict = {}
    wedges: List[Tuple[int, float, float]] = []
    cur = 0.0
    for cid, members in ordered:
        wedge = 2 * np.pi * len(members) / total
        a0 = cur + gap / 2
        a1 = cur + wedge - gap / 2
        cur += wedge
        if a1 <= a0:
            a1 = a0 + 1e-3
        wedges.append((cid, a0, a1))
        for n in members:
            ang = rng.uniform(a0, a1)
            r = np.sqrt(rng.uniform(R_inner**2, R_outer**2))
            pos[n] = (r * np.cos(ang), r * np.sin(ang))
    return pos, wedges


def plot_interactive_graph(
    G: nx.DiGraph,
    partition: Optional[Dict[str, int]] = None,
    max_nodes: int = 600,
    min_degree: int = 2,
    seed: int = 42,
    prefix: Optional[str] = None,
) -> Optional[Path]:
    try:
        from pyvis.network import Network
    except ImportError:
        logger.warning("pyvis not installed — skipping interactive graph. "
                       "Install with: pip install pyvis")
        return None

    from src.visualize import BOT_COLOR, HUMAN_COLOR, FIGURES_DIR

    deg_map = dict(G.degree())
    eligible = [n for n, d in deg_map.items() if d >= min_degree]
    if not eligible:
        logger.warning("No nodes passed the degree filter; skipping interactive graph.")
        return None

    if partition:
        comm_pool: Dict[int, List] = {}
        for n in eligible:
            comm_pool.setdefault(partition.get(n, -1), []).append(n)
        total = sum(len(v) for v in comm_pool.values())
        kept: List = []
        for cid, members in comm_pool.items():
            quota = max(2, int(round(max_nodes * len(members) / total)))
            quota = min(quota, len(members))
            members.sort(key=lambda n: deg_map[n], reverse=True)
            kept.extend(members[:quota])
        if len(kept) > max_nodes:
            kept.sort(key=lambda n: deg_map[n], reverse=True)
            kept = kept[:max_nodes]
    else:
        kept = sorted(eligible, key=lambda n: deg_map[n], reverse=True)[:max_nodes]
    sub = G.subgraph(kept).copy()

    EDGES_PER_NODE = 6
    keep_edges = set()
    for n in sub.nodes():
        nbrs = sorted(set(sub.successors(n)) | set(sub.predecessors(n)),
                      key=lambda m: deg_map.get(m, 0), reverse=True)[:EDGES_PER_NODE]
        for m in nbrs:
            keep_edges.add((n, m) if sub.has_edge(n, m) else (m, n))
    sub_edges = [e for e in sub.edges() if e in keep_edges]
    sub.remove_edges_from(set(sub.edges()) - set(sub_edges))

    logger.info(
        f"Interactive graph: {sub.number_of_nodes()}/{G.number_of_nodes()} nodes "
        f"(min_degree={min_degree}, top-by-degree up to {max_nodes}), "
        f"{sub.number_of_edges()} edges (sparsified to ~{EDGES_PER_NODE}/node)."
    )

    logger.info("Computing community-aware layout (server-side) …")
    pos, wedges = _community_aware_layout(sub, partition, seed)
    scale = 1200
    pos_scaled = {n: (float(x) * scale, float(y) * scale) for n, (x, y) in pos.items()}

    net = Network(height="800px", width="100%", bgcolor="#ffffff",
                  font_color="#222222", directed=False, notebook=False,
                  cdn_resources="remote")
    net.set_options("""
    {
      "physics": { "enabled": false },
      "interaction": { "hover": false, "tooltipDelay": 200,
                       "dragNodes": false, "zoomView": true, "dragView": true },
      "edges": {
        "smooth": false,
        "color": { "color": "#999999", "opacity": 0.25 },
        "width": 0.5,
        "arrows": { "to": { "enabled": false } }
      },
      "nodes": { "shape": "dot", "borderWidth": 2 }
    }
    """)

    degrees = dict(sub.degree())
    max_deg = max(degrees.values(), default=1) or 1

    BORDER_PALETTE = [
        "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2",
        "#17becf", "#bcbd22", "#000000", "#7f7f7f", "#ffbb78",
    ]
    comm_border: Dict[int, str] = {}
    if partition:
        unique_comms = sorted({partition.get(n, -1) for n in sub.nodes()})
        for i, cid in enumerate(unique_comms):
            comm_border[cid] = BORDER_PALETTE[i % len(BORDER_PALETTE)]

    icon_codes = {1: "\uf544", 0: "\uf007"}  # FA5: robot, user
    for n in sub.nodes():
        lbl = sub.nodes[n].get("label", -1)
        fill = BOT_COLOR if lbl == 1 else (HUMAN_COLOR if lbl == 0 else "#888888")
        deg = degrees.get(n, 0)
        size = 14 + (deg / max_deg) * 28
        comm = partition.get(n, -1) if partition else -1
        border = comm_border.get(comm, "#333333")
        kind = "Bot" if lbl == 1 else "Human" if lbl == 0 else "Unknown"
        title = f"Label: {kind}<br>Degree: {deg}<br>Community: {comm}"
        x, y = pos_scaled[n]
        if lbl in icon_codes:
            net.add_node(
                str(n), label=" ", title=title,
                shape="icon",
                icon={"face": "'Font Awesome 5 Free'", "weight": "bold",
                      "code": icon_codes[lbl], "color": fill, "size": size},
                x=x, y=y, physics=False, fixed=True,
            )
        else:
            net.add_node(
                str(n), label=" ", title=title, shape="square",
                color={"background": fill, "border": border,
                       "highlight": {"background": fill, "border": border}},
                borderWidth=2, borderWidthSelected=4,
                size=size * 0.5, x=x, y=y, physics=False, fixed=True,
            )

    for u, v in sub.edges():
        net.add_edge(str(u), str(v))

    out_dir = FIGURES_DIR / prefix if prefix else FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "interactive.html"
    net.write_html(str(path), notebook=False, open_browser=False)

    wedge_data = [
        {"a0": float(a0), "a1": float(a1),
         "color": comm_border.get(cid, "#888888"),
         "cid": int(cid)}
        for cid, a0, a1 in wedges
    ]
    wedge_js = (
        "<script>\n"
        f"window.WEDGES = {json.dumps(wedge_data)};\n"
        f"window.WEDGE_R = {scale * 1.05};\n"
        "</script>\n"
    )

    legend_html = LEGEND_HTML_TEMPLATE.format(bot=BOT_COLOR, human=HUMAN_COLOR)
    html = path.read_text(encoding="utf-8")
    html = html.replace("</head>", FA_HEAD + "</head>")
    html = html.replace("</body>", wedge_js + legend_html + HIGHLIGHT_JS + "</body>")
    path.write_text(html, encoding="utf-8")

    logger.info(f"Saved interactive graph → {path}")
    return path
