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

LAYOUT_FIX_CSS = """
<style>
html, body {
  margin: 0;
  padding: 0;
  width: 100%;
  height: 100%;
  overflow: hidden;
  background: #ffffff;
}

body > center,
body > h1,
body .card > center,
body .card h1 {
  display: none !important;
}

body .card {
  border: 0;
  border-radius: 0;
  box-shadow: none;
  margin: 0;
}

body .card-body {
  padding: 0 !important;
}

#mynetwork {
  width: 100% !important;
  height: 100vh !important;
  border: 0 !important;
  float: none !important;
}
</style>
"""

INFO_PANEL_HTML = """
<div id="node-info-panel" style="position:fixed;bottom:12px;left:12px;
     background:#ffffff;border:1px solid #ddd;border-radius:6px;
     padding:10px 14px;font-family:Arial,sans-serif;font-size:12px;
     line-height:1.55;box-shadow:0 2px 6px rgba(0,0,0,0.12);
     z-index:1000;min-width:220px;display:none;">
</div>
"""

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

PR_ANIM_HTML = """
<div id="pr-anim-control" style="position:fixed;top:8px;right:8px;
     background:#ffffff;border:1px solid #ddd;border-radius:4px;
     padding:6px 10px;font-family:Arial,sans-serif;font-size:11px;
     line-height:1.5;box-shadow:0 1px 3px rgba(0,0,0,0.1);z-index:1000;
     min-width:200px;">
  <div style="font-weight:bold;margin-bottom:4px;">PageRank flow</div>
  <button id="pr-anim-toggle" style="cursor:pointer;padding:4px 10px;
          font-size:11px;background:#1f77b4;color:#fff;border:none;
          border-radius:3px;font-weight:bold;">Start animation</button>
  <div style="margin-top:7px;">
    <label for="pr-crawler-count" style="display:flex;align-items:center;
           justify-content:space-between;gap:10px;font-weight:bold;">
      <span>Crawlers</span>
      <span id="pr-crawler-count-value">18</span>
    </label>
    <input id="pr-crawler-count" type="range" min="1" max="60" step="1"
           value="18" style="width:100%;margin-top:4px;cursor:pointer;">
  </div>
  <div style="color:#666;font-size:10px;margin-top:5px;">
    Gold halo &#8733; PageRank<br>
    Orange particle = random surfer<br>
    Blue flash = teleport (1&#8722;&alpha;)
  </div>
</div>
"""

PR_ANIM_JS = """
<script>
document.addEventListener("DOMContentLoaded", function () {
  var tries = 0;
  var iv = setInterval(function () {
    tries++;
    if (typeof network !== "undefined" && typeof nodes !== "undefined"
        && typeof edges !== "undefined") {
      clearInterval(iv);
      setupPRAnim();
    } else if (tries > 60) { clearInterval(iv); }
  }, 100);

  function setupPRAnim() {
    var prMap = window.PAGERANK_RAW || {};
    var alpha = 0.85;
    var hopMs = 700;
    var numSurfers = 18;
    var enabled = false;
    var surfers = [];
    var adj = {};
    var allIds = nodes.getIds().map(String);
    var maxPR = 0;

    edges.forEach(function (e) {
      var f = String(e.from), t = String(e.to);
      if (!adj[f]) adj[f] = [];
      adj[f].push(t);
    });
    for (var k in prMap) { if (prMap[k] > maxPR) maxPR = prMap[k]; }

    function teleportTarget() {
      return allIds[Math.floor(Math.random() * allIds.length)];
    }

    function nextHop(here) {
      var out = adj[here];
      if (!out || !out.length || Math.random() > alpha) {
        return { to: teleportTarget(), teleport: true };
      }
      return { to: out[Math.floor(Math.random() * out.length)],
               teleport: false };
    }

    function spawn() {
      var here = teleportTarget();
      var nx = nextHop(here);
      surfers.push({ from: here, to: nx.to, teleport: nx.teleport,
                     t: 0, born: performance.now() });
    }

    function syncSurferCount() {
      if (surfers.length > numSurfers) {
        surfers.length = numSurfers;
      }
      while (surfers.length < numSurfers) spawn();
    }

    function tickSurfers() {
      var now = performance.now();
      for (var i = 0; i < surfers.length; i++) {
        var s = surfers[i];
        s.t = Math.min(1, (now - s.born) / hopMs);
        if (s.t >= 1) {
          var nx = nextHop(s.to);
          surfers[i] = { from: s.to, to: nx.to,
                         teleport: nx.teleport, t: 0, born: now };
        }
      }
    }

    function draw(ctx) {
      if (!enabled) return;
      var positions = network.getPositions(allIds);
      var pulse = 0.85 + 0.15 * Math.sin(performance.now() / 600);

      if (maxPR > 0) {
        for (var i = 0; i < allIds.length; i++) {
          var id = allIds[i];
          var pr = prMap[id] || 0;
          if (pr <= 0) continue;
          var p = positions[id];
          if (!p) continue;
          var ratio = pr / maxPR;
          var sr = Math.sqrt(ratio);
          var radius = (14 + sr * 70) * pulse;
          var grad = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, radius);
          grad.addColorStop(0, "rgba(255,200,0," + (0.45 * sr) + ")");
          grad.addColorStop(0.6, "rgba(255,170,0," + (0.18 * sr) + ")");
          grad.addColorStop(1, "rgba(255,200,0,0)");
          ctx.beginPath();
          ctx.arc(p.x, p.y, radius, 0, Math.PI * 2);
          ctx.fillStyle = grad;
          ctx.fill();
        }
      }

      tickSurfers();
      for (var i = 0; i < surfers.length; i++) {
        var s = surfers[i];
        var p1 = positions[s.from];
        var p2 = positions[s.to];
        if (!p1 || !p2) continue;
        var x = p1.x + (p2.x - p1.x) * s.t;
        var y = p1.y + (p2.y - p1.y) * s.t;

        if (s.teleport) {
          var fade = Math.sin(s.t * Math.PI);
          var rg = ctx.createRadialGradient(x, y, 0, x, y, 14);
          rg.addColorStop(0, "rgba(120,180,255," + (fade * 0.9) + ")");
          rg.addColorStop(1, "rgba(120,180,255,0)");
          ctx.beginPath();
          ctx.arc(x, y, 14, 0, Math.PI * 2);
          ctx.fillStyle = rg;
          ctx.fill();
          ctx.beginPath();
          ctx.arc(x, y, 3.5, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(180,220,255," + fade + ")";
          ctx.fill();
        } else {
          var trail = 0.3;
          var steps = 6;
          for (var k = 0; k < steps; k++) {
            var tk = s.t - (k / steps) * trail;
            if (tk < 0) break;
            var xk = p1.x + (p2.x - p1.x) * tk;
            var yk = p1.y + (p2.y - p1.y) * tk;
            var aa = (1 - k / steps) * 0.7;
            ctx.beginPath();
            ctx.arc(xk, yk, 3.2 - k * 0.35, 0, Math.PI * 2);
            ctx.fillStyle = "rgba(255,140,0," + aa + ")";
            ctx.fill();
          }
          ctx.beginPath();
          ctx.arc(x, y, 4.2, 0, Math.PI * 2);
          ctx.fillStyle = "#ff8c00";
          ctx.fill();
        }
      }
    }

    network.on("beforeDrawing", draw);

    function loop() {
      if (!enabled) return;
      network.redraw();
      requestAnimationFrame(loop);
    }

    var btn = document.getElementById("pr-anim-toggle");
    var slider = document.getElementById("pr-crawler-count");
    var sliderValue = document.getElementById("pr-crawler-count-value");

    if (slider && sliderValue) {
      slider.addEventListener("input", function () {
        numSurfers = parseInt(slider.value || "18", 10);
        sliderValue.textContent = String(numSurfers);
        if (enabled) {
          syncSurferCount();
          network.redraw();
        }
      });
    }

    if (btn) {
      btn.addEventListener("click", function () {
        if (enabled) {
          enabled = false;
          surfers = [];
          btn.textContent = "Start animation";
          btn.style.background = "#1f77b4";
          network.redraw();
        } else {
          enabled = true;
          surfers = [];
          syncSurferCount();
          btn.textContent = "Stop animation";
          btn.style.background = "#d62728";
          loop();
        }
      });
    }
  }
});
</script>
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

    var infoPanel = document.getElementById("node-info-panel");

    function showInfo(nodeId) {
      if (!infoPanel || !window.NODE_INFO) return;
      var info = window.NODE_INFO[String(nodeId)];
      if (!info) { infoPanel.style.display = "none"; return; }
      infoPanel.innerHTML =
        '<div style="font-weight:bold;font-size:13px;margin-bottom:4px;">' +
          info.kind + ' <span style="color:#888;font-weight:normal;">' +
          '&middot; community ' + info.community + '</span></div>' +
        '<div>Degree: <b>' + info.degree + '</b> ' +
          '<span style="color:#666;">(in ' + info.in_deg +
          ' / out ' + info.out_deg + ')</span></div>' +
        '<div>Degree centrality: <b>' + info.degree_centrality + '</b></div>' +
        '<div>PageRank: <b>' + info.pagerank + '</b></div>' +
        '<div>Betweenness: <b>' + info.betweenness + '</b></div>' +
        '<div>Hub: <b>' + info.hub + '</b> &middot; ' +
          'Authority: <b>' + info.authority + '</b></div>' +
        '<div>Clustering: <b>' + info.clustering + '</b></div>';
      infoPanel.style.display = "block";
    }

    function hideInfo() {
      if (infoPanel) infoPanel.style.display = "none";
    }

    network.on("selectNode", function (p) {
      if (p.nodes.length > 0) { highlight(p.nodes[0]); showInfo(p.nodes[0]); }
    });
    network.on("deselectNode", function () { reset(); hideInfo(); });
    network.on("click", function (p) {
      if (p.nodes.length === 0) { reset(); hideInfo(); }
    });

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
    cent_df=None,
    link_df=None,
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

    cent_lookup = cent_df.to_dict("index") if cent_df is not None else {}
    link_lookup = link_df.to_dict("index") if link_df is not None else {}

    def _fmt(v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return "—"
        if v == 0:
            return "0"
        return f"{v:.4f}" if abs(v) < 0.01 else f"{v:.3f}"

    node_info: Dict[str, Dict] = {}
    pagerank_raw: Dict[str, float] = {}
    icon_codes = {1: "\uf544", 0: "\uf007"}  # FA5: robot, user
    for n in sub.nodes():
        lbl = sub.nodes[n].get("label", -1)
        fill = BOT_COLOR if lbl == 1 else (HUMAN_COLOR if lbl == 0 else "#888888")
        deg = degrees.get(n, 0)
        size = 14 + (deg / max_deg) * 28
        comm = partition.get(n, -1) if partition else -1
        border = comm_border.get(comm, "#333333")
        kind = "Bot" if lbl == 1 else "Human" if lbl == 0 else "Unknown"
        cm_row = cent_lookup.get(n, {})
        lk_row = link_lookup.get(n, {})
        in_d = int(cm_row.get("in_degree", 0) or 0)
        out_d = int(cm_row.get("out_degree", 0) or 0)
        deg_cent = float(cm_row.get("degree_centrality", 0.0) or 0.0)
        betw = float(cm_row.get("betweenness_centrality", 0.0) or 0.0)
        clust = float(cm_row.get("clustering_coeff", 0.0) or 0.0)
        pr = float(lk_row.get("pagerank", 0.0) or 0.0)
        hub = float(lk_row.get("hub_score", 0.0) or 0.0)
        auth = float(lk_row.get("authority_score", 0.0) or 0.0)
        title = (
            f"<b>{kind}</b> &middot; community {comm}<br>"
            f"Degree: {deg} (in {in_d} / out {out_d})<br>"
            f"Degree centrality: {_fmt(deg_cent)}<br>"
            f"PageRank: {_fmt(pr)}<br>"
            f"Betweenness: {_fmt(betw)}<br>"
            f"Hub: {_fmt(hub)} &middot; Authority: {_fmt(auth)}<br>"
            f"Clustering: {_fmt(clust)}"
        )
        node_info[str(n)] = {
            "kind": kind, "community": comm,
            "degree": deg, "in_deg": in_d, "out_deg": out_d,
            "degree_centrality": _fmt(deg_cent),
            "pagerank": _fmt(pr),
            "betweenness": _fmt(betw),
            "hub": _fmt(hub),
            "authority": _fmt(auth),
            "clustering": _fmt(clust),
        }
        pagerank_raw[str(n)] = pr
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
    data_js = (
        "<script>\n"
        f"window.WEDGES = {json.dumps(wedge_data)};\n"
        f"window.WEDGE_R = {scale * 1.05};\n"
        f"window.NODE_INFO = {json.dumps(node_info)};\n"
        f"window.PAGERANK_RAW = {json.dumps(pagerank_raw)};\n"
        "</script>\n"
    )

    legend_html = LEGEND_HTML_TEMPLATE.format(bot=BOT_COLOR, human=HUMAN_COLOR)
    html = path.read_text(encoding="utf-8")
    html = html.replace("</head>", FA_HEAD + LAYOUT_FIX_CSS + "</head>")
    html = html.replace(
        '<div id="mynetwork" class="card-body"></div>',
        '<div id="mynetwork"></div>',
    )
    html = html.replace(
        "</body>",
        data_js + legend_html + INFO_PANEL_HTML + PR_ANIM_HTML
        + HIGHLIGHT_JS + PR_ANIM_JS + "</body>",
    )
    path.write_text(html, encoding="utf-8")

    logger.info(f"Saved interactive graph → {path}")
    return path
