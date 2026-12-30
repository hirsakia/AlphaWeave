"""
AlphaWeave V2.9.1 — Visualization & Neo4j Export

Contains:
  • visualize_with_lags  — Directed knowledge graph coloured by lead/lag
  • push_to_neo4j        — Export graph to Neo4j database
"""

import getpass

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from neo4j import GraphDatabase


def visualize_with_lags(recommender, seed_input: str, max_lag: int = 10):
    """Draw a directed knowledge graph coloured by lead/lag relationships.

    Colour scheme:
      Blue  = seed LEADS target (downstream)
      Red   = target leads seed (upstream)
      Gray  = orthogonal (|corr| < 0.25)
    """
    seed_input = seed_input.strip().upper()
    theme_key = seed_input.lower()
    if theme_key not in recommender.linkage_graph:
        print("❌ Build graph first with build_from_polygon.")
        return None

    theme_data = recommender.linkage_graph[theme_key]
    tickers = theme_data["tickers"]
    seed_ticker = theme_data["seed"]

    price_data = recommender.get_historical_data(tickers, period="2y")
    if price_data.empty or seed_ticker not in price_data.columns:
        return None

    returns = price_data.pct_change().dropna()
    seed_returns = returns[seed_ticker].values

    G = nx.DiGraph()
    G.add_node(seed_input, size=3500, color='gold', type='seed')

    for ticker in [t for t in tickers if t != seed_ticker]:
        if ticker not in returns.columns:
            continue
        target_returns = returns[ticker].values
        best_lag, best_corr = recommender._get_lagged_correlation(seed_returns, target_returns, max_lag)

        # Classify the edge by direction and strength
        if abs(best_corr) < 0.25:
            edge_color = 'lightgray'
            label = f"ortho\n{best_corr:.2f}"
        elif best_lag > 0:
            edge_color = 'royalblue'   # seed leads
            label = f"↓ {best_lag}d\n{best_corr:.2f}"
        else:
            edge_color = 'crimson'      # target leads
            label = f"↑ {-best_lag}d\n{best_corr:.2f}"

        G.add_node(ticker, size=1200, color='lightblue')
        G.add_edge(seed_input, ticker, weight=abs(best_corr)*12, color=edge_color, label=label)

    # Layout and draw
    pos = nx.kamada_kawai_layout(G)
    plt.figure(figsize=(14, 10))
    plt.title(f"Temporal Knowledge Graph — {seed_input}\n"
              f"Blue = downstream (leads) | Red = upstream | Gray = orthogonal", fontsize=18)

    node_sizes = [G.nodes[n].get('size', 1200) for n in G.nodes]
    node_colors = [G.nodes[n].get('color', 'lightblue') for n in G.nodes]
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors, edgecolors='black', linewidths=2)

    edges = G.edges(data=True)
    edge_colors = [d['color'] for u, v, d in edges]
    edge_widths = [d['weight'] for u, v, d in edges]
    nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=edge_widths, arrows=True, arrowsize=25, alpha=0.85)

    nx.draw_networkx_labels(G, pos, font_size=11, font_weight='bold')
    edge_labels = {(u, v): d['label'] for u, v, d in edges}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=9, font_color='darkgreen')

    plt.legend(handles=[
        Line2D([0], [0], color='royalblue', lw=4, label='Downstream (seed leads)'),
        Line2D([0], [0], color='crimson', lw=4, label='Upstream (target leads)'),
        Line2D([0], [0], color='lightgray', lw=4, label='Orthogonal'),
    ], loc='upper right')
    plt.axis('off')

    filename = f"knowledge_graph_{seed_input}.png"
    plt.savefig(filename, dpi=400, bbox_inches='tight')
    print(f"✅ Graph saved as {filename}")
    plt.show()


def push_to_neo4j(recommender, uri="bolt://localhost:7687", username="neo4j", max_lag: int = 10):
    """Export the knowledge graph to a Neo4j database.
    Creates Theme → Stock relationships with lag/correlation metadata."""
    password = getpass.getpass("Enter Neo4j password: ")
    driver = GraphDatabase.driver(uri, auth=(username, password))

    seed_input = input("Seed/theme to push to Neo4j: ").strip().upper()
    theme_key = seed_input.lower()
    if theme_key not in recommender.linkage_graph:
        print("❌ Build graph first.")
        return

    theme_data = recommender.linkage_graph[theme_key]
    tickers = theme_data["tickers"]
    seed_ticker = theme_data["seed"]

    price_data = recommender.get_historical_data(tickers, period="2y")
    returns = price_data.pct_change().dropna()
    seed_returns = returns[seed_ticker].values

    with driver.session() as session:
        # SAFE WIPE: Only deletes old relationships from this theme
        session.run("MATCH (seed:Theme {name: $name})-[r]->() DELETE r", name=seed_input)
        session.run("MERGE (seed:Theme {name: $name})", name=seed_input)

        for ticker in [t for t in tickers if t != seed_ticker]:
            if ticker not in returns.columns:
                continue
            target_returns = returns[ticker].values
            best_lag, best_corr = recommender._get_lagged_correlation(seed_returns, target_returns, max_lag)

            # Classify relationship type based on lag direction
            if abs(best_corr) < 0.25:
                rel_type = "WEAK_LINK"
                direction = "ORTHOGONAL"
            elif best_lag > 0:
                rel_type = "LEADS_TO"
                direction = "DOWNSTREAM"
            else:
                rel_type = "LAGS_BEHIND"
                direction = "UPSTREAM"

            # Create Stock node + typed relationship
            session.run(f"""
                MATCH (seed:Theme {{name: $seed_name}})
                MERGE (s:Stock {{ticker: $ticker}})
                MERGE (seed)-[r:{rel_type} {{
                    lag_days: $lag,
                    correlation: $corr,
                    direction: $direction,
                    strength: $strength
                }}]->(s)
            """, seed_name=seed_input, ticker=ticker, lag=best_lag, corr=best_corr,
                 direction=direction, strength=abs(best_corr))
