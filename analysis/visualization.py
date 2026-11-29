"""
Visualization utilities for the Multi-LLM pipeline.

This module ONLY creates matplotlib figures.

Nothing is saved to disk.

The UI (Streamlit) is responsible for displaying
the returned figures.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx


class Visualizer:

    def __init__(self):
        pass

    # =====================================================
    # Heatmap
    # =====================================================

    def similarity_heatmap(
        self,
        similarity_matrix,
        labels,
        title="Semantic Similarity Heatmap"
    ):

        fig, ax = plt.subplots(figsize=(7, 6))

        sns.heatmap(
            similarity_matrix,
            annot=True,
            fmt=".2f",
            cmap="viridis",
            square=True,
            xticklabels=labels,
            yticklabels=labels,
            ax=ax
        )

        ax.set_title(title)

        fig.tight_layout()

        return fig

    # =====================================================
    # Average Similarity
    # =====================================================

    def average_similarity_bar(
        self,
        scores,
        labels,
        title="Average Semantic Similarity"
    ):

        fig, ax = plt.subplots(figsize=(7, 5))

        bars = ax.bar(labels, scores)

        ax.set_ylim(0, 1)

        ax.set_ylabel("Similarity")

        ax.set_title(title)

        for bar, score in zip(bars, scores):

            ax.text(
                bar.get_x() + bar.get_width()/2,
                score + 0.02,
                f"{score:.2f}",
                ha="center"
            )

        fig.tight_layout()

        return fig

    # =====================================================
    # Self Consistency
    # =====================================================

    def self_consistency_bar(
        self,
        scores,
        labels
    ):

        fig, ax = plt.subplots(figsize=(6,5))

        bars = ax.bar(labels, scores)

        ax.set_ylim(0,1)

        ax.set_ylabel("Consistency")

        ax.set_title("Self Consistency of Models")

        for bar, score in zip(bars, scores):

            ax.text(
                bar.get_x()+bar.get_width()/2,
                score+0.02,
                f"{score:.2f}",
                ha="center"
            )

        fig.tight_layout()

        return fig

    # =====================================================
    # Similarity Network
    # =====================================================

    def similarity_network(
        self,
        similarity_matrix,
        labels,
        threshold=0.65
    ):

        graph = nx.Graph()

        for label in labels:
            graph.add_node(label)

        n = len(labels)

        for i in range(n):

            for j in range(i+1, n):

                sim = float(similarity_matrix[i][j])

                if sim >= threshold:

                    graph.add_edge(
                        labels[i],
                        labels[j],
                        weight=sim
                    )

        fig, ax = plt.subplots(figsize=(7,7))

        pos = nx.spring_layout(
            graph,
            seed=42
        )

        edge_widths = [
            graph[u][v]["weight"]*4
            for u,v in graph.edges()
        ]

        nx.draw_networkx_nodes(
            graph,
            pos,
            node_size=1800,
            ax=ax
        )

        nx.draw_networkx_labels(
            graph,
            pos,
            font_size=10,
            ax=ax
        )

        nx.draw_networkx_edges(
            graph,
            pos,
            width=edge_widths,
            ax=ax
        )

        edge_labels = {
            (u,v):
            f"{graph[u][v]['weight']:.2f}"
            for u,v in graph.edges()
        }

        nx.draw_networkx_edge_labels(
            graph,
            pos,
            edge_labels=edge_labels,
            font_size=8,
            ax=ax
        )

        ax.set_title("Semantic Similarity Network")

        ax.axis("off")

        fig.tight_layout()

        return fig

    # =====================================================
    # Similarity Distribution
    # =====================================================

    def similarity_distribution(
        self,
        similarity_matrix
    ):

        values = []

        n = len(similarity_matrix)

        for i in range(n):

            for j in range(i+1, n):

                values.append(similarity_matrix[i][j])

        fig, ax = plt.subplots(figsize=(7,5))

        ax.hist(
            values,
            bins=10
        )

        ax.set_xlabel("Similarity")

        ax.set_ylabel("Frequency")

        ax.set_title("Similarity Distribution")

        fig.tight_layout()

        return fig

    # =====================================================
    # Radar Chart
    # =====================================================

    def radar_chart(
        self,
        scores,
        labels,
        title="Semantic Similarity Radar"
    ):

        scores = list(scores)

        labels = list(labels)

        angles = np.linspace(
            0,
            2*np.pi,
            len(labels),
            endpoint=False
        )

        scores.append(scores[0])

        angles = np.append(
            angles,
            angles[0]
        )

        fig = plt.figure(figsize=(6,6))

        ax = plt.subplot(
            111,
            polar=True
        )

        ax.plot(
            angles,
            scores,
            linewidth=2
        )

        ax.fill(
            angles,
            scores,
            alpha=0.25
        )

        ax.set_xticks(
            angles[:-1]
        )

        ax.set_xticklabels(
            labels
        )

        ax.set_ylim(0,1)

        ax.set_title(title)

        return fig

    # =====================================================
    # Response Ranking
    # =====================================================

    def response_ranking(
        self,
        scores,
        labels,
        best_index
    ):

        fig, ax = plt.subplots(figsize=(7,5))

        colors = []

        for i in range(len(labels)):

            if i == best_index:
                colors.append("green")
            else:
                colors.append("gray")

        bars = ax.bar(
            labels,
            scores,
            color=colors
        )

        ax.set_ylim(0,1)

        ax.set_ylabel("Average Similarity")

        ax.set_title("Response Ranking")

        for bar, score in zip(bars, scores):

            ax.text(
                bar.get_x()+bar.get_width()/2,
                score+0.02,
                f"{score:.2f}",
                ha="center"
            )

        fig.tight_layout()

        return fig