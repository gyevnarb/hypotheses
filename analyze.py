"""
Semantic analysis of generated hypotheses.

Embeds hypotheses into a dense vector space, projects to 2D with UMAP,
discovers clusters with HDBSCAN, and measures how prompts, framings,
and sampling configurations shape the generated hypothesis space.

Usage:
    python analyze.py results.jsonl
    python analyze.py results.jsonl -o analysis/
    python analyze.py results.jsonl --prompts prompts/calx.json
    python analyze.py a.jsonl b.jsonl
"""

import hashlib
import json
import textwrap
from pathlib import Path
from typing import Annotated, Optional

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer

app = typer.Typer(pretty_exceptions_enable=False)

DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"


# ── data loading ─────────────────────────────────────────────────────


def load_results(paths: list[Path]) -> pd.DataFrame:
    """Load JSONL result files from batch.py or sample.py."""
    records = []
    for p in paths:
        for line in p.read_text().strip().splitlines():
            records.append(json.loads(line))

    df = pd.DataFrame(records)

    # normalise hypothesis text column
    if "content" in df.columns and "text" not in df.columns:
        df.rename(columns={"content": "text"}, inplace=True)
    if "text" not in df.columns:
        raise typer.BadParameter("No 'text' or 'content' field in input data.")

    df = df[df["text"].str.strip().astype(bool)].reset_index(drop=True)

    # sampling-config label
    cfg_cols = ["temperature", "top_p", "presence_penalty"]
    if all(c in df.columns for c in cfg_cols):
        df["sampling_config"] = (
            "t=" + df["temperature"].astype(str)
            + " p=" + df["top_p"].astype(str)
            + " pp=" + df["presence_penalty"].astype(str)
        )

    # prompt index from custom_id (batch.py format)
    if "custom_id" in df.columns:
        df["prompt_idx"] = (
            df["custom_id"]
            .str.extract(r"entry-(\d+)", expand=False)
            .astype(float)
            .astype("Int64")
        )

    # prompt label from raw_prompt (sample.py format)
    if "raw_prompt" in df.columns and "prompt_label" not in df.columns:
        df["prompt_label"] = df["raw_prompt"]

    return df


def attach_prompt_labels(df: pd.DataFrame, prompts_file: Path) -> pd.DataFrame:
    """Map prompt indices to the original prompt text."""
    entries = json.loads(prompts_file.read_text())
    mapping = {i: e["prompt"] for i, e in enumerate(entries)}
    if "prompt_idx" in df.columns:
        df["prompt_label"] = df["prompt_idx"].map(mapping)
    return df


# ── embeddings ───────────────────────────────────────────────────────


def _texts_hash(texts: list[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode())
    return h.hexdigest()


def compute_embeddings(
    texts: list[str],
    model_name: str,
    cache_path: Path | None = None,
) -> np.ndarray:
    """Compute (or load cached) L2-normalised sentence embeddings."""
    digest = _texts_hash(texts)

    if cache_path and cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        if str(data.get("digest", "")) == digest:
            typer.echo("  Using cached embeddings.", err=True)
            return data["embeddings"]

    from sentence_transformers import SentenceTransformer

    typer.echo(f"  Model: {model_name}", err=True)
    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)

    if cache_path:
        np.savez(cache_path, embeddings=embeddings, digest=digest)

    return embeddings


# ── dimensionality reduction ─────────────────────────────────────────


def reduce_2d(embeddings: np.ndarray, **kwargs) -> np.ndarray:
    n = embeddings.shape[0]
    if n >= 10:
        import umap

        nn = min(kwargs.get("n_neighbors", 15), n - 1)
        return umap.UMAP(
            n_neighbors=nn,
            min_dist=kwargs.get("min_dist", 0.1),
            metric="cosine",
            random_state=42,
        ).fit_transform(embeddings)

    from sklearn.decomposition import PCA

    typer.echo("  Too few points for UMAP, falling back to PCA.", err=True)
    return PCA(n_components=2, random_state=42).fit_transform(embeddings)


# ── clustering ───────────────────────────────────────────────────────


def cluster(embeddings: np.ndarray, min_cluster_size: int = 5) -> np.ndarray:
    from sklearn.cluster import HDBSCAN

    mcs = max(2, min(min_cluster_size, embeddings.shape[0] // 3))
    return HDBSCAN(min_cluster_size=mcs, metric="cosine").fit_predict(embeddings)


# ── similarity helpers ───────────────────────────────────────────────


def pairwise_cosine(embeddings: np.ndarray) -> np.ndarray:
    """Cosine similarity matrix (embeddings assumed L2-normalised)."""
    return embeddings @ embeddings.T


def group_similarity_stats(sim: np.ndarray, groups: pd.Series) -> pd.DataFrame:
    """Mean intra- and inter-group cosine similarity per group."""
    rows = []
    for g in sorted(groups.unique()):
        mask = (groups == g).values
        intra = sim[np.ix_(mask, mask)]
        n = intra.shape[0]
        intra_mean = (
            (intra.sum() - np.trace(intra)) / (n * (n - 1)) if n > 1 else float("nan")
        )
        inter = sim[np.ix_(mask, ~mask)]
        inter_mean = inter.mean() if inter.size else float("nan")
        rows.append(dict(group=g, n=int(n), intra_sim=intra_mean, inter_sim=inter_mean))
    return pd.DataFrame(rows)


def cross_group_similarity(
    sim: np.ndarray, groups: pd.Series,
) -> tuple[list[str], np.ndarray]:
    """Mean similarity between every pair of groups."""
    labels = sorted(groups.unique())
    mat = np.zeros((len(labels), len(labels)))
    for i, g1 in enumerate(labels):
        for j, g2 in enumerate(labels):
            m1 = (groups == g1).values
            m2 = (groups == g2).values
            mat[i, j] = sim[np.ix_(m1, m2)].mean()
    return labels, mat


# ── plotting ─────────────────────────────────────────────────────────


def _scatter(ax, xy, labels, title):
    unique = sorted(set(labels))
    cmap = plt.colormaps["tab10"] if len(unique) <= 10 else plt.colormaps["tab20"]
    palette = {label: cmap(i % cmap.N) for i, label in enumerate(unique)}

    for label in unique:
        mask = np.array([l == label for l in labels])
        ax.scatter(
            xy[mask, 0],
            xy[mask, 1],
            label=str(label),
            alpha=0.7,
            s=30,
            color=palette[label],
            edgecolors="white",
            linewidths=0.3,
        )
    ax.set_title(title, fontsize=11)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7, framealpha=0.9)
    ax.set_xticks([])
    ax.set_yticks([])


def save_scatter_grid(xy: np.ndarray, df: pd.DataFrame, out_dir: Path):
    """UMAP scatter coloured by each metadata dimension."""
    panels: list[tuple[list[str], str]] = []

    if "framing" in df.columns:
        panels.append((df["framing"].tolist(), "Framing"))
    if "sampling_config" in df.columns:
        panels.append((df["sampling_config"].tolist(), "Sampling config"))

    prompt_col = (
        "prompt_label"
        if "prompt_label" in df.columns
        else ("prompt_idx" if "prompt_idx" in df.columns else None)
    )
    if prompt_col:
        vals = df[prompt_col].astype(str).tolist()
        if prompt_col == "prompt_label":
            vals = [textwrap.shorten(v, 60) for v in vals]
        panels.append((vals, "Prompt"))

    if "cluster" in df.columns:
        panels.append((df["cluster"].astype(str).tolist(), "Cluster"))

    if not panels:
        return

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), squeeze=False)
    for ax, (labels, title) in zip(axes[0], panels):
        _scatter(ax, xy, labels, title)
    fig.tight_layout()
    path = out_dir / "umap_scatter.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    typer.echo(f"  {path}", err=True)


def save_similarity_heatmap(sim: np.ndarray, df: pd.DataFrame, out_dir: Path):
    """Full pairwise cosine-similarity matrix, sorted for block structure."""
    sort_cols = [
        c for c in ["framing", "cluster", "sampling_config"] if c in df.columns
    ]
    order = (
        df.sort_values(sort_cols).index.tolist() if sort_cols else list(range(len(df)))
    )
    sim_sorted = sim[np.ix_(order, order)]

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(sim_sorted, cmap="RdYlBu_r", vmin=-0.1, vmax=1.0, aspect="auto")
    fig.colorbar(im, ax=ax, label="Cosine similarity")
    ax.set_title("Pairwise cosine similarity (sorted by framing / cluster)")
    ax.set_xlabel("Hypothesis index")
    ax.set_ylabel("Hypothesis index")

    # draw boundary lines between framings
    if "framing" in df.columns:
        sf = df.loc[order, "framing"].values
        changes = np.where(sf[:-1] != sf[1:])[0]
        for c in changes:
            ax.axhline(c + 0.5, color="black", linewidth=0.5, alpha=0.5)
            ax.axvline(c + 0.5, color="black", linewidth=0.5, alpha=0.5)

    path = out_dir / "similarity_heatmap.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    typer.echo(f"  {path}", err=True)


def save_cross_similarity(
    sim: np.ndarray,
    df: pd.DataFrame,
    col: str,
    out_dir: Path,
    filename: str,
):
    """Group x group mean-similarity heatmap with annotations."""
    labels, mat = cross_group_similarity(sim, df[col])

    side = max(5, len(labels) * 0.8 + 1)
    fig, ax = plt.subplots(figsize=(side, side * 0.85))
    im = ax.imshow(mat, cmap="RdYlBu_r", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, label="Mean cosine similarity")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title(f"Cross-group similarity: {col}")

    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(
                j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7,
            )
    fig.tight_layout()
    path = out_dir / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    typer.echo(f"  {path}", err=True)


def save_diversity_bars(sim: np.ndarray, df: pd.DataFrame, out_dir: Path):
    """Intra- vs inter-group similarity per framing and sampling config."""
    panels = [
        (col, title)
        for col, title in [
            ("framing", "By framing"),
            ("sampling_config", "By sampling config"),
        ]
        if col in df.columns
    ]
    if not panels:
        return

    fig, axes = plt.subplots(
        1, len(panels), figsize=(6 * len(panels), 5), squeeze=False,
    )
    for ax, (col, title) in zip(axes[0], panels):
        stats = group_similarity_stats(sim, df[col])
        x = np.arange(len(stats))
        w = 0.35
        ax.bar(x - w / 2, stats["intra_sim"], w, label="Intra-group", color="#4c72b0")
        ax.bar(x + w / 2, stats["inter_sim"], w, label="Inter-group", color="#dd8452")
        ax.set_xticks(x)
        ax.set_xticklabels(stats["group"], rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Mean cosine similarity")
        ax.set_title(title)
        ax.legend()
        ax.set_ylim(0, 1)
    fig.tight_layout()
    path = out_dir / "diversity.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    typer.echo(f"  {path}", err=True)


# ── text report ──────────────────────────────────────────────────────


def write_report(df: pd.DataFrame, sim: np.ndarray, out_dir: Path):
    lines: list[str] = []

    lines += ["=" * 70, "HYPOTHESIS ANALYSIS REPORT", "=" * 70, ""]

    # ── overview
    lines.append(f"Total hypotheses: {len(df)}")
    if "framing" in df.columns:
        lines.append(
            f"Framings ({df['framing'].nunique()}): "
            f"{sorted(df['framing'].unique())}"
        )
    if "sampling_config" in df.columns:
        lines.append(
            f"Sampling configs ({df['sampling_config'].nunique()}): "
            f"{sorted(df['sampling_config'].unique())}"
        )
    if "cluster" in df.columns:
        nc = df["cluster"].nunique() - (1 if -1 in df["cluster"].values else 0)
        nn = int((df["cluster"] == -1).sum())
        lines.append(f"Clusters: {nc}  (+ {nn} noise points)")
    lines.append("")

    # ── overall similarity
    tri = np.triu_indices_from(sim, k=1)
    upper = sim[tri]
    lines += [
        "── OVERALL PAIRWISE SIMILARITY ──",
        f"  Mean: {upper.mean():.3f}   Std: {upper.std():.3f}",
        f"  Min:  {upper.min():.3f}   Max: {upper.max():.3f}",
        "",
    ]

    # ── per-group tables
    for col, heading in [
        ("framing", "FRAMING"),
        ("sampling_config", "SAMPLING CONFIG"),
    ]:
        if col not in df.columns:
            continue
        stats = group_similarity_stats(sim, df[col])
        lines.append(f"── SIMILARITY BY {heading} ──")
        lines.append(
            f"  {'Group':28s} {'n':>4s}  {'intra':>6s}  {'inter':>6s}  {'gap':>6s}"
        )
        for _, r in stats.iterrows():
            gap = r["intra_sim"] - r["inter_sim"]
            lines.append(
                f"  {str(r['group']):28s} {r['n']:4d}  "
                f"{r['intra_sim']:6.3f}  {r['inter_sim']:6.3f}  {gap:+6.3f}"
            )
        lines.append("")

    # ── cluster summaries
    if "cluster" in df.columns:
        lines.append("── CLUSTER SUMMARIES ──")
        for cid in sorted(df["cluster"].unique()):
            label = "Noise" if cid == -1 else f"Cluster {cid}"
            grp = df[df["cluster"] == cid]
            lines.append(f"\n  {label} ({len(grp)} hypotheses):")

            # most central hypothesis
            idx = grp.index.tolist()
            if len(idx) > 1:
                sub = sim[np.ix_(idx, idx)]
                best = idx[int(sub.mean(axis=1).argmax())]
            else:
                best = idx[0]
            lines.append(
                f"    Representative: "
                f"{textwrap.shorten(df.loc[best, 'text'], 200)}"
            )
            if "framing" in grp.columns:
                lines.append(
                    f"    Framings: {grp['framing'].value_counts().to_dict()}"
                )
            if "sampling_config" in grp.columns:
                lines.append(
                    f"    Configs:  "
                    f"{grp['sampling_config'].value_counts().to_dict()}"
                )
        lines.append("")

    # ── extreme pairs
    row_i, col_i = tri
    k = min(5, len(upper))

    lines.append("── MOST SIMILAR PAIRS ──")
    top = np.argpartition(upper, -k)[-k:]
    top = top[np.argsort(upper[top])][::-1]
    for idx in top:
        i, j = row_i[idx], col_i[idx]
        lines.append(f"  sim={upper[idx]:.3f}")
        lines.append(f"    A: {textwrap.shorten(df.loc[i, 'text'], 140)}")
        lines.append(f"    B: {textwrap.shorten(df.loc[j, 'text'], 140)}")

    lines.append("")
    lines.append("── LEAST SIMILAR PAIRS ──")
    bot = np.argpartition(upper, k)[:k]
    bot = bot[np.argsort(upper[bot])]
    for idx in bot:
        i, j = row_i[idx], col_i[idx]
        lines.append(f"  sim={upper[idx]:.3f}")
        lines.append(f"    A: {textwrap.shorten(df.loc[i, 'text'], 140)}")
        lines.append(f"    B: {textwrap.shorten(df.loc[j, 'text'], 140)}")

    report = "\n".join(lines)
    path = out_dir / "report.txt"
    path.write_text(report + "\n")
    typer.echo(f"  {path}", err=True)
    typer.echo("")
    typer.echo(report)


# ── CLI ──────────────────────────────────────────────────────────────


@app.command()
def run(
    input_files: Annotated[
        list[Path], typer.Argument(help="JSONL result file(s) from batch.py / sample.py")
    ],
    output_dir: Annotated[
        Path, typer.Option("-o", help="Output directory for plots and report")
    ] = Path("analysis"),
    prompts: Annotated[
        Optional[Path],
        typer.Option(help="Original prompts JSON file (adds prompt labels)"),
    ] = None,
    embed_model: Annotated[
        str, typer.Option(help="Sentence-transformer model name")
    ] = DEFAULT_EMBED_MODEL,
    min_cluster_size: Annotated[
        int, typer.Option(help="HDBSCAN min_cluster_size")
    ] = 5,
    umap_neighbors: Annotated[
        int, typer.Option(help="UMAP n_neighbors")
    ] = 15,
):
    """Embed, cluster, and compare generated hypotheses.

    Reads JSONL files produced by batch.py or sample.py, embeds them with a
    sentence-transformer, projects to 2D, clusters, and generates a full
    analysis report with plots.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── load
    typer.echo("Loading data…", err=True)
    df = load_results(input_files)
    if prompts:
        df = attach_prompt_labels(df, prompts)
    typer.echo(f"  {len(df)} hypotheses loaded.", err=True)

    # ── embed
    typer.echo("Computing embeddings…", err=True)
    embeddings = compute_embeddings(
        df["text"].tolist(), embed_model, cache_path=output_dir / "embeddings.npz",
    )

    # ── reduce
    typer.echo("Projecting to 2D…", err=True)
    xy = reduce_2d(embeddings, n_neighbors=umap_neighbors)
    df["umap_x"] = xy[:, 0]
    df["umap_y"] = xy[:, 1]

    # ── cluster
    typer.echo("Clustering…", err=True)
    df["cluster"] = cluster(embeddings, min_cluster_size=min_cluster_size)

    # ── similarity
    typer.echo("Computing pairwise similarity…", err=True)
    sim = pairwise_cosine(embeddings)

    # ── save enriched data
    export_cols = [c for c in df.columns if c != "usage"]
    df[export_cols].to_csv(output_dir / "data.csv", index=False)
    typer.echo(f"  {output_dir / 'data.csv'}", err=True)

    # ── plots
    typer.echo("Generating plots…", err=True)
    save_scatter_grid(xy, df, output_dir)
    save_similarity_heatmap(sim, df, output_dir)
    save_diversity_bars(sim, df, output_dir)
    if "framing" in df.columns:
        save_cross_similarity(sim, df, "framing", output_dir, "cross_sim_framing.png")
    if "sampling_config" in df.columns:
        save_cross_similarity(
            sim, df, "sampling_config", output_dir, "cross_sim_config.png",
        )

    # ── report
    write_report(df, sim, output_dir)


if __name__ == "__main__":
    app()
