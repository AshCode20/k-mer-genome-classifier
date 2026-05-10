"""
╔══════════════════════════════════════════════════════════════╗
║       K-MER BASED GENOME CLASSIFICATION TOOL  v2.0          ║
║                   Built with BioPython                       ║
╠══════════════════════════════════════════════════════════════╣
║  Features:                                                   ║
║   ✓ Reads real FASTA files using Bio.SeqIO                   ║
║   ✓ User chooses the k value interactively                   ║
║   ✓ User can test new/unknown organisms                      ║
║   ✓ Generates 4 publication-quality plots                    ║
║                                                              ║
║  Usage:                                                      ║
║   python kmer_classifier_v2.py                               ║
║     --known   known_genomes.fasta                            ║
║     --labels  Bacterium_alpha:Bacteria,Archaea_alpha:Archaea ║
║     --unknown unknown_organisms.fasta                        ║
║     --k       4                                              ║
╚══════════════════════════════════════════════════════════════╝
"""

# ── Standard library ─────────────────────────────────────────
import argparse
import itertools
import math
import os
import sys
from collections import Counter

# ── Third-party ──────────────────────────────────────────────
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ── BioPython ────────────────────────────────────────────────
from Bio import SeqIO
from Bio.Seq import Seq


# ══════════════════════════════════════════════════════════════
#  COLOUR PALETTE
# ══════════════════════════════════════════════════════════════

PALETTE = {
    "bg":      "#0D1117",
    "panel":   "#161B22",
    "border":  "#30363D",
    "text":    "#C9D1D9",
    "accent":  "#58A6FF",
    "warn":    "#F0883E",
    "success": "#3FB950",
    "class_colors": [
        "#58A6FF", "#F0883E", "#3FB950",
        "#BC8CFF", "#FF7B72", "#79C0FF",
        "#D2A8FF", "#FFA657",
    ],
    "unknown": "#8B949E",
}


# ══════════════════════════════════════════════════════════════
#  SECTION 1 : FASTA FILE READING  (BioPython SeqIO)
# ══════════════════════════════════════════════════════════════

def read_fasta(filepath: str) -> dict:
    """
    Read a FASTA file using Bio.SeqIO.parse().

    Each record in the file looks like:
        >Sequence_ID  optional description
        ATCGATCGATCG...

    Returns
    -------
    dict  {sequence_id : DNA_string}
    """
    if not os.path.exists(filepath):
        print(f"\n  [ERROR] File not found: {filepath}")
        sys.exit(1)

    genomes = {}
    print(f"\n  Reading FASTA: {filepath}")

    for record in SeqIO.parse(filepath, "fasta"):
        # Convert to uppercase and strip non-DNA characters
        seq = str(record.seq).upper()
        seq = "".join(c for c in seq if c in "ACGTN")
        seq = seq.replace("N", "")          # remove ambiguous bases

        if len(seq) < 10:
            print(f"    [SKIP] {record.id}  — sequence too short ({len(seq)} bp)")
            continue

        genomes[record.id] = seq
        print(f"    [OK]   {record.id:<30}  {len(seq):>6} bp")

    if not genomes:
        print("  [ERROR] No valid sequences found in FASTA file.")
        sys.exit(1)

    return genomes


# ══════════════════════════════════════════════════════════════
#  SECTION 2 : USER INPUT — Choose k value
# ══════════════════════════════════════════════════════════════

def ask_k_value(default: int = 4) -> int:
    """
    Interactively ask the user to choose a k value.

    Recommended range:
      k=2  →     16 features  (very coarse)
      k=3  →     64 features  (coarse)
      k=4  →    256 features  (standard, good balance)
      k=5  →  1 024 features  (fine-grained)
      k=6  →  4 096 features  (very fine, slow on short seqs)
    """
    print("\n" + "─" * 60)
    print("  STEP 1 : Choose your K value")
    print("─" * 60)
    print("  k=2  →     16 features  (very coarse)")
    print("  k=3  →     64 features  (coarse)")
    print("  k=4  →    256 features  ← recommended")
    print("  k=5  →  1,024 features  (fine-grained)")
    print("  k=6  →  4,096 features  (very fine, slow)")

    while True:
        try:
            val = input(f"\n  Enter k [{default}]: ").strip()
            if val == "":
                return default
            k = int(val)
            if 2 <= k <= 8:
                print(f"  ✓  Using k = {k}  →  {4**k} possible k-mers")
                return k
            else:
                print("  Please enter a value between 2 and 8.")
        except ValueError:
            print("  Invalid input. Please enter a number.")


# ══════════════════════════════════════════════════════════════
#  SECTION 3 : USER INPUT — Provide labels for known genomes
# ══════════════════════════════════════════════════════════════

def ask_labels(known_names: list) -> dict:
    """
    Ask the user to assign a class label to each known genome.

    Example session:
        Genome: Bacterium_alpha
        Label [Bacterium_alpha]: Bacteria
        Genome: Archaea_alpha
        Label [Archaea_alpha]: Archaea
    """
    print("\n" + "─" * 60)
    print("  STEP 2 : Assign class labels to known genomes")
    print("  (Press Enter to use the sequence ID as label)")
    print("─" * 60)

    labels = {}
    for name in known_names:
        lbl = input(f"  Label for '{name}': ").strip()
        labels[name] = lbl if lbl else name
        print(f"    → {name}  ═══  {labels[name]}")

    return labels


# ══════════════════════════════════════════════════════════════
#  SECTION 4 : USER INPUT — Test a new organism on the fly
# ══════════════════════════════════════════════════════════════

def ask_new_organism() -> dict:
    """
    Allow the user to input a brand-new DNA sequence directly
    in the terminal for instant classification.

    Returns
    -------
    dict  {name : sequence}  or empty dict if user skips
    """
    print("\n" + "─" * 60)
    print("  STEP 3 : Test a new organism (optional)")
    print("─" * 60)
    answer = input("  Do you want to test a new organism? (y/n): ").strip().lower()

    if answer != "y":
        return {}

    new_organisms = {}
    while True:
        name = input("\n  Organism name: ").strip()
        if not name:
            name = f"NewOrganism_{len(new_organisms)+1}"

        print("  Paste DNA sequence (A/T/C/G only, press Enter when done):")
        seq = input("  Sequence: ").strip().upper()
        seq = "".join(c for c in seq if c in "ACGT")

        if len(seq) < 10:
            print("  [!] Sequence too short. Please enter at least 10 nucleotides.")
            continue

        new_organisms[name] = seq
        print(f"  ✓  Added '{name}'  ({len(seq)} bp)")

        again = input("  Add another organism? (y/n): ").strip().lower()
        if again != "y":
            break

    return new_organisms


# ══════════════════════════════════════════════════════════════
#  SECTION 5 : K-MER CORE FUNCTIONS
# ══════════════════════════════════════════════════════════════

def build_vocabulary(k: int) -> list:
    """All 4^k possible DNA k-mers in lexicographic order."""
    return ["".join(p) for p in itertools.product("ACGT", repeat=k)]


def extract_kmers(sequence: str, k: int) -> list:
    """Sliding window: extract every k-length substring."""
    return [sequence[i:i+k] for i in range(len(sequence) - k + 1)]


def kmer_frequency_vector(sequence: str, k: int, vocab: list) -> np.ndarray:
    """
    Normalized k-mer frequency vector.
    Each value = count(kmer) / total_kmers  → sums to 1.0
    """
    kmers  = extract_kmers(sequence, k)
    counts = Counter(kmers)
    total  = len(kmers) if kmers else 1
    return np.array([counts.get(km, 0) / total for km in vocab], dtype=float)


def build_matrix(genomes: dict, k: int, vocab: list) -> np.ndarray:
    """Build frequency matrix: shape = (n_genomes, vocab_size)."""
    return np.array([kmer_frequency_vector(seq, k, vocab)
                     for seq in genomes.values()])


# ══════════════════════════════════════════════════════════════
#  SECTION 6 : DISTANCE & SIMILARITY METRICS
# ══════════════════════════════════════════════════════════════

def euclidean_distance(v1: np.ndarray, v2: np.ndarray) -> float:
    return float(np.linalg.norm(v1 - v2))


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    return float(np.dot(v1, v2) / denom) if denom > 0 else 0.0


def pairwise_distance_matrix(matrix: np.ndarray) -> np.ndarray:
    return squareform(pdist(matrix, metric="euclidean"))


# ══════════════════════════════════════════════════════════════
#  SECTION 7 : CLASSIFICATION — Nearest Centroid
# ══════════════════════════════════════════════════════════════

def compute_centroids(matrix: np.ndarray,
                      names: list, labels: dict) -> dict:
    """Mean frequency vector per class."""
    classes = sorted(set(labels.values()))
    return {
        cls: matrix[[i for i, n in enumerate(names)
                     if labels[n] == cls]].mean(axis=0)
        for cls in classes
    }


def classify(freq_vector: np.ndarray, centroids: dict) -> tuple:
    """
    Return (predicted_class, distance, all_distances_dict).
    Nearest centroid = predicted class.
    """
    dists = {cls: euclidean_distance(freq_vector, c)
             for cls, c in centroids.items()}
    pred  = min(dists, key=dists.get)
    return pred, dists[pred], dists


def shannon_entropy(freq_vector: np.ndarray) -> float:
    """Diversity of k-mer distribution in bits."""
    return -sum(p * math.log2(p) for p in freq_vector if p > 0)


def gc_content(seq: str) -> float:
    """GC% using BioPython Seq object."""
    s = Seq(seq.upper())
    return sum(s.count(b) for b in "GC") / len(s) * 100


# ══════════════════════════════════════════════════════════════
#  SECTION 8 : VISUALISATION  (4 plots)
# ══════════════════════════════════════════════════════════════

def _style(ax, title=""):
    ax.set_facecolor(PALETTE["panel"])
    ax.tick_params(colors=PALETTE["text"], labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor(PALETTE["border"])
    if title:
        ax.set_title(title, color=PALETTE["accent"],
                     fontsize=10, fontweight="bold", pad=9)
    ax.xaxis.label.set_color(PALETTE["text"])
    ax.yaxis.label.set_color(PALETTE["text"])


def make_class_color_map(labels: dict) -> dict:
    classes = sorted(set(labels.values()))
    return {cls: PALETTE["class_colors"][i % len(PALETTE["class_colors"])]
            for i, cls in enumerate(classes)}


def plot_results(known_fm, unknown_fm,
                 known_names, unknown_names,
                 labels, k, output_dir):
    """
    Generate and save 4 visualisation plots:
      Plot 1 — K-mer Frequency Heatmap
      Plot 2 — Hierarchical Clustering Dendrogram
      Plot 3 — PCA Scatter (known + unknown)
      Plot 4 — Pairwise Distance Matrix
    """
    os.makedirs(output_dir, exist_ok=True)
    cls_colors   = make_class_color_map(labels)
    n_known      = len(known_names)
    all_names    = known_names + unknown_names
    all_labels   = {**labels, **{n: "Unknown" for n in unknown_names}}
    all_fm       = np.vstack([known_fm, unknown_fm]) if len(unknown_fm) else known_fm

    fig = plt.figure(figsize=(20, 15), facecolor=PALETTE["bg"])
    fig.suptitle(
        f"K-mer Genome Classification  ·  k={k}  ·  feature space = 4^{k} = {4**k}",
        color=PALETTE["text"], fontsize=15, fontweight="bold", y=0.98
    )
    gs = GridSpec(2, 2, figure=fig,
                  hspace=0.40, wspace=0.32,
                  left=0.07, right=0.97, top=0.93, bottom=0.07)

    # ── Plot 1 : K-mer Frequency Heatmap ─────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    _style(ax1, "① K-mer Frequency Heatmap  (top variable k-mers)")

    n_show = min(80, known_fm.shape[1])
    top_idx = np.argsort(known_fm.var(axis=0))[-n_show:]
    im1 = ax1.imshow(known_fm[:, top_idx],
                     aspect="auto", cmap="inferno", interpolation="nearest")
    ax1.set_yticks(range(n_known))
    ax1.set_yticklabels(known_names, fontsize=7.5)
    ax1.set_xlabel(f"Top {n_show} most variable k-mers")
    cb1 = fig.colorbar(im1, ax=ax1, fraction=0.03, pad=0.02)
    cb1.ax.tick_params(colors=PALETTE["text"])
    cb1.set_label("Relative frequency", color=PALETTE["text"], fontsize=8)

    for lbl in ax1.get_yticklabels():
        name  = lbl.get_text()
        color = cls_colors.get(labels.get(name, ""), PALETTE["text"])
        lbl.set_color(color)

    # ── Plot 2 : Dendrogram ───────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    _style(ax2, "② Hierarchical Clustering Dendrogram  (Ward linkage)")

    Z  = linkage(known_fm, method="ward")
    dn = dendrogram(Z, labels=known_names, orientation="right",
                    ax=ax2,
                    link_color_func=lambda _: PALETTE["accent"])
    ax2.set_facecolor(PALETTE["panel"])
    for sp in ax2.spines.values():
        sp.set_edgecolor(PALETTE["border"])
    ax2.tick_params(colors=PALETTE["text"])

    for lbl in ax2.get_yticklabels():
        name  = lbl.get_text()
        color = cls_colors.get(labels.get(name, ""), PALETTE["text"])
        lbl.set_color(color)
        lbl.set_fontsize(8)

    # ── Plot 3 : PCA Scatter ──────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    _style(ax3, "③ PCA Projection  (known + unknowns)")

    scaled = StandardScaler().fit_transform(all_fm)
    pca    = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(scaled)

    seen_classes = set()
    for i, name in enumerate(all_names):
        cls    = all_labels.get(name, "Unknown")
        color  = cls_colors.get(cls, PALETTE["unknown"])
        marker = "D" if cls == "Unknown" else "o"
        size   = 130   if cls == "Unknown" else 90
        edge   = "white"
        lw     = 0.8

        label_kwarg = cls if cls not in seen_classes else "_nolegend_"
        seen_classes.add(cls)
        ax3.scatter(coords[i, 0], coords[i, 1],
                    color=color, edgecolors=edge, linewidths=lw,
                    s=size, marker=marker,
                    label=label_kwarg, zorder=3)
        ax3.annotate(name, (coords[i, 0], coords[i, 1]),
                     textcoords="offset points", xytext=(7, 4),
                     fontsize=7, color=PALETTE["text"])

    ax3.axhline(0, color=PALETTE["border"], lw=0.6, zorder=1)
    ax3.axvline(0, color=PALETTE["border"], lw=0.6, zorder=1)
    ax3.set_xlabel(f"PC1  ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax3.set_ylabel(f"PC2  ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax3.legend(facecolor=PALETTE["bg"], labelcolor=PALETTE["text"],
               fontsize=8, framealpha=0.8)

    # ── Plot 4 : Distance Matrix ──────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    _style(ax4, "④ Pairwise Euclidean Distance Matrix")

    dist_mat = pairwise_distance_matrix(known_fm)
    im4      = ax4.imshow(dist_mat, cmap="YlOrRd",
                           aspect="auto", interpolation="nearest")
    ax4.set_xticks(range(n_known))
    ax4.set_yticks(range(n_known))
    ax4.set_xticklabels(known_names, rotation=45, ha="right", fontsize=7.5)
    ax4.set_yticklabels(known_names, fontsize=7.5)

    for i in range(n_known):
        for j in range(n_known):
            val   = dist_mat[i, j]
            color = "white" if val > dist_mat.max() * 0.5 else "#111"
            ax4.text(j, i, f"{val:.3f}", ha="center", va="center",
                     fontsize=6.5, color=color)

    cb4 = fig.colorbar(im4, ax=ax4, fraction=0.03, pad=0.02)
    cb4.ax.tick_params(colors=PALETTE["text"])
    cb4.set_label("Euclidean distance", color=PALETTE["text"], fontsize=8)

    for lbl in ax4.get_xticklabels():
        name  = lbl.get_text()
        color = cls_colors.get(labels.get(name, ""), PALETTE["text"])
        lbl.set_color(color)
    for lbl in ax4.get_yticklabels():
        name  = lbl.get_text()
        color = cls_colors.get(labels.get(name, ""), PALETTE["text"])
        lbl.set_color(color)

    # ── Save ──────────────────────────────────────────────
    out = os.path.join(output_dir, f"kmer_classification_k{k}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"\n  ✓  Plot saved → {out}")
    return out


# ══════════════════════════════════════════════════════════════
#  SECTION 9 : CLASSIFICATION REPORT
# ══════════════════════════════════════════════════════════════

def print_report(name, seq, fv, centroids, cls_colors):
    pred, best_dist, all_dists = classify(fv, centroids)
    gc  = gc_content(seq)
    ent = shannon_entropy(fv)

    print(f"\n  ┌─ {name} {'─'*(45-len(name))}┐")
    print(f"  │  Length   : {len(seq)} bp")
    print(f"  │  GC       : {gc:.1f}%")
    print(f"  │  Entropy  : {ent:.4f} bits")
    print(f"  │  ── Centroid Distances ──────────────────────────")
    for cls in sorted(all_dists):
        d      = all_dists[cls]
        marker = "  ◀ PREDICTED" if cls == pred else ""
        print(f"  │    {cls:<20}  {d:.6f}{marker}")
    print(f"  │")
    print(f"  │  CLASSIFICATION : {pred}")
    print(f"  └{'─'*50}┘")
    return pred


# ══════════════════════════════════════════════════════════════
#  SECTION 10 : ARGUMENT PARSER  (CLI interface)
# ══════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="K-mer Based Genome Classification Tool",
        formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument("--known",   required=False,
                   help="FASTA file of known/training genomes\n"
                        "  e.g.  --known known_genomes.fasta")
    p.add_argument("--unknown", required=False, default=None,
                   help="FASTA file of unknown genomes to classify\n"
                        "  e.g.  --unknown unknown_organisms.fasta")
    p.add_argument("--labels",  required=False, default=None,
                   help="Comma-separated ID:Label pairs\n"
                        "  e.g.  --labels Bacterium_alpha:Bacteria,Archaea_alpha:Archaea")
    p.add_argument("--k",       required=False, type=int, default=None,
                   help="K-mer size (2-8). Prompted interactively if omitted.")
    p.add_argument("--out",     required=False, default="output_plots",
                   help="Output directory for plots (default: output_plots)")
    return p.parse_args()


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

def main():
    print("\n" + "═"*60)
    print("   K-MER BASED GENOME CLASSIFICATION TOOL  v2.0")
    print("   Powered by BioPython + NumPy + scikit-learn")
    print("═"*60)

    args = parse_args()

    # ── A : Load known genomes from FASTA ─────────────────
    known_file = args.known or input(
        "\n  Path to KNOWN genomes FASTA file: ").strip()
    known_genomes = read_fasta(known_file)
    known_names   = list(known_genomes.keys())

    # ── B : Assign labels ─────────────────────────────────
    if args.labels:
        # Parse  "ID:Label,ID2:Label2" from command line
        labels = {}
        for pair in args.labels.split(","):
            seq_id, lbl = pair.strip().split(":")
            labels[seq_id.strip()] = lbl.strip()
        # Fill any missing
        for name in known_names:
            if name not in labels:
                labels[name] = name
        print("\n  Labels loaded from --labels argument:")
        for n, l in labels.items():
            print(f"    {n:<30} → {l}")
    else:
        labels = ask_labels(known_names)

    # ── C : Choose k ──────────────────────────────────────
    k = args.k if args.k else ask_k_value(default=4)

    # ── D : Load unknown genomes ───────────────────────────
    unknown_genomes = {}
    if args.unknown:
        unknown_genomes = read_fasta(args.unknown)
    else:
        unk_path = input(
            "\n  Path to UNKNOWN genomes FASTA (or press Enter to skip): ").strip()
        if unk_path:
            unknown_genomes = read_fasta(unk_path)

    # ── E : Add new organism typed by user ─────────────────
    new_organisms = ask_new_organism()
    unknown_genomes.update(new_organisms)

    unknown_names = list(unknown_genomes.keys())

    # ── F : Build vocabulary & frequency matrices ──────────
    print("\n" + "─"*60)
    print(f"  Building k-mer vocabulary  (k={k}, {4**k} possible k-mers)")
    vocab    = build_vocabulary(k)
    known_fm = build_matrix(known_genomes, k, vocab)

    unknown_fm = (build_matrix(unknown_genomes, k, vocab)
                  if unknown_genomes
                  else np.empty((0, len(vocab))))

    # ── G : GC content & entropy for known genomes ─────────
    print("\n" + "─"*60)
    print("  Known Genome Statistics")
    print("─"*60)
    print(f"  {'Name':<28}  {'Class':<15}  {'GC%':>6}  {'Entropy':>8}  {'Length':>8}")
    print(f"  {'─'*28}  {'─'*15}  {'─'*6}  {'─'*8}  {'─'*8}")
    for name, seq in known_genomes.items():
        fv  = kmer_frequency_vector(seq, k, vocab)
        gc  = gc_content(seq)
        ent = shannon_entropy(fv)
        cls = labels.get(name, "?")
        print(f"  {name:<28}  {cls:<15}  {gc:>5.1f}%  {ent:>8.4f}  {len(seq):>8}")

    # ── H : Pairwise distance matrix ───────────────────────
    dist_mat = pairwise_distance_matrix(known_fm)
    print("\n" + "─"*60)
    print("  Pairwise Euclidean Distance Matrix")
    print("─"*60)
    header = "".join(f"{n[:9]:>11}" for n in known_names)
    print(f"  {'':24}{header}")
    for i, name in enumerate(known_names):
        row = "".join(f"{dist_mat[i,j]:11.5f}" for j in range(len(known_names)))
        print(f"  {name:<24}{row}")

    # ── I : Classify unknowns ──────────────────────────────
    centroids  = compute_centroids(known_fm, known_names, labels)
    cls_colors = make_class_color_map(labels)

    if unknown_genomes:
        print("\n" + "─"*60)
        print("  CLASSIFICATION RESULTS")
        print("─"*60)
        for i, (name, seq) in enumerate(unknown_genomes.items()):
            fv = unknown_fm[i]
            print_report(name, seq, fv, centroids, cls_colors)

    # ── J : Generate plots ─────────────────────────────────
    if len(known_names) >= 2:
        print("\n" + "─"*60)
        print("  Generating visualisation plots...")
        out_path = plot_results(
            known_fm, unknown_fm,
            known_names, unknown_names,
            labels, k, args.out
        )
    else:
        print("\n  [!] Need at least 2 known genomes for plots.")
        out_path = None

    print("\n" + "═"*60)
    print("   PIPELINE COMPLETE")
    print("═"*60 + "\n")
    return out_path


if __name__ == "__main__":
    main()
