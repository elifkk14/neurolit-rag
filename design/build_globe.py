"""Build the globe: every abstract becomes a point on a sphere, placed by meaning.

1. Each article's embedding = mean of its chunks' 384-number vectors, normalised.
2. UMAP reduces the 384 numbers to 3 while keeping neighbours close.
3. Each 3D point is pushed onto the unit sphere (centred, then divided by its length).
4. KMeans splits the sphere into 12 regions. The labels were written by hand from each region's
   most distinctive title words (frequent in the region, rare in the corpus). KMeans numbers its
   regions arbitrarily, so each label is matched to the region whose top words share the most
   with the label's keywords. The script prints the match: check it by eye after a rebuild.
   The label sits at the region's mean direction.

Not reproducible bit for bit. Rebuilt after 12 abstracts were re-embedded, UMAP produced a
different but equally valid layout (points moved 18 deg on median) and some regions split
differently. app/static/globe.json is the layout the page was designed on; rebuild it only on
purpose, then re-check the labels and the camera.

How well does the sphere keep neighbours? For each abstract, the median angle to its 5 nearest
neighbours (by meaning) is printed. It is small, but a few neighbours land far away: three
dimensions cannot hold everything 384 do, and the page says so when it happens.

Output: app/static/globe.json  {"docs": [{pmid, p: [x, y, z], year, title}], "labels": [...]}

  pip install umap-learn scikit-learn
  python -m design.build_globe            # writes app/static/globe.json
  python -m design.build_globe --out /tmp/globe.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from app.config import DATABASE_URL

OUT = Path(__file__).resolve().parent.parent / "app" / "static" / "globe.json"

SQL = """
SELECT d.pmid, d.title, d.year, avg(c.embedding) AS emb
FROM documents d JOIN chunks c USING (pmid)
GROUP BY d.pmid, d.title, d.year
ORDER BY d.pmid
"""

# Hand-written labels and the title words that identify their region.
LABELS = {
    "Animal models": ["mouse", "mice", "model", "transgenic", "rats"],
    "Functional connectivity": ["connectivity", "functional", "network", "resting-state"],
    "Hippocampal volume": ["hippocampal", "volume", "segmentation", "volumetry"],
    "Diffusion and microstructure": ["diffusion", "microstructure", "tensor", "white"],
    "Machine learning diagnosis": ["learning", "deep", "classification", "prediction"],
    "Fluid and blood biomarkers": ["plasma", "fluid", "csf", "cerebrospinal", "p-tau"],
    "Amyloid PET": ["amyloid", "positron", "emission", "tomography"],
    "Symptoms, sleep and risk": ["sleep", "symptoms", "depression", "neuropsychiatric"],
    "Cortical atrophy and FTD": ["frontotemporal", "posterior", "cortical", "atrophy"],
    "Blood flow and vessels": ["blood", "flow", "perivascular", "arterial", "cerebral"],
    "White matter lesions": ["hyperintensities", "hyperintensity", "microbleeds", "lesions"],
    "Familial Alzheimer's": ["familial", "autosomal", "dominant", "apoe", "genetic"],
}

STOP = set(
    "the of and in with a an for to on by from at as is are using based study patients disease "
    "alzheimer alzheimer's ad mild cognitive impairment mci brain imaging mri pet analysis associated "
    "between versus vs among into its their or not via older adults individuals cohort".split()
)


def title_words(title: str) -> list[str]:
    return [w for w in re.findall(r"[a-z][a-z\-]+", title.lower()) if w not in STOP and len(w) > 2]


def to_sphere(points: np.ndarray) -> np.ndarray:
    centred = points - points.mean(0)
    return centred / np.linalg.norm(centred, axis=1, keepdims=True)


def distinctive_words(titles: list[str], labels: np.ndarray, top: int = 6) -> list[list[str]]:
    df = Counter(w for t in titles for w in set(title_words(t)))
    out = []
    for c in range(labels.max() + 1):
        idx = np.where(labels == c)[0]
        tf = Counter(w for i in idx for w in set(title_words(titles[i])))
        score = {w: (n / len(idx)) * np.log(len(titles) / df[w]) for w, n in tf.items() if n >= 5}
        out.append(sorted(score, key=score.get, reverse=True)[:top])
    return out


def match_labels(region_words: list[list[str]]) -> list[str]:
    """Give each region the label whose keywords best overlap its top words (one label each)."""
    from scipy.optimize import linear_sum_assignment

    names = list(LABELS)
    overlap = np.array(
        [[sum(w in words for w in LABELS[n]) for n in names] for words in region_words], dtype=float
    )
    rows, cols = linear_sum_assignment(-overlap)
    return [names[c] for _, c in sorted(zip(rows, cols, strict=True))]


def neighbour_angles(vecs: np.ndarray, sphere: np.ndarray, k: int = 5) -> np.ndarray:
    """Angle in degrees on the sphere to each abstract's k nearest neighbours by meaning."""
    from sklearn.neighbors import NearestNeighbors

    nn = (
        NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(vecs).kneighbors(vecs, return_distance=False)
    )
    cos = np.einsum("ij,ikj->ik", sphere, sphere[nn[:, 1:]])
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def main() -> None:
    import umap
    from sklearn.cluster import KMeans

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        rows = conn.execute(SQL).fetchall()
    pmids = [r[0] for r in rows]
    titles = [r[1] for r in rows]
    vecs = np.array([np.asarray(r[3], dtype=np.float32) for r in rows])
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    reduced = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42)
    sphere = to_sphere(reduced.fit_transform(vecs))
    regions = KMeans(len(LABELS), random_state=0, n_init=10).fit_predict(sphere)

    region_words = distinctive_words(titles, regions, top=20)
    names = match_labels(region_words)
    for c, words in enumerate(region_words):
        print(f"{c:2} {names[c]:30} {int((regions == c).sum()):4}  {', '.join(words[:8])}")
    ang = neighbour_angles(vecs, sphere)
    print(
        f"angle to the 5 nearest by meaning: median {np.median(ang):.1f} deg, "
        f"farthest of the 5 at the 90th percentile {np.percentile(ang.max(1), 90):.1f} deg"
    )

    labels = []
    for c, name in enumerate(names):
        v = sphere[regions == c].mean(0)
        v /= np.linalg.norm(v)
        labels.append({"text": name, "p": [round(float(x), 4) for x in v], "n": int((regions == c).sum())})
    docs = [
        {"pmid": p, "p": [round(float(x), 4) for x in sphere[i]], "year": rows[i][2], "title": titles[i]}
        for i, p in enumerate(pmids)
    ]
    args.out.write_text(
        json.dumps({"docs": docs, "labels": labels}, separators=(",", ":"), ensure_ascii=False)
    )
    print(f"{len(docs)} abstracts -> {args.out} ({args.out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
