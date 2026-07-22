import json, math

base = "/Users/amanchandrah/Documents/TDS W2/Week 4/ann_index_recall_latency"
rules = json.load(open(f"{base}/index_rules.json"))
centroids = json.load(open(f"{base}/centroids.json"))
items = [json.loads(l) for l in open(f"{base}/items.jsonl")]
queries = json.load(open(f"{base}/queries.json"))

top_k = rules["top_k"]

def cosine(a, b):
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(x*x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot/(na*nb)

# assign items to nearest centroid
inverted = {c["centroid_id"]: [] for c in centroids}
for it in items:
    best_sim = -2.0
    best_cid = None
    for c in centroids:
        sim = cosine(it["embedding"], c["embedding"])
        if sim > best_sim or (sim == best_sim and (best_cid is None or c["centroid_id"] < best_cid)):
            best_sim = sim
            best_cid = c["centroid_id"]
    inverted[best_cid].append(it)

result = {}
for q in queries:
    # rank centroids by similarity to query
    csims = []
    for c in centroids:
        sim = cosine(q["embedding"], c["embedding"])
        csims.append((sim, c["centroid_id"]))
    csims.sort(key=lambda x: (-x[0], x[1]))
    probed = [cid for _, cid in csims[:q["nprobe"]]]

    candidates = []
    for cid in probed:
        candidates.extend(inverted[cid])

    scored = []
    for it in candidates:
        sim = cosine(q["embedding"], it["embedding"])
        scored.append((sim, it["item_id"]))
    scored.sort(key=lambda x: (-x[0], x[1]))
    result[q["query_id"]] = [iid for _, iid in scored[:top_k]]

with open(f"{base}/answer.json", "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps(dict(list(result.items())[:3]), indent=2))
print("total:", len(result))
