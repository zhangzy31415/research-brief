import os
import json
import datetime
import urllib.parse
import xml.etree.ElementTree as ET
import requests
from openai import OpenAI

# 模型配置：
# - 留空 LLM_BASE_URL：默认走 Gemini 原生接口，并自动发现最新可用的 flash 模型
# - 如需指定特定模型，可在 Secrets 中设置 LLM_MODEL
# - 以后想换 DeepSeek / OpenAI 时，在 Secrets 里填上 LLM_BASE_URL 和 LLM_MODEL 即可
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").strip()
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "").strip()

PINNED_PATH = "data/pinned.json"


def load_files():
    with open("config/keywords.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open("config/my_research.md", "r", encoding="utf-8") as f:
        research_brain = f.read()
    with open("data/papers.json", "r", encoding="utf-8") as f:
        db = json.load(f)

    # 读取用户手动加入关系网的论文 ID 列表（若文件不存在则默认为空列表）
    if os.path.exists(PINNED_PATH):
        with open(PINNED_PATH, "r", encoding="utf-8") as f:
            pinned_ids = set(json.load(f))
    else:
        pinned_ids = set()
        os.makedirs("data", exist_ok=True)
        with open(PINNED_PATH, "w", encoding="utf-8") as f:
            json.dump([], f, ensure_ascii=False, indent=2)

    db.setdefault("papers", [])
    db.setdefault("edges", [])
    return cfg, research_brain, db, pinned_ids


def cleanup_old_unpinned(db, pinned_ids, retention_days=14):
    """清理未加入关系网且超过保留天数的旧论文，并同步清理孤立连线"""
    today = datetime.date.today()
    kept_papers = []
    removed_count = 0

    for p in db["papers"]:
        if p["id"] in pinned_ids:
            kept_papers.append(p)
            continue
        date_str = p.get("date_added", today.isoformat())
        try:
            added_date = datetime.date.fromisoformat(date_str)
            age_days = (today - added_date).days
        except ValueError:
            age_days = 0

        if age_days <= retention_days:
            kept_papers.append(p)
        else:
            removed_count += 1

    kept_ids = {p["id"] for p in kept_papers}
    db["papers"] = kept_papers
    db["edges"] = [
        e for e in db["edges"]
        if e.get("source") in kept_ids and e.get("target") in kept_ids
    ]
    if removed_count > 0:
        print(f"Cleaned up {removed_count} expired unpinned papers (>{retention_days} days).")


def fetch_arxiv(keywords, categories=None, bucket="active_matter", limit=10):
    results = []
    kw_query = " OR ".join([f'all:"{k}"' for k in keywords[:5]])
    if categories:
        cat_query = " OR ".join([f"cat:{c}" for c in categories])
        query = f"({cat_query}) AND ({kw_query})"
    else:
        query = kw_query

    url = (
        f"http://export.arxiv.org/api/query?search_query={urllib.parse.quote(query)}"
        f"&sortBy=submittedDate&sortOrder=descending&max_results={limit}"
    )
    try:
        r = requests.get(url, timeout=20)
        root = ET.fromstring(r.text)
        ns = {"a": "http://www.w3.org/2005/Atom"}
        for entry in root.findall("a:entry", ns):
            title = entry.find("a:title", ns).text.strip().replace("\n", " ")
            abstract = entry.find("a:summary", ns).text.strip().replace("\n", " ")
            link = entry.find("a:id", ns).text.strip()
            authors = [a.find("a:name", ns).text for a in entry.findall("a:author", ns)]
            year = int(entry.find("a:published", ns).text[:4])
            results.append({
                "id": link.split("/")[-1],
                "title": title,
                "authors": f"{authors[0]} et al." if len(authors) > 1 else (authors[0] if authors else "Unknown"),
                "year": year,
                "venue": "arXiv",
                "url": link,
                "bucket": bucket,
                "abstract": abstract[:1000]
            })
    except Exception as e:
        print(f"arXiv fetch error ({bucket}):", e)
    return results


def fetch_openalex(keywords, bucket="active_matter", limit=6):
    results = []
    per_kw = max(2, limit // max(1, min(3, len(keywords))))
    for kw in keywords[:3]:
        url = (
            f"https://api.openalex.org/works?search={urllib.parse.quote(kw)}"
            f"&sort=publication_date:desc&per-page={per_kw}"
        )
        try:
            r = requests.get(url, timeout=20).json()
            for w in r.get("results", []):
                inv_idx = w.get("abstract_inverted_index")
                if not inv_idx:
                    continue
                words = sorted([(pos, word) for word, positions in inv_idx.items() for pos in positions])
                abstract = " ".join(word for _, word in words)
                authors = [a["author"]["display_name"] for a in w.get("authorships", [])]
                venue = (w.get("primary_location") or {}).get("source", {}) or {}
                results.append({
                    "id": w["id"].split("/")[-1],
                    "title": w.get("title", ""),
                    "authors": f"{authors[0]} et al." if len(authors) > 1 else (authors[0] if authors else "Unknown"),
                    "year": w.get("publication_year") or datetime.date.today().year,
                    "venue": venue.get("display_name") or "OpenAlex",
                    "url": w.get("doi") or w.get("id"),
                    "bucket": bucket,
                    "abstract": abstract[:1000]
                })
        except Exception as e:
            print(f"OpenAlex fetch error ({bucket}):", e)
    return results


def fetch_biorxiv(keywords, days=10, limit=8):
    """仅保留 Biophysics / Systems Biology 或命中物理生物关键词的 bioRxiv 预印本"""
    results = []
    end = datetime.date.today()
    start = end - datetime.timedelta(days=days)
    url = f"https://api.biorxiv.org/details/biorxiv/{start}/{end}/0"
    kw_tokens = [k.lower() for k in keywords] + [
        "quorum sensing", "collective", "motility", "phase separation",
        "oscillation", "wave", "pattern", "mechanics", "active"
    ]
    allowed_cats = {"biophysics", "systems biology", "bioengineering"}

    try:
        r = requests.get(url, timeout=25).json()
        for item in r.get("collection", []):
            cat = (item.get("category") or "").lower()
            text = f"{item.get('title', '')} {item.get('abstract', '')}".lower()
            if cat not in allowed_cats and not any(tok in text for tok in kw_tokens):
                continue
            results.append({
                "id": "biorxiv-" + item.get("doi", "").split("/")[-1],
                "title": item.get("title", ""),
                "authors": item.get("authors", "").split(";")[0] + " et al.",
                "year": end.year,
                "venue": f"bioRxiv ({item.get('category', 'Biophysics')})",
                "url": f"https://doi.org/{item.get('doi')}",
                "bucket": "biophysics",
                "abstract": item.get("abstract", "")[:1000]
            })
            if len(results) >= limit:
                break
    except Exception as e:
        print("bioRxiv fetch error:", e)
    return results


def get_available_gemini_models():
    """自动查询当前 API Key 可用的 Gemini 模型，优先按最新版本排列 flash 模型"""
    if LLM_MODEL:
        return [LLM_MODEL]

    url = "https://generativelanguage.googleapis.com/v1beta/models"
    headers = {"x-goog-api-key": LLM_API_KEY}
    r = requests.get(url, headers=headers, timeout=20)
    r.raise_for_status()

    excluded = ("image", "tts", "audio", "embedding", "veo", "imagen", "robotics", "computer-use")
    flash_models, other_models = [], []

    for m in r.json().get("models", []):
        name = m.get("name", "").replace("models/", "")
        methods = m.get("supportedGenerationMethods", [])
        if "generateContent" not in methods or not name.startswith("gemini-"):
            continue
        if any(bad in name.lower() for bad in excluded):
            continue
        if "flash" in name.lower():
            flash_models.append(name)
        else:
            other_models.append(name)

    flash_models.sort(reverse=True)
    other_models.sort(reverse=True)
    return flash_models + other_models


def analyze_with_llm(candidates, research_brain, network_papers, cfg):
    max_pick = cfg.get("max_papers_per_day", 5)
    quotas = cfg.get("quotas", {
        "active_matter": 2,
        "soft_matter_other": 1,
        "biophysics": 1,
        "physics_hotspots": 1
    })
    clusters = cfg.get("clusters", [
        "Active Matter & ABP",
        "MIPS & Phase Separation",
        "Quorum Sensing & Non-Reciprocal",
        "Waves, Oscillations & Patterns",
        "Biophysics (Phys-Relevant)",
        "Other Physics Hotspots"
    ])

    existing_brief = [
        {"id": p["id"], "title": p["title"], "cluster": p.get("cluster", ""), "tags": p.get("tags", [])}
        for p in network_papers[-40:]
    ]

    prompt = f"""
你是用户的专属科研助手（用户是物理系 PhD，核心方向为软物质、Active Matter、多组分 ABP + Quorum Sensing + MIPS/相分离/行波）。
请阅读【用户研究档案】和【候选论文列表】，严格按照配额挑选出最值得关注的 {max_pick} 篇新论文。

【严格配额要求（共 {max_pick} 篇）】
- active_matter（活性物质核心）：{quotas.get("active_matter", 2)} 篇
- soft_matter_other（广义软物质：相分离、图案形成、胶体/非互易等）：{quotas.get("soft_matter_other", 1)} 篇
- biophysics（物理强相关的生物物理）：{quotas.get("biophysics", 1)} 篇
- physics_hotspots（其他物理前沿热点，如非平衡统计物理、拓扑缺陷/Skyrmion等）：{quotas.get("physics_hotspots", 1)} 篇

【反纯生物过滤铁律】
对于 biophysics 类候选论文，如果只涉及纯分子通路、基因表达、免疫防御、临床医学或纯生化实验，缺乏定量物理模型、集体动力学、力学或相变机制，直接淘汰！只选与物理建模或集体行为高度相关的生物物理文章。

【聚类标签（每篇必须且只能从以下列表中选 1 个作为 cluster）】
{json.dumps(clusters, ensure_ascii=False)}

【用户研究档案】
{research_brain}

【用户当前关系网中的文献（用于建立高质量关联连线，仅在真正存在机制关联时才连线，最多 2 条）】
{json.dumps(existing_brief, ensure_ascii=False)}

【候选论文】
{json.dumps(candidates, ensure_ascii=False)}

请严格输出合法的 JSON，格式如下（不要包含 Markdown 代码块标记）：
{{
  "selected": [
    {{
      "id": "候选论文的id",
      "category": "active_matter | soft_matter_other | biophysics | physics_hotspots",
      "cluster": "必须严格等于上方聚类标签列表中的某一项",
      "score": 90,
      "tags": ["标签1", "标签2", "标签3"],
      "summary": "中文一句话看懂这篇论文做了什么、核心物理机制和结论是什么",
      "connection": "中文说明它与用户 Active Matter / Binary ABP / QS / MIPS / 拓扑动力学等方向的关联或启发",
      "related_ids": [
        {{"target_id": "关系网文献中的某个id", "label": "简短说明两篇的机制关联"}}
      ]
    }}
  ]
}}
"""
    if not LLM_BASE_URL:
        models = get_available_gemini_models()
        if not models:
            raise RuntimeError("未查询到可用的 Gemini 模型，请检查 API Key 权限。")

        headers = {"Content-Type": "application/json", "x-goog-api-key": LLM_API_KEY}
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json"}
        }
        last_err = None
        for model_name in models[:6]:
            print(f"Trying Gemini model: {model_name}")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            try:
                r = requests.post(url, headers=headers, json=payload, timeout=60)
                if r.status_code in (404, 429):
                    print(f"Model {model_name} unavailable ({r.status_code}), trying next...")
                    last_err = r.text
                    continue
                r.raise_for_status()
                text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                print(f"Success with model: {model_name}")
                return json.loads(text)
            except Exception as e:
                print(f"Model {model_name} failed: {e}")
                last_err = e
        raise RuntimeError(f"所有候选 Gemini 模型均调用失败，最后错误: {last_err}")

    client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
    resp = client.chat.completions.create(
        model=LLM_MODEL or "deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"}
    )
    return json.loads(resp.choices[0].message.content)


def main():
    if not LLM_API_KEY:
        raise RuntimeError("请先在 GitHub Secrets 中设置 LLM_API_KEY")

    cfg, research_brain, db, pinned_ids = load_files()

    # 1. 先按策略清理未加入关系网的过期论文
    retention_days = cfg.get("unpinned_retention_days", 14)
    cleanup_old_unpinned(db, pinned_ids, retention_days=retention_days)

    existing_ids = {p["id"] for p in db["papers"]}

    # 2. 按四个领域分桶抓取候选文献
    groups = cfg.get("keyword_groups")
    raw = []
    if groups:
        raw += fetch_arxiv(groups.get("active_matter", []), ["cond-mat.soft", "cond-mat.stat-mech"], "active_matter", limit=12)
        raw += fetch_openalex(groups.get("active_matter", []), "active_matter", limit=6)

        raw += fetch_arxiv(groups.get("soft_matter_other", []), ["cond-mat.soft", "cond-mat.stat-mech"], "soft_matter_other", limit=8)
        raw += fetch_openalex(groups.get("soft_matter_other", []), "soft_matter_other", limit=4)

        raw += fetch_arxiv(groups.get("biophysics", []), ["physics.bio-ph", "q-bio.CB"], "biophysics", limit=6)
        raw += fetch_biorxiv(groups.get("biophysics", []), days=10, limit=6)

        raw += fetch_arxiv(groups.get("physics_hotspots", []), ["cond-mat.stat-mech", "cond-mat.mes-hall", "cond-mat.mtrl-sci"], "physics_hotspots", limit=8)
    else:
        # 兼容旧版 keywords.json
        kws = cfg.get("keywords", [])
        raw = fetch_arxiv(kws, limit=12) + fetch_openalex(kws, limit=10) + fetch_biorxiv(kws, limit=6)

    # 去重
    seen = set(existing_ids)
    candidates = []
    for p in raw:
        if p["id"] and p["id"] not in seen and p["title"]:
            seen.add(p["id"])
            candidates.append(p)
    candidates = candidates[:32]

    if not candidates:
        print("No new candidates found.")
        return

    # 优先将已加入关系网（pinned）的文献传给 LLM 建立连线
    network_papers = [p for p in db["papers"] if p["id"] in pinned_ids]
    if not network_papers:
        network_papers = db["papers"][-20:]

    res = analyze_with_llm(candidates, research_brain, network_papers, cfg)
    cand_map = {c["id"]: c for c in candidates}
    today = datetime.date.today().isoformat()

    added_count = 0
    for item in res.get("selected", []):
        c = cand_map.get(item["id"])
        if not c:
            continue
        db["papers"].append({
            "id": c["id"],
            "title": c["title"],
            "authors": c["authors"],
            "year": c["year"],
            "venue": c["venue"],
            "url": c["url"],
            "date_added": today,
            "category": item.get("category", c.get("bucket", "active_matter")),
            "cluster": item.get("cluster", "Active Matter & ABP"),
            "score": item.get("score", 85),
            "tags": item.get("tags", []),
            "summary": item.get("summary", ""),
            "connection": item.get("connection", "")
        })
        added_count += 1
        for rel in item.get("related_ids", []):
            if rel.get("target_id") in existing_ids:
                db["edges"].append({
                    "source": c["id"],
                    "target": rel["target_id"],
                    "label": rel.get("label", "相关机制")
                })

    db["updated_at"] = today
    with open("data/papers.json", "w", encoding="utf-8") as f:
        json.dump(db, f, ensure_ascii=False, indent=2)
    print(f"Updated papers.json with {added_count} new papers.")


if __name__ == "__main__":
    main()
