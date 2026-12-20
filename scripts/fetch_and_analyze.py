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

def load_files():
    with open("config/keywords.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open("config/my_research.md", "r", encoding="utf-8") as f:
        research_brain = f.read()
    with open("data/papers.json", "r", encoding="utf-8") as f:
        db = json.load(f)
    return cfg, research_brain, db

def fetch_arxiv(keywords, limit=12):
    results = []
    query = " OR ".join([f'all:"{k}"' for k in keywords[:4]])
    url = f"http://export.arxiv.org/api/query?search_query={urllib.parse.quote(query)}&sortBy=submittedDate&sortOrder=descending&max_results={limit}"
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
                "abstract": abstract[:1200]
            })
    except Exception as e:
        print("arXiv fetch error:", e)
    return results

def fetch_openalex(keywords, limit=12):
    results = []
    for kw in keywords[:3]:
        url = f"https://api.openalex.org/works?search={urllib.parse.quote(kw)}&sort=publication_date:desc&per-page={max(3, limit//3)}"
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
                    "abstract": abstract[:1200]
                })
        except Exception as e:
            print("OpenAlex fetch error:", e)
    return results

def fetch_biorxiv(days=7, limit=10):
    results = []
    end = datetime.date.today()
    start = end - datetime.timedelta(days=days)
    url = f"https://api.biorxiv.org/details/biorxiv/{start}/{end}/0"
    try:
        r = requests.get(url, timeout=20).json()
        for item in r.get("collection", [])[:limit]:
            results.append({
                "id": "biorxiv-" + item.get("doi", "").split("/")[-1],
                "title": item.get("title", ""),
                "authors": item.get("authors", "").split(";")[0] + " et al.",
                "year": end.year,
                "venue": "bioRxiv",
                "url": f"https://doi.org/{item.get('doi')}",
                "abstract": item.get("abstract", "")[:1200]
            })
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

    # 倒序排列：让版本号更高的模型排在前面，优先用 flash
    flash_models.sort(reverse=True)
    other_models.sort(reverse=True)
    return flash_models + other_models

def analyze_with_llm(candidates, research_brain, existing_papers, max_pick):
    existing_brief = [{"id": p["id"], "title": p["title"], "tags": p.get("tags", [])} for p in existing_papers[-30:]]
    prompt = f"""
你是用户的专属科研助手。请阅读【用户研究档案】和【候选论文列表】，挑选出最值得关注的 {max_pick} 篇新论文（重点寻找能为模型提供生物现实依据或机制启发的论文）。

【用户研究档案】
{research_brain}

【已有文献库（用于建立关系网连线）】
{json.dumps(existing_brief, ensure_ascii=False)}

【候选论文】
{json.dumps(candidates, ensure_ascii=False)}

请严格输出合法的 JSON，格式如下（不要包含 Markdown 代码块标记）：
{{
  "selected": [
    {{
      "id": "候选论文的id",
      "score": 88,
      "tags": ["标签1", "标签2"],
      "summary": "中文一句话看懂这篇论文做了什么、结论是什么",
      "connection": "中文详细说明它与用户 Binary ABP / Inspection Paradox / 局部响应模型的关联，或能否提供生物实验依据",
      "related_ids": [
        {{"target_id": "已有文献库中的某个id", "label": "简短说明两篇的关系"}}
      ]
    }}
  ]
}}
"""
    # 默认走 Gemini 原生 REST 接口 + 自动选型与降级重试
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

    # 自定义 LLM_BASE_URL（如 DeepSeek / OpenAI）时走 OpenAI 兼容接口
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
    cfg, research_brain, db = load_files()
    existing_ids = {p["id"] for p in db["papers"]}

    raw = fetch_arxiv(cfg["keywords"]) + fetch_openalex(cfg["keywords"]) + fetch_biorxiv()
    candidates = [p for p in raw if p["id"] not in existing_ids and p["title"]][:25]
    if not candidates:
        print("No new candidates found.")
        return

    res = analyze_with_llm(candidates, research_brain, db["papers"], cfg.get("max_papers_per_day", 4))
    cand_map = {c["id"]: c for c in candidates}
    today = datetime.date.today().isoformat()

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
            "score": item.get("score", 80),
            "tags": item.get("tags", []),
            "summary": item.get("summary", ""),
            "connection": item.get("connection", "")
        })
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
    print(f"Updated papers.json with {len(res.get('selected', []))} new papers.")

if __name__ == "__main__":
    main()
