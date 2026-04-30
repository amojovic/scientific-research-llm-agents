import requests
import xml.etree.ElementTree as ET
import time

import agent1

LM_STUDIO_URL = "http://localhost:1234/v1/chat/completions"

VERBOSE_MODE = True

def vprint(*args, **kwargs):
    if VERBOSE_MODE:
        print(*args, **kwargs)

def call_llm(prompt, system_message="You are a helpful assistant.", max_tokens=1500):
    payload = {
        "model": "gpt-oss-20b",
        "messages": [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.1,
        "max_tokens": max_tokens
    }
    
    try:
        response = requests.post(LM_STUDIO_URL, json=payload)
        response.raise_for_status()
        result = response.json()["choices"][0]["message"]["content"].strip()
        return result
    except Exception as e:
        print(f"Error calling LLM: {e}")
        return None

def search_arxiv(query, max_results=5):
    base_url = "http://export.arxiv.org/api/query"
    
    params = {
        "search_query": f"ti:{query} OR abs:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending"
    }
    
    headers = {
        "User-Agent": "ArxivBot/1.0 (Educational purposes)"
    }
    
    try:
        response = requests.get(base_url, params=params, headers=headers)
        response.raise_for_status()
        
        root = ET.fromstring(response.content)
        
        ns = {
            'atom': 'http://www.w3.org/2005/Atom',
            'arxiv': 'http://arxiv.org/schemas/atom'
        }
        
        papers = []
        for entry in root.findall('atom:entry', ns):
            title = entry.find('atom:title', ns)
            summary = entry.find('atom:summary', ns)
            
            arxiv_url = None
            pdf_url = None
            for link in entry.findall('atom:link', ns):
                if link.get('type') == 'text/html':
                    arxiv_url = link.get('href')
                elif link.get('title') == 'pdf':
                    pdf_url = link.get('href')
            
            authors = []
            for author in entry.findall('atom:author', ns):
                name = author.find('atom:name', ns)
                if name is not None:
                    authors.append(name.text)
            
            published = entry.find('atom:published', ns)
            
            categories = []
            for category in entry.findall('atom:category', ns):
                categories.append(category.get('term'))
            
            if title is not None and summary is not None:
                papers.append({
                    "title": title.text.strip().replace('\n', ' '),
                    "abstract": summary.text.strip().replace('\n', ' '),
                    "url": arxiv_url or pdf_url,
                    "pdf_url": pdf_url,
                    "authors": authors,
                    "published": published.text if published is not None else "",
                    "categories": categories
                })
        
        return papers
    
    except Exception as e:
        print(f"Error searching arXiv: {e}")
        return []

def search_semantic_scholar(query, limit=5, max_retries=3):
    base_url = "https://api.semanticscholar.org/graph/v1/paper/search"
    
    params = {
        "query": query,
        "limit": limit,
        "fields": "title,abstract,authors,year,citationCount,url,publicationDate"
    }
    
    headers = {
        "User-Agent": "ResearchBot/1.0 (Educational purposes)"
    }
    
    for attempt in range(max_retries):
        try:
            response = requests.get(base_url, params=params, headers=headers, timeout=10)
            
            if response.status_code == 429:
                wait_time = (2 ** attempt) * 2
                print(f"  [API RATE LIMITED] Semantic Scholar returned 429. Waiting {wait_time}s before retry {attempt + 1}/{max_retries}...")
                time.sleep(wait_time)
                continue
            
            if response.status_code >= 500:
                wait_time = (2 ** attempt)
                print(f"  [API SERVER ERROR] Semantic Scholar returned {response.status_code}. Retrying in {wait_time}s...")
                time.sleep(wait_time)
                continue
            
            response.raise_for_status()
            data = response.json()
            
            papers = []
            for paper in data.get("data", []):
                if paper.get("abstract"):
                    papers.append({
                        "title": paper.get("title", ""),
                        "abstract": paper.get("abstract", ""),
                        "authors": [a.get("name", "") for a in paper.get("authors", [])],
                        "year": paper.get("year"),
                        "citations": paper.get("citationCount", 0),
                        "url": paper.get("url", ""),
                        "published": paper.get("publicationDate", "")
                    })
            
            return papers
            
        except requests.exceptions.Timeout:
            print(f"  [API TIMEOUT] Semantic Scholar request timed out. Attempt {attempt + 1}/{max_retries}")
            if attempt < max_retries - 1:
                time.sleep(2)
                continue
        except requests.exceptions.ConnectionError:
            print(f"  [API CONNECTION ERROR] Cannot connect to Semantic Scholar. Attempt {attempt + 1}/{max_retries}")
            if attempt < max_retries - 1:
                time.sleep(2)
                continue
        except Exception as e:
            print(f"  [API ERROR] Semantic Scholar error: {e}")
            break
    
    print("  [FALLBACK] Semantic Scholar unavailable. Continuing with arXiv only...")
    return []

def extract_three_conclusions(paper):
    prompt = f"""Analyze the following scientific paper and extract EXACTLY THREE main conclusions or key findings.
Paper Title: {paper['title']}
Authors: {', '.join(paper['authors'][:5])}
Abstract: {paper['abstract']}
For each conclusion:
1. State it clearly and concisely
2. Explain its significance
3. Note any evidence or data that supports it
Format your response as:
CONCLUSION 1: [Title]
- Finding: [Main finding]
- Significance: [Why it matters]
- Evidence: [Supporting data/evidence]
CONCLUSION 2: [Title]
- Finding: [Main finding]
- Significance: [Why it matters]
- Evidence: [Supporting data/evidence]
CONCLUSION 3: [Title]
- Finding: [Main finding]
- Significance: [Why it matters]
- Evidence: [Supporting data/evidence]
Extract exactly 3 conclusions:"""

    result = call_llm(prompt,
                      system_message="You are a scientific paper analyst. Extract key conclusions accurately and concisely.",
                      max_tokens=1200)
    return result

def generate_search_query(user_prompt):
    prompt = f"""Based on this user request, generate an optimal search query for scientific paper databases (arXiv, Semantic Scholar).
Focus on key scientific terms, concepts, and methodologies.
Return only the search terms, nothing else.
User request: {user_prompt}
Search query:"""
    
    result = call_llm(prompt,
                      system_message="You are a scientific search query optimizer. Return only search terms.",
                      max_tokens=100)
    return result if result else user_prompt

def check_papers_relevance(papers, user_prompt):
    if not papers:
        return False, []
    
    titles = [p['title'] for p in papers]
    titles_text = "\n".join([f"- {t}" for t in titles])
    
    prompt = f"""You are evaluating if scientific papers are relevant to a user's question.
User's original question: "{user_prompt}"
Found paper titles:{titles_text}
For each paper, determine if it's RELEVANT or NOT RELEVANT to the user's question.
A paper is relevant if it directly addresses the topic, concepts, or phenomena the user is asking about.
Respond with ONLY a JSON array of booleans, one for each paper title (true = relevant, false = not relevant).
Example: [true, false, true, true, false]
Your response:"""

    result = call_llm(prompt,
                      system_message="You are a relevance evaluator. Return only a JSON array of booleans.",
                      max_tokens=100)
    
    if result:
        try:
            import re
            match = re.search(r'\[.*?\]', result)
            if match:
                relevance = eval(match.group())
                relevant_papers = [p for p, is_rel in zip(papers, relevance) if is_rel]
                has_enough = len(relevant_papers) >= 2
                return has_enough, relevant_papers
        except:
            pass
    
    return True, papers

def refine_search_query(user_prompt, previous_query, found_titles):
    titles_text = "\n".join([f"- {t}" for t in found_titles[:5]])
    
    prompt = f"""The user asked: "{user_prompt}"
We searched with: "{previous_query}"
But found these unrelated papers:{titles_text}
Generate a NEW, DIFFERENT search query that would find papers more relevant to the user's actual question.
Try different keywords, synonyms, or more specific terms.
Return ONLY the new search terms, nothing else.
New search query:"""

    result = call_llm(prompt,
                      system_message="You are a search query optimizer. Generate better search terms to find relevant papers.",
                      max_tokens=100)
    return result if result and result != previous_query else None

def search_with_relevance_check(user_prompt, max_retries=3):
    search_query = generate_search_query(user_prompt)
    
    for attempt in range(max_retries):
        arxiv_papers = search_arxiv(search_query, max_results=5)
        ss_papers = search_semantic_scholar(search_query, limit=3)
        
        all_papers = arxiv_papers[:4]
        arxiv_titles = [p['title'].lower() for p in all_papers]
        for paper in ss_papers:
            if paper['title'].lower() not in arxiv_titles:
                all_papers.append(paper)
                if len(all_papers) >= 5:
                    break
        
        if not all_papers:
            if attempt < max_retries - 1:
                search_query = refine_search_query(user_prompt, search_query, [])
                if not search_query:
                    break
                continue
            break
        
        is_relevant, relevant_papers = check_papers_relevance(all_papers, user_prompt)
        
        if is_relevant and relevant_papers:
            return relevant_papers
        
        if attempt < max_retries - 1:
            found_titles = [p['title'] for p in all_papers]
            new_query = refine_search_query(user_prompt, search_query, found_titles)
            if new_query:
                search_query = new_query
            else:
                return all_papers
    
    return all_papers if all_papers else []

def extract_key_terms_for_definitions(user_prompt, papers):
    papers_text = "\n".join([p['title'] + ": " + p['abstract'][:200] for p in papers[:3]])
    
    prompt = f"""From this research query and paper abstracts, extract 2-3 key technical terms that would benefit from basic definitions.
Query: {user_prompt}
Paper excerpts:{papers_text}
Return ONLY the terms, comma-separated. Example: machine learning, neural networks, backpropagation
Key terms:"""
    
    result = call_llm(prompt, system_message="Extract key technical terms only.", max_tokens=100)
    if result:
        terms = [t.strip() for t in result.split(',') if t.strip()]
        return terms[:3]
    return []

def run_agent(user_prompt):
    vprint(f"\n{'='*60}")
    vprint(f"SCIENTIFIC RESEARCH CONCLUSIONS AGENT")
    vprint(f"User Prompt: {user_prompt}")
    vprint(f"{'='*60}\n")
    
    vprint("Step 1: Searching for relevant papers (with relevance checking)...")
    all_papers = search_with_relevance_check(user_prompt, max_retries=3)
    vprint(f"Found {len(all_papers)} relevant papers\n")
    
    if not all_papers:
        vprint("\n[DYNAMIC HANDOFF] No papers found on arXiv/Semantic Scholar.")
        vprint("Calling Agent1 (Wikipedia Definitions) for fallback information...\n")
        
        import re
        words = re.findall(r'\b[a-zA-Z]{3,}\b', user_prompt)
        stop_words = {'the', 'and', 'for', 'are', 'what', 'how', 'why', 'with', 'from', 'this', 'that', 'have', 'has'}
        key_terms = [w for w in words if w.lower() not in stop_words][:3]
        
        if key_terms:
            vprint(f"  Requesting definitions for: {', '.join(key_terms)}")
            definitions_result = agent1.run_agent(key_terms)
            
            result_text = f"No scientific papers found for: {user_prompt}\n\n"
            result_text += "However, here are basic definitions from Wikipedia:\n\n"
            result_text += definitions_result
            result_text += "\n\nNote: For more detailed scientific research, try refining your search terms."
            return result_text
        
        return {"error": "No papers found for the given query"}
    
    vprint("Step 2: Extracting conclusions from each paper...")
    studies_with_conclusions = []
    
    for i, paper in enumerate(all_papers, 1):
        vprint(f"  Processing paper {i}/{len(all_papers)}: {paper['title'][:50]}...")
        
        conclusions = extract_three_conclusions(paper)
        
        studies_with_conclusions.append({
            "title": paper['title'],
            "authors": paper['authors'],
            "published": paper.get('published', ''),
            "url": paper.get('url', ''),
            "pdf_url": paper.get('pdf_url', ''),
            "abstract": paper['abstract'],
            "three_conclusions": conclusions
        })
    
    vprint("\nStep 5: Generating synthesis across all studies...")
    
    all_conclusions = "\n\n".join([
        f"Study: {s['title']}\n{s['three_conclusions']}" 
        for s in studies_with_conclusions
    ])
    
    synthesis_prompt = f"""Based on the conclusions from these {len(studies_with_conclusions)} scientific studies, provide:
1. Common themes across studies
2. Key differences in findings
3. Overall implications for the field
4. Gaps in current research
Studies and their conclusions:{all_conclusions[:6000]}
Provide a comprehensive synthesis in plain text only. Do not use markdown tables, pipes, or any special formatting. Use simple paragraphs and bullet points with dashes only.
Synthesis:"""

    synthesis = call_llm(synthesis_prompt,
                         system_message="You are a research synthesis expert. Combine findings from multiple studies into coherent insights. Use plain text only, no markdown tables or pipes.",
                         max_tokens=1500)
    
    result_text = f"Found {len(studies_with_conclusions)} studies on {user_prompt}\n\n"
    
    for i, study in enumerate(studies_with_conclusions, 1):
        result_text += f"Study {i}: {study['title']}\n"
        result_text += f"Authors: {', '.join(study['authors'][:3])}{'...' if len(study['authors']) > 3 else ''}\n"
        result_text += f"URL: {study['url']}\n"
        result_text += f"Main Conclusions:\n{study['three_conclusions']}\n\n"
    
    result_text += f"\nSynthesis Across All Studies:\n{synthesis}\n"
    
    return result_text

if __name__ == "__main__":
    user_prompt = input("Enter your research topic: ")
    result = run_agent(user_prompt)
    print("\n" + "="*60)
    print("RESEARCH CONCLUSIONS")
    print("="*60 + "\n")
    print(result)
