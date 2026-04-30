import requests
import json
import xml.etree.ElementTree as ET
import time

import agent1

LM_STUDIO_URL = "http://localhost:1234/v1/chat/completions"

VERBOSE_MODE = True

def vprint(*args, **kwargs):
    if VERBOSE_MODE:
        print(*args, **kwargs)

def call_llm(prompt, system_message="You are a helpful assistant.", max_tokens=2000):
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
        "search_query": f"all:{query}",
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

def analyze_single_study(paper):
    prompt = f"""Analyze this scientific paper and extract:
1. Main research question/objective
2. Methodology used
3. Key findings
4. Sample size/data scope (if mentioned)
5. Limitations acknowledged
Paper Title: {paper['title']}
Authors: {', '.join(paper['authors'][:5])}
Abstract: {paper['abstract']}
Provide a structured analysis:"""

    result = call_llm(prompt,
                      system_message="You are a scientific paper analyst. Provide structured, objective analysis.",
                      max_tokens=800)
    return result

def identify_pros_cons(paper, analysis):
    prompt = f"""Based on this study and its analysis, describe its strengths and weaknesses in prose format.
Paper Title: {paper['title']}
Abstract: {paper['abstract']}
Analysis: {analysis}
Write 2-3 sentences about the study's main strengths (what it does well, what makes it valuable).
Then write 2-3 sentences about its weaknesses (limitations, what could be improved).
Write in flowing paragraphs, not bullet points or lists. Just clear sentences explaining the pros and cons.
Your response:"""

    result = call_llm(prompt,
                      system_message="You are a critical reviewer. Write in clear sentences without bullet points or lists.",
                      max_tokens=600)
    return result

def identify_gaps(paper, analysis):
    prompt = f"""Based on this study, explain what was not addressed or could have been done better.
Paper Title: {paper['title']}
Abstract: {paper['abstract']}
Analysis: {analysis}
Write 2-3 sentences explaining the methodological gaps or limitations.
Then write 2-3 sentences about unexplored factors or missing perspectives.
Write in flowing paragraphs, not bullet points or numbered lists. Just clear prose explaining what the study missed.
Your response:"""

    result = call_llm(prompt,
                      system_message="You are a research gap analyst. Write in clear sentences without bullet points or lists.",
                      max_tokens=500)
    return result

def create_comparison_table(studies_data):
    studies_summary = "\n\n".join([
        f"Study {i+1}: {s['title']}\nAnalysis: {s['analysis']}\nPros/Cons: {s['pros_cons']}\nGaps: {s['gaps']}"
        for i, s in enumerate(studies_data)
    ])
    
    prompt = f"""Based on these {len(studies_data)} studies, write a clear narrative comparison.
Studies:{studies_summary[:5000]}
Write your response as flowing paragraphs, NOT as tables or bullet points. For each study, explain in complete sentences:
1. What the study aimed to investigate and why it matters
2. How they conducted their research (methodology)
3. What they found (key results)
4. What makes this study valuable (strengths)
5. Where it falls short (weaknesses)
Then write a paragraph comparing and contrasting the studies - how do their approaches differ? How do their findings relate to each other? What patterns emerge across them?
IMPORTANT: Write everything in normal paragraphs and sentences. Do NOT use:
- Tables
- Bullet points
- Numbered lists
- Markdown formatting
- Headers with special characters
Just write clear, readable prose that explains and compares the research.
Your narrative comparison:"""

    result = call_llm(prompt,
                      system_message="You are a research writer who explains scientific studies in clear, flowing prose. Never use tables, bullet points, or markdown formatting. Write everything in complete sentences and paragraphs.",
                      max_tokens=2500)
    return result

def generate_search_query(user_prompt):
    prompt = f"""Generate an optimal search query for scientific databases based on this request.
Return only the search terms.
User request: {user_prompt}
Search query:"""
    
    result = call_llm(prompt,
                      system_message="You are a search query optimizer.",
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

def run_agent(user_prompt):
    vprint(f"\n{'='*60}")
    vprint(f"STUDY COMPARISON AGENT")
    vprint(f"User Prompt: {user_prompt}")
    vprint(f"{'='*60}\n")
    
    vprint("Step 1: Searching for relevant papers (with relevance checking)...")
    all_papers = search_with_relevance_check(user_prompt, max_retries=3)
    vprint(f"Found {len(all_papers)} relevant papers\n")
    
    if not all_papers:
        vprint("\n[DYNAMIC HANDOFF] No papers found on arXiv/Semantic Scholar.")
        vprint("Calling Agent1 (Wikipedia Definitions) for fallback information...\n")
        
        import re
        compare_match = re.search(r'compare\s+(.+?)\s+(?:and|vs|versus|with)\s+(.+?)(?:\s|$)', user_prompt.lower())
        if compare_match:
            key_terms = [compare_match.group(1).strip(), compare_match.group(2).strip()]
        else:
            words = re.findall(r'\b[a-zA-Z]{3,}\b', user_prompt)
            stop_words = {'the', 'and', 'for', 'are', 'what', 'how', 'why', 'with', 'from', 'this', 'that', 'have', 'has', 'compare', 'between', 'difference'}
            key_terms = [w for w in words if w.lower() not in stop_words][:3]
        
        if key_terms:
            vprint(f"  Requesting definitions for: {', '.join(key_terms)}")
            definitions_result = agent1.run_agent(key_terms)
            
            result_text = f"No scientific papers found for comparison: {user_prompt}\n\n"
            result_text += "However, here are basic definitions from Wikipedia that may help:\n\n"
            result_text += definitions_result
            result_text += "\n\nNote: Without scientific papers, a detailed study comparison cannot be performed."
            result_text += "\nTry using more specific academic terms in your query."
            return result_text
        
        return {"error": "No papers found for the given query"}
    
    vprint("Step 2: Analyzing each study...")
    studies_data = []
    
    for i, paper in enumerate(all_papers, 1):
        vprint(f"  Analyzing paper {i}/{len(all_papers)}: {paper['title'][:50]}...")
        
        analysis = analyze_single_study(paper)
        
        pros_cons = identify_pros_cons(paper, analysis)
        
        gaps = identify_gaps(paper, analysis)
        
        studies_data.append({
            "title": paper['title'],
            "authors": paper['authors'],
            "published": paper.get('published', ''),
            "url": paper.get('url', ''),
            "pdf_url": paper.get('pdf_url', ''),
            "abstract": paper['abstract'],
            "analysis": analysis,
            "pros_cons": pros_cons,
            "gaps": gaps
        })
    
    vprint("\nStep 4: Creating comparison table...")
    comparison_table = create_comparison_table(studies_data)
    
    vprint("Step 5: Generating overall synthesis...")
    
    synthesis_prompt = f"""Based on the comparison of these {len(studies_data)} studies, provide:
1. Which study has the strongest methodology and why
2. Which study addresses the topic most comprehensively
3. Key gaps across ALL studies (what nobody addressed)
4. Recommendations for future research
Studies data summary:{json.dumps([{'title': s['title'], 'gaps': s['gaps']} for s in studies_data], indent=2)[:3000]}
Provide the synthesis:"""

    synthesis = call_llm(synthesis_prompt,
                         system_message="You are a research synthesis expert providing meta-analysis insights.",
                         max_tokens=1200)
    
    result_text = f"Comparison of {len(studies_data)} studies on {user_prompt}\n\n"
    
    result_text += "COMPARISON TABLE:\n"
    result_text += comparison_table + "\n\n"
    
    for i, study in enumerate(studies_data, 1):
        result_text += f"Study {i}: {study['title']}\n"
        result_text += f"Authors: {', '.join(study['authors'][:3])}\n"
        result_text += f"URL: {study['url']}\n"
        result_text += f"\nPros and Cons:\n{study['pros_cons']}\n"
        result_text += f"\nWhat This Study Missed:\n{study['gaps']}\n\n"
    
    result_text += f"\nOverall Synthesis:\n{synthesis}\n"
    
    return result_text

if __name__ == "__main__":
    user_prompt = input("Enter your research topic to compare studies: ")
    result = run_agent(user_prompt)
    print("\n" + "="*60)
    print("STUDY COMPARISON RESULTS")
    print("="*60 + "\n")
    print(result)
