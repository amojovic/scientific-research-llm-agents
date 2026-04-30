import requests
import re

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

def search_wikipedia(query, limit=5):
    search_url = "https://en.wikipedia.org/w/api.php"
    
    headers = {
        "User-Agent": "WikipediaBot/1.0 (Educational purposes)"
    }
    
    search_params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": limit,
        "format": "json"
    }
    
    try:
        search_response = requests.get(search_url, params=search_params, headers=headers)
        search_response.raise_for_status()
        search_results = search_response.json()
        
        if not search_results.get("query", {}).get("search"):
            return []
        
        page_titles = [result["title"] for result in search_results["query"]["search"]]
        
        extract_params = {
            "action": "query",
            "prop": "extracts|revisions",
            "exintro": False,
            "explaintext": True,
            "titles": "|".join(page_titles),
            "format": "json",
            "rvprop": "content",
            "rvslots": "main"
        }
        
        extract_response = requests.get(search_url, params=extract_params, headers=headers)
        extract_response.raise_for_status()
        extract_data = extract_response.json()
        
        pages = []
        for page_id, page_data in extract_data.get("query", {}).get("pages", {}).items():
            if "extract" in page_data:
                pages.append({
                    "title": page_data.get("title", ""),
                    "extract": page_data.get("extract", ""),
                    "url": f"https://en.wikipedia.org/wiki/{page_data.get('title', '').replace(' ', '_')}"
                })
        
        return pages
    
    except Exception as e:
        print(f"Error searching Wikipedia: {e}")
        return []

def get_one_sentence_definition(term, page_content):
    prompt = f"""Extract the main definition of "{term}" from this Wikipedia text in ONE sentence.

Wikipedia text:
{page_content[:2000]}

Definition:"""

    result = call_llm(prompt,
                      system_message="You are a definition writer. Extract and write one clear sentence definition.",
                      max_tokens=200)
    
    if result and len(result) > 20 and "no definition" not in result.lower():
        return result
    
    import re
    paragraphs = page_content.split('\n\n')
    first_para = paragraphs[0] if paragraphs else page_content
    
    sentences = re.split(r'(?<=[.!?])\s+', first_para)
    if len(sentences) >= 2:
        definition = sentences[0] + ' ' + sentences[1]
    elif sentences:
        definition = sentences[0]
    else:
        definition = first_para[:300]
    
    return definition.strip() if definition else "No definition available."

def run_agent(terms_input):
    if isinstance(terms_input, str):
        key_terms = [terms_input]
    else:
        key_terms = terms_input
    
    vprint(f"\n{'='*60}")
    vprint(f"WIKIPEDIA DEFINITIONS AGENT")
    vprint(f"{'='*60}\n")
    
    definitions = []
    
    for term in key_terms:
        vprint(f"Searching Wikipedia for: {term}")
        
        pages = search_wikipedia(term, limit=1)
        
        if not pages:
            vprint(f"  No Wikipedia article found.")
            definitions.append({
                "term": term,
                "definition": f"No Wikipedia article found for '{term}'"
            })
            continue
        
        best_page = pages[0]
        vprint(f"  Found: {best_page['title']}")
        
        if not best_page.get('extract'):
            vprint(f"  No content available.")
            definitions.append({
                "term": term,
                "definition": f"No content available for '{term}'"
            })
            continue
        
        definition = get_one_sentence_definition(term, best_page['extract'])
        vprint(f"  Definition extracted: {definition[:100]}...")
        
        definitions.append({
            "term": term,
            "definition": definition
        })
    
    result_text = f"Definitions for {len(definitions)} term(s):\n\n"
    
    for d in definitions:
        result_text += f"{d['term']}:\n{d['definition']}\n\n"
    
    return result_text

if __name__ == "__main__":
    user_prompt = input("Enter your topic or question: ")
    result = run_agent([user_prompt])
    
    print(f"\n{'='*60}")
    print("DEFINITIONS:")
    print(f"{'='*60}\n")
    print(result)
