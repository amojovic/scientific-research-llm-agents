import requests
import xml.etree.ElementTree as ET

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
        "temperature": 0.3,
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

def search_wikipedia(query, limit=3):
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
            "prop": "extracts",
            "exintro": False,
            "explaintext": True,
            "titles": "|".join(page_titles),
            "format": "json"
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

def search_arxiv(query, max_results=3):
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
            
            if title is not None and summary is not None:
                papers.append({
                    "title": title.text.strip().replace('\n', ' '),
                    "abstract": summary.text.strip().replace('\n', ' ')
                })
        
        return papers
    
    except Exception as e:
        print(f"Error searching arXiv: {e}")
        return []

def extract_key_facts(wikipedia_content, arxiv_content):
    combined_content = f"""
Wikipedia Content:{wikipedia_content[:3000]}
Scientific Papers:{arxiv_content[:3000]}
"""
    prompt = f"""Based on the following content about a topic, extract 15-20 key facts that would be good for quiz questions.
Focus on:
- Important definitions and concepts
- Key historical facts or dates
- Main applications or uses
- Notable characteristics or properties
- Relationships between concepts
Content:{combined_content}
Extract clear, testable facts:"""

    result = call_llm(prompt,
                      system_message="You are an educational content extractor. Extract clear, testable facts.",
                      max_tokens=1500)
    return result

def generate_quiz_questions(topic, key_facts, num_questions=10):
    prompt = f"""Create exactly {num_questions} multiple choice quiz questions about "{topic}" based on these facts:
{key_facts}
Requirements for each question:
1. One clear question
2. Four answer options (A, B, C, D)
3. One correct answer
4. Mix of difficulty levels (easy, medium, hard)
5. Cover different aspects of the topic
Format EXACTLY like this for each question:
QUESTION 1:
Question: [Your question here]
A) [Option A]
B) [Option B]
C) [Option C]
D) [Option D]
Correct: [Letter of correct answer]
Difficulty: [Easy/Medium/Hard]
Explanation: [Brief explanation of why this is correct]
Create all {num_questions} questions:"""

    result = call_llm(prompt,
                      system_message="You are an expert quiz creator. Create clear, educational multiple choice questions.",
                      max_tokens=3000)
    return result

def parse_quiz_questions(quiz_text):
    questions = []
    
    parts = quiz_text.split("QUESTION ")
    
    for part in parts[1:]:
        try:
            lines = part.strip().split('\n')
            
            question_data = {
                "number": None,
                "question": "",
                "options": {},
                "correct": "",
                "difficulty": "",
                "explanation": ""
            }
            
            for line in lines:
                line = line.strip()
                if line and line[0].isdigit() and ':' in line:
                    question_data["number"] = int(line.split(':')[0])
                elif line.startswith("Question:"):
                    question_data["question"] = line.replace("Question:", "").strip()
                elif line.startswith("A)") or line.startswith("A."):
                    question_data["options"]["A"] = line[2:].strip()
                elif line.startswith("B)") or line.startswith("B."):
                    question_data["options"]["B"] = line[2:].strip()
                elif line.startswith("C)") or line.startswith("C."):
                    question_data["options"]["C"] = line[2:].strip()
                elif line.startswith("D)") or line.startswith("D."):
                    question_data["options"]["D"] = line[2:].strip()
                elif line.startswith("Correct:"):
                    question_data["correct"] = line.replace("Correct:", "").strip()[0].upper()
                elif line.startswith("Difficulty:"):
                    question_data["difficulty"] = line.replace("Difficulty:", "").strip()
                elif line.startswith("Explanation:"):
                    question_data["explanation"] = line.replace("Explanation:", "").strip()
            
            if question_data["question"] and question_data["options"] and question_data["correct"]:
                questions.append(question_data)
                
        except Exception as e:
            print(f"Error parsing question: {e}")
            continue
    
    return questions

def run_interactive_quiz(questions):
    print(f"\n{'='*60}")
    print("INTERACTIVE QUIZ")
    print(f"{'='*60}")
    print(f"Total Questions: {len(questions)}")
    print("Enter the letter (A, B, C, or D) for your answer")
    print("Type 'quit' to exit the quiz")
    print(f"{'='*60}\n")
    
    score = 0
    answered = 0
    
    for i, q in enumerate(questions, 1):
        print(f"\n{'─'*50}")
        print(f"Question {i}/{len(questions)} [{q.get('difficulty', 'N/A')}]")
        print(f"{'─'*50}")
        print(f"\n{q['question']}\n")
        
        for letter, option in sorted(q['options'].items()):
            print(f"  {letter}) {option}")
        
        while True:
            answer = input("\nYour answer: ").strip().upper()
            
            if answer == 'QUIT':
                print("\nQuiz ended early.")
                break
            
            if answer in ['A', 'B', 'C', 'D']:
                answered += 1
                
                if answer == q['correct']:
                    print("Correct!")
                    score += 1
                else:
                    print(f"Wrong! The correct answer was: {q['correct']}) {q['options'].get(q['correct'], '')}")
                
                if q.get('explanation'):
                    print(f"Explanation: {q['explanation']}")
                
                break
            else:
                print("Invalid input. Please enter A, B, C, or D.")
        
        if answer == 'QUIT':
            break
    
    print(f"\n{'='*60}")
    print("QUIZ RESULTS")
    print(f"{'='*60}")
    print(f"Score: {score}/{answered}")
    
    if answered > 0:
        percentage = (score / answered) * 100
        print(f"Percentage: {percentage:.1f}%")
        
        if percentage >= 90:
            print("Excellent! You're an expert on this topic!")
        elif percentage >= 70:
            print("Good job! You have solid knowledge.")
        elif percentage >= 50:
            print("Not bad, but there's room for improvement.")
        else:
            print("Keep studying! You'll get better.")
    
    print(f"{'='*60}\n")
    
    return {"score": score, "total": answered, "percentage": (score/answered*100) if answered > 0 else 0}

def run_agent(user_prompt, interactive=True):
    vprint(f"\n{'='*60}")
    vprint(f"KNOWLEDGE QUIZ GENERATOR AGENT")
    vprint(f"Topic: {user_prompt}")
    vprint(f"{'='*60}\n")
    
    vprint("Step 1: Searching Wikipedia...")
    wiki_pages = search_wikipedia(user_prompt, limit=3)
    wiki_content = "\n\n".join([f"{p['title']}: {p['extract'][:1500]}" for p in wiki_pages])
    vprint(f"Found {len(wiki_pages)} Wikipedia articles\n")
    
    vprint("Step 2: Searching scientific papers...")
    arxiv_papers = search_arxiv(user_prompt, max_results=3)
    arxiv_content = "\n\n".join([f"{p['title']}: {p['abstract']}" for p in arxiv_papers])
    vprint(f"Found {len(arxiv_papers)} scientific papers\n")
    
    if not wiki_pages and not arxiv_papers:
        return "No content found for the given topic. Please try a different search term."
    
    vprint("Step 3: Extracting key facts...")
    key_facts = extract_key_facts(wiki_content, arxiv_content)
    vprint("Key facts extracted\n")
    
    vprint("Step 4: Generating quiz questions...")
    quiz_text = generate_quiz_questions(user_prompt, key_facts, num_questions=10)
    
    vprint("Step 5: Parsing questions...")
    questions = parse_quiz_questions(quiz_text)
    vprint(f"Generated {len(questions)} questions\n")
    
    if len(questions) < 5:
        vprint("Regenerating questions for better quality...")
        quiz_text = generate_quiz_questions(user_prompt, key_facts, num_questions=12)
        questions = parse_quiz_questions(quiz_text)
    
    vprint(f"\n{'='*60}")
    vprint("QUIZ GENERATED")
    vprint(f"{'='*60}\n")
    
    vprint("Sources Used:")
    for wiki in wiki_pages:
        vprint(f"  - Wikipedia: {wiki['title']}")
    for paper in arxiv_papers:
        vprint(f"  - arXiv: {paper['title'][:60]}...")
    
    vprint(f"\nQuiz has {len(questions)} questions\n")
    
    result_text = f"Quiz about: {user_prompt}\n\n"
    result_text += "Sources Used:\n"
    for wiki in wiki_pages:
        result_text += f"  - Wikipedia: {wiki['title']}\n"
    for paper in arxiv_papers:
        result_text += f"  - arXiv: {paper['title'][:60]}...\n"
    result_text += f"\nTotal Questions: {len(questions)}\n\n"
    
    for i, q in enumerate(questions, 1):
        vprint(f"{'─'*50}")
        vprint(f"Q{i} [{q.get('difficulty', 'N/A')}]: {q['question']}")
        
        result_text += f"Question {i} [{q.get('difficulty', 'N/A')}]:\n"
        result_text += f"{q['question']}\n"
        
        for letter, option in sorted(q['options'].items()):
            marker = "*" if letter == q['correct'] else " "
            vprint(f"  {marker} {letter}) {option}")
            result_text += f"  {letter}) {option}\n"
        
        result_text += f"Correct Answer: {q['correct']}\n"
        if q.get('explanation'):
            result_text += f"Explanation: {q['explanation']}\n"
        result_text += "\n"
        vprint()
    
    vprint(f"{'='*60}\n")
    
    if interactive:
        run_quiz = input("Would you like to take the quiz now? (yes/no): ").strip().lower()
        if run_quiz in ['yes', 'y']:
            run_interactive_quiz(questions)
    
    return result_text

if __name__ == "__main__":
    user_prompt = input("Enter a topic to create a quiz about: ")
    run_agent(user_prompt, interactive=True)
