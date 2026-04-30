import requests
import subprocess
import os

import agent1
import agent2
import agent3
import agent4
import agent5

LM_STUDIO_URL = "http://localhost:1234/v1/chat/completions"

VERBOSE_MODE = True

def set_verbose_mode(verbose):
    global VERBOSE_MODE
    VERBOSE_MODE = verbose
    agent1.VERBOSE_MODE = verbose
    agent2.VERBOSE_MODE = verbose
    agent3.VERBOSE_MODE = verbose
    agent4.VERBOSE_MODE = verbose
    agent5.VERBOSE_MODE = verbose

def vprint(*args, **kwargs):
    if VERBOSE_MODE:
        print(*args, **kwargs)

def strip_reasoning_tokens(text):
    if not text:
        return text
    
    import re
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    
    prefixes_to_remove = [
        "Let me think",
        "Let's think",
        "Hmm,",
        "Thinking about this",
        "First, I'll",
        "I need to"
    ]
    
    lines = text.split('\n')
    filtered_lines = []
    skip_mode = False
    
    for line in lines:
        line_lower = line.lower().strip()
        
        if any(prefix.lower() in line_lower for prefix in prefixes_to_remove):
            skip_mode = True
            continue
        
        if skip_mode and len(line.strip()) > 10 and not line_lower.startswith(('i ', 'let', 'hmm')):
            skip_mode = False
        
        if not skip_mode:
            filtered_lines.append(line)
    
    result = '\n'.join(filtered_lines).strip()
    return result if result else text

def call_llm(prompt, system_message="You are a helpful assistant.", max_tokens=2000):
    payload = {
        "model": "gpt-oss-20b",
        "messages": [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7,
        "max_tokens": max_tokens
    }
    
    try:
        response = requests.post(LM_STUDIO_URL, json=payload)
        response.raise_for_status()
        
        response_json = response.json()
        
        if "choices" in response_json and len(response_json["choices"]) > 0:
            message = response_json["choices"][0]["message"]
            result = message.get("content", "").strip()
            
            result = strip_reasoning_tokens(result)
            
            if result:
                return result
            else:
                return None
        else:
            return None
    
    except requests.exceptions.Timeout:
        return None
    except Exception as e:
        return None

def extract_key_terms(user_prompt):
    prompt = f"""Extract ONLY the key nouns and noun phrases that need definitions.
Examples:
"Explain lobotomy in medical psychology" -> lobotomy, medical psychology
"What is machine learning?" -> machine learning
"Define homo sapiens" -> homo sapiens
"Tell me about photosynthesis in plants" -> photosynthesis, plants
"Explain the use of canons in medieval warfare" -> canons, medieval warfare
Extract from: "{user_prompt}"
Answer with ONLY the terms, comma-separated:"""
    
    result = call_llm(prompt,
                      system_message="Extract key terms only. Return comma-separated list.",
                      max_tokens=200)
    
    if result:
        result = result.replace("Output:", "").replace("Key terms:", "").replace("Terms:", "").replace("Answer:", "").strip()
        result = result.replace('"', '').replace("'", "")
        
        terms = [term.strip() for term in result.split(',') if term.strip()]
        
        instruction_words = ['explain', 'define', 'what is', 'what are', 'how does', 'describe', 'tell me', 'about', 'the use of']
        terms = [t for t in terms if t.lower() not in instruction_words and len(t) > 1]
        
        if terms and not any(len(t.split()) > 5 for t in terms):
            return terms
    
    import re
    
    text = re.sub(r'\b(explain|define|what is|what are|how does|tell me about|describe)\b', '', user_prompt, flags=re.IGNORECASE)
    text = re.sub(r'\b(the|a|an|in|on|at|of|for|to)\b', ' ', text, flags=re.IGNORECASE)
    
    text = re.sub(r'\s+', ' ', text).strip()
    
    text = re.sub(r'[?.!]', '', text)
    
    if text and len(text) > 2:
        words = text.split()
        
        if len(words) <= 3:
            return [text]
        
        terms = []
        current_term = []
        
        for word in words:
            if len(word) > 2:
                current_term.append(word)
        
        if current_term:
            return [' '.join(current_term)]
    
    return [user_prompt]

def classify_intent(user_prompt):
    prompt = f"""Analyze this user request and determine which task(s) they want to perform.
User request: "{user_prompt}"
Available tasks:
1. DEFINE - Use when user asks "what is X?" or wants a simple definition of a single term
2. CONCLUSIONS - Use when user wants to understand effects, impacts, or mechanisms of ONE specific topic
3. COMPARE - Use when user wants to compare, contrast, or see differences between TWO OR MORE things
4. PDF - Use when user explicitly asks for a PDF report or document
5. QUIZ - Use when user explicitly asks for a quiz or test
Guidelines:
- "What is X?" → DEFINE
- "Explain how X works" → CONCLUSIONS
- "What are the effects of X?" → CONCLUSIONS
- "Compare X and Y" → COMPARE
- "Difference between X and Y" → COMPARE
- "X vs Y" → COMPARE
- "Effects of X and Y on Z" → COMPARE (comparing effects of multiple things)
- "How does X differ from Y?" → COMPARE
- "Advantages of X over Y" → COMPARE
- Any question involving TWO OR MORE subjects being contrasted → COMPARE
Return ONLY the task name (DEFINE, CONCLUSIONS, COMPARE, PDF, or QUIZ).
Return only ONE task, the most appropriate one.
Task:"""

    result = call_llm(prompt,
                      system_message="You are an intent classifier. Analyze the user's question and return only the single most appropriate task name.",
                      max_tokens=100)
    
    if result:
        result = result.upper().strip()
        
        if "CONCLUSIONS" in result:
            return ["CONCLUSIONS"]
        elif "COMPARE" in result:
            return ["COMPARE"]
        elif "DEFINE" in result:
            return ["DEFINE"]
        elif "PDF" in result:
            return ["PDF"]
        elif "QUIZ" in result:
            return ["QUIZ"]
    
    return ["CONCLUSIONS"]

def extract_topic(user_prompt):
    prompt = f"""Transform this user question into a clear search query for scientific research databases.
Keep the core meaning and all important concepts from the original question.
Do NOT introduce unrelated topics or change the subject.
User request: "{user_prompt}"
Search query:"""

    result = call_llm(prompt,
                      system_message="You are a search query optimizer. Transform questions into effective search queries while preserving their exact meaning and subject matter.",
                      max_tokens=200)
    
    return result.strip() if result else user_prompt

def format_agent_output(agent_name, result):
    print(f"\n{'='*60}")
    print(f"OUTPUT FROM {agent_name}")
    print(f"{'='*60}\n")
    
    if isinstance(result, dict):
        if "error" in result:
            print(f"Error: {result['error']}")
        elif "text" in result:
            print(result["text"])
        else:
            print(result)
    else:
        print(result)

def compile_latex_to_pdf(tex_file):
    if not os.path.exists(tex_file):
        print(f"Error: TeX file not found: {tex_file}")
        return None
    
    output_dir = os.path.dirname(tex_file)
    base_name = os.path.splitext(os.path.basename(tex_file))[0]
    pdf_file = os.path.join(output_dir, f"{base_name}.pdf")
    
    vprint(f"\nCompiling LaTeX to PDF...")
    vprint(f"TeX file: {tex_file}")
    
    try:
        for i in range(2):
            result = subprocess.run(
                ['pdflatex', '-interaction=nonstopmode', '-output-directory', output_dir, tex_file],
                capture_output=True,
                text=True,
                timeout=60
            )
        
        if os.path.exists(pdf_file):
            print(f"PDF successfully generated: {pdf_file}")
            
            for ext in ['.aux', '.log', '.out', '.toc', '.tex']:
                aux_file = os.path.join(output_dir, f"{base_name}{ext}")
                if os.path.exists(aux_file):
                    os.remove(aux_file)
                    if ext == '.tex':
                        vprint(f"Deleted TeX file: {aux_file}")
            
            return pdf_file
        else:
            print("PDF compilation failed.")
            return None
            
    except FileNotFoundError:
        print("pdflatex not found. Please install a LaTeX distribution (e.g., MiKTeX, TeX Live).")
        return None
    except subprocess.TimeoutExpired:
        print("PDF compilation timed out.")
        return None
    except Exception as e:
        print(f"Error compiling PDF: {e}")
        return None

def run_agent(task, topic, terms=None):
    if task == "DEFINE":
        vprint(f"\nRunning Wikipedia Definitions Agent...")
        if terms:
            return agent1.run_agent(terms)
        else:
            return agent1.run_agent([topic])
    
    elif task == "CONCLUSIONS":
        vprint(f"\nRunning Research Conclusions Agent for: {topic}")
        return agent2.run_agent(topic)
    
    elif task == "COMPARE":
        vprint(f"\nRunning Study Comparison Agent for: {topic}")
        return agent3.run_agent(topic)
    
    elif task == "PDF":
        vprint(f"\nRunning PDF Report Generator for: {topic}")
        result = agent4.run_agent(topic)
        
        if isinstance(result, dict) and 'latex_code' in result:
            latex_code = result['latex_code']
            filename = result.get('filename', 'report')
            
            output_dir = "reports"
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
            
            tex_file = os.path.join(output_dir, f"{filename}.tex")
            
            with open(tex_file, 'w', encoding='utf-8') as f:
                f.write(latex_code)
            
            vprint(f"\nLaTeX file created: {tex_file}")
            
            pdf_file = compile_latex_to_pdf(tex_file)
            if pdf_file:
                result['text'] += f"\nPDF successfully generated: {pdf_file}"
                result['pdf_file'] = pdf_file
            else:
                result['text'] += f"\nPDF generation failed. LaTeX file available at: {tex_file}"
        
        return result
    
    elif task == "QUIZ":
        vprint(f"\nRunning Quiz Generator for: {topic}")
        return agent5.run_agent(topic, interactive=False)
    
    else:
        return {"error": f"Unknown task: {task}"}

def synthesize_final_answer(user_prompt, agent_results):
    results_text = ""
    for task, result in agent_results.items():
        if isinstance(result, dict):
            if "text" in result:
                results_text += f"\n\n=== Results from {task} Agent ===\n{result['text']}"
            elif "error" in result:
                results_text += f"\n\n=== Error from {task} Agent ===\n{result['error']}"
        elif isinstance(result, str):
            results_text += f"\n\n=== Results from {task} Agent ===\n{result}"
    
    if not results_text.strip():
        return None
    
    prompt = f"""User asked: "{user_prompt}"
The research agents have gathered this information:
{results_text[:8000]}
Based on the information above, provide a comprehensive answer to the user's original question.
If the user asked to explain differences, compare concepts, or analyze relationships, do that analysis now.
If the user asked for a simple definition, summarize the key points.
Provide your answer in plain text without markdown formatting or emojis.
Your answer:"""
    
    try:
        result = call_llm(prompt,
                          system_message="You are an expert research assistant. Use the provided information to answer the user's question comprehensively and clearly in plain text.",
                          max_tokens=1500)
        
        return result if result else None
    except Exception as e:
        return None

def generate_clarifying_questions(user_prompt):
    prompt = f"""You are helping to clarify and enhance a research question. The user asked:
"{user_prompt}"
Generate 3-4 targeted clarifying questions that will help create a much more specific and effective research query.
Focus on:
- Specific time period or recency requirements (recent 5 years, historical, etc.)
- Particular aspects, angles, or sub-topics they want to explore
- The field of study or domain context (medical, engineering, social science, etc.)
- Geographic or demographic scope if relevant
- Level of technical depth (beginner overview vs expert analysis)
- Specific applications or use cases they're interested in
Format your response as a numbered list (1. 2. 3. 4.)
Keep each question clear and answerable in a few words.
Make questions progressively more specific.
Your clarifying questions:"""

    result = call_llm(prompt,
                      system_message="Generate targeted, specific clarifying questions that will significantly improve research results. Be thorough.",
                      max_tokens=350)
    
    if result:
        import re
        questions = re.findall(r'\d+\.\s*(.+?)(?=\d+\.|$)', result, re.DOTALL)
        questions = [q.strip().rstrip('?') + '?' for q in questions if q.strip()]
        return questions[:4]
    
    return []

def enhance_prompt_with_answers(original_prompt, qa_pairs):
    if not qa_pairs:
        return original_prompt
    
    context = "\n".join([f"- {q} → {a}" for q, a in qa_pairs])
    
    prompt = f"""Transform the original question into a comprehensive, highly specific research query by incorporating ALL the additional context provided.
Original question: "{original_prompt}"
Additional context from user:{context}
Create a SIGNIFICANTLY enhanced research question that:
1. Incorporates all relevant details from the context
2. Specifies the exact scope, time period, and domain
3. Clarifies what type of information is being sought
4. Is optimized for searching scientific databases
5. Is more detailed and specific than the original
The enhanced question should be 1-3 sentences that capture everything the user wants.
Return ONLY the enhanced question, nothing else.
Enhanced research question:"""

    result = call_llm(prompt,
                      system_message="Create a significantly enhanced, specific research question. Make it comprehensive and detailed.",
                      max_tokens=250)
    
    if result and len(result) > 15:
        result = result.strip().strip('"').strip("'")
        result = result.replace("Enhanced research question:", "").replace("Enhanced question:", "").strip()
        return result
    
    return original_prompt

def validate_user_input(user_input):
    if not user_input or len(user_input.strip()) < 3:
        return False, "Your input is too short. Please provide a more detailed question or topic."
    
    import re
    words = re.findall(r'\b[a-zA-Z]{2,}\b', user_input)
    if len(words) < 1:
        return False, "I couldn't identify any recognizable words. Please enter your question using proper words."
    
    alpha_ratio = sum(c.isalpha() or c.isspace() for c in user_input) / len(user_input)
    if alpha_ratio < 0.5:
        return False, "Your input contains too many special characters. Please rephrase your question using mostly words."
    
    check_prompt = f"""Analyze if this user input is a valid, understandable question or request:
Input: "{user_input}"
Determine:
1. Is this grammatically coherent enough to understand?
2. Does it express a clear question, topic, or request?
3. Can you identify what the user is asking about?
Respond with ONLY one of these:
- "VALID" if the input is understandable and can be processed
- "UNCLEAR: [brief explanation of what's wrong]" if the input needs clarification
Your response:"""
    
    result = call_llm(check_prompt,
                      system_message="You are an input validator. Determine if user input is understandable.",
                      max_tokens=100)
    
    if result:
        result = result.strip()
        if result.upper().startswith("VALID"):
            return True, None
        elif "UNCLEAR" in result.upper():
            explanation = result.split(":", 1)[-1].strip() if ":" in result else "Your request is unclear."
            return False, f"I'm having trouble understanding your request. {explanation}\nCould you please rephrase it more clearly?"
    
    return True, None

def get_clarification_from_user(user_input, error_message, max_attempts=3):
    attempts = 0
    current_input = user_input
    
    while attempts < max_attempts:
        print(f"\n {error_message}")
        
        suggestion_prompt = f"""The user tried to ask: "{current_input}"
But it was unclear. Suggest how they could rephrase it, or ask them what they meant.
Be helpful and give an example of a clear question format.
Keep response under 50 words."""
        
        suggestion = call_llm(suggestion_prompt,
                             system_message="Help user rephrase their unclear question. Be brief and helpful.",
                             max_tokens=100)
        
        if suggestion:
            print(f"Suggestion: {suggestion}")
        
        new_input = input("\nPlease try again: ").strip()
        
        if new_input.lower() in ['bye', 'exit', 'quit', 'q']:
            return None
        
        is_valid, new_error = validate_user_input(new_input)
        if is_valid:
            return new_input
        
        current_input = new_input
        error_message = new_error
        attempts += 1
    
    print("\nUnable to understand your request after multiple attempts.")
    print("Please try starting fresh with a clearer question.")
    return None

def interactive_prompt_refinement(user_prompt):
    is_valid, error_message = validate_user_input(user_prompt)
    
    if not is_valid:
        clarified = get_clarification_from_user(user_prompt, error_message)
        if clarified is None:
            return None
        user_prompt = clarified
    
    questions = generate_clarifying_questions(user_prompt)
    
    if not questions:
        return user_prompt
    
    print("\nTo get the best possible results, I have a few questions:")
    print("   (Press Enter to skip any question)\n")
    
    qa_pairs = []
    for i, question in enumerate(questions, 1):
        answer = input(f"  {i}. {question} ").strip()
        if answer:
            qa_pairs.append((question, answer))
    
    if not qa_pairs:
        print("\nUsing original prompt...")
        return user_prompt
    
    print("\nEnhancing your question for better results...")
    enhanced = enhance_prompt_with_answers(user_prompt, qa_pairs)
    
    print(f"\nEnhanced question:\n   \"{enhanced}\"")
    
    confirm = input("\n   Use this enhanced question? (yes/no, Enter=yes): ").strip().lower()
    if confirm in ['no', 'n']:
        return user_prompt
    
    return enhanced

def main():
    print("\n" + "="*60)
    print("MULTI-AGENT RESEARCH ASSISTANT")
    print("="*60)
    
    print("\nSelect output mode:")
    print("  [1] Verbose - show all agent outputs (detailed)")
    print("  [2] Silent  - show only final answer (clean)")
    mode_choice = input("\nYour choice (1/2, Enter=1): ").strip()
    
    if mode_choice == '2':
        set_verbose_mode(False)
        print("\nSilent mode enabled. You will only see the final answer.\n")
    else:
        set_verbose_mode(True)
        print("\nVerbose mode enabled. You will see all agent outputs.\n")
    
    print("Type 'bye' to exit")
    print("Type '!' before your question to skip clarifying questions")
    print("Type 'mode' to switch between verbose/silent mode\n")
    
    while True:
        user_input = input("Your question: ").strip()
        
        if not user_input:
            continue
        
        if user_input.lower() in ['bye', 'exit', 'quit', 'q']:
            print("\nGoodbye!")
            break
        
        if user_input.lower() == 'mode':
            global VERBOSE_MODE
            set_verbose_mode(not VERBOSE_MODE)
            mode_name = "Verbose" if VERBOSE_MODE else "Silent"
            print(f"\nSwitched to {mode_name} mode.\n")
            continue
        
        skip_clarification = user_input.startswith('!')
        if skip_clarification:
            user_prompt = user_input[1:].strip()
            is_valid, error_message = validate_user_input(user_prompt)
            if not is_valid:
                user_prompt = get_clarification_from_user(user_prompt, error_message)
                if user_prompt is None:
                    continue
        else:
            user_prompt = user_input
            user_prompt = interactive_prompt_refinement(user_prompt)
            if user_prompt is None:
                continue
        
        vprint("\nAnalyzing your request...")
        tasks = classify_intent(user_prompt)
        
        terms = None
        if "DEFINE" in tasks:
            terms = extract_key_terms(user_prompt)
            vprint(f"Key terms identified: {', '.join(terms)}")
        
        topic = extract_topic(user_prompt)
        vprint(f"Search query: {topic}")
        
        vprint(f"Tasks to perform: {', '.join(tasks)}")
        
        if not VERBOSE_MODE:
            print("\nProcessing your request, please wait...")
        
        results = {}
        for task in tasks:
            try:
                if task == "DEFINE" and terms:
                    result = run_agent(task, topic, terms=terms)
                else:
                    result = run_agent(task, topic)
                results[task] = result
                if VERBOSE_MODE:
                    format_agent_output(f"Agent ({task})", result)
            except Exception as e:
                vprint(f"Error running {task} agent: {e}")
                results[task] = {"error": str(e)}
        
        if VERBOSE_MODE:
            print(f"\n{'='*60}")
            print("SYNTHESIZING ANSWER...")
            print(f"{'='*60}")
        
        final_answer = synthesize_final_answer(user_prompt, results)
        if final_answer:
            if not VERBOSE_MODE:
                print(f"\n{'='*60}")
                print("ANSWER")
                print(f"{'='*60}")
            print(f"\n{final_answer}\n")
        else:
            print("\nCould not generate a synthesis. See agent outputs above.\n")

if __name__ == "__main__":
    try:
        response = requests.get("http://localhost:1234/v1/models", timeout=5)
        print("LM Studio connection successful")
    except:
        print("Warning: Could not connect to LM Studio at localhost:1234")
        print("Make sure LM Studio is running with a loaded model.")
        print("The system will attempt to proceed anyway...")
    
    main()
