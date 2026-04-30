import requests
import os
import xml.etree.ElementTree as ET
from datetime import datetime

import agent1

try:
    import PyPDF2
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False
    print("Warning: PyPDF2 not installed. Install with: pip install PyPDF2")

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

def extract_pdf_filename(user_prompt):
    import re
    pdf_match = re.search(r'[\w\-\_\.]+\.pdf', user_prompt, re.IGNORECASE)
    if pdf_match:
        return pdf_match.group(0)
    return None

def read_local_pdf(pdf_path):
    if not PDF_SUPPORT:
        return None, "PyPDF2 not installed. Please install with: pip install PyPDF2"
    
    if not os.path.exists(pdf_path):
        return None, f"PDF file not found: {pdf_path}"
    
    try:
        text_content = ""
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            num_pages = len(pdf_reader.pages)
            
            for page_num in range(num_pages):
                page = pdf_reader.pages[page_num]
                text_content += page.extract_text() + "\n"
        
        return text_content.strip(), None
    except Exception as e:
        return None, f"Error reading PDF: {e}"

def search_wikipedia(query, limit=2):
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
            "exsectionformat": "plain",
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
                    "extract": page_data.get("extract", "")[:3000]
                })
        
        return pages
    except Exception as e:
        print(f"Error searching Wikipedia: {e}")
        return []

def search_arxiv(query, max_results=2):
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

def extract_problem_statement(paper):
    prompt = f"""Based on this scientific paper's abstract, identify and explain the RESEARCH PROBLEM:
Title: {paper['title']}
Abstract: {paper['abstract']}
Provide:
1. The main research problem or question being addressed
2. Why this problem is important
3. The gap in existing knowledge this study aims to fill
Write in complete paragraphs without any special formatting."""

    return call_llm(prompt,
                    system_message="You are a scientific writer. Write plain paragraphs suitable for LaTeX documents. Do NOT use markdown formatting like **, ##, *, bullet points, or numbered lists. Use complete sentences and flowing prose only.",
                    max_tokens=600)

def extract_methodology(paper):
    prompt = f"""Based on this scientific paper's abstract, describe the METHODOLOGY:
Title: {paper['title']}
Abstract: {paper['abstract']}
Describe the research design, data collection methods, analysis techniques, and any tools or frameworks mentioned.
Write in complete paragraphs without any special formatting."""

    return call_llm(prompt,
                    system_message="You are a scientific writer. Write plain paragraphs suitable for LaTeX documents. Do NOT use markdown formatting like **, ##, *, bullet points, or numbered lists. Use complete sentences and flowing prose only.",
                    max_tokens=600)

def extract_data_description(paper):
    prompt = f"""Based on this scientific paper's abstract, describe the DATA:
Title: {paper['title']}
Abstract: {paper['abstract']}
Describe the type of data used, data sources, sample size, dataset characteristics, and any preprocessing criteria. If specific details are not available, describe what can be inferred about the data requirements.
Write in complete paragraphs without any special formatting."""

    return call_llm(prompt,
                    system_message="You are a scientific writer. Write plain paragraphs suitable for LaTeX documents. Do NOT use markdown formatting like **, ##, *, bullet points, or numbered lists. Use complete sentences and flowing prose only.",
                    max_tokens=500)

def extract_results(paper):
    prompt = f"""Based on this scientific paper's abstract, describe the RESULTS and CONCLUSIONS:
Title: {paper['title']}
Abstract: {paper['abstract']}
Describe the main findings, key conclusions, implications, and any limitations mentioned.
Write in complete paragraphs without any special formatting."""

    return call_llm(prompt,
                    system_message="You are a scientific writer. Write plain paragraphs suitable for LaTeX documents. Do NOT use markdown formatting like **, ##, *, bullet points, or numbered lists. Use complete sentences and flowing prose only.",
                    max_tokens=700)

# Escapeuje specijalne LaTeX karaktere
def escape_latex(text):
    if not text:
        return ""
    
    replacements = {
        '&': r'\&',
        '%': r'\%',
        '$': r'\$',
        '#': r'\#',
        '_': r'\_',
        '{': r'\{',
        '}': r'\}',
        '~': r'\textasciitilde{}',
        '^': r'\textasciicircum{}',
        '\\': r'\textbackslash{}',
    }
    
    for char, replacement in replacements.items():
        text = text.replace(char, replacement)
    
    return text

# Generiše LaTeX dokument za naučni rad sa arXiv-a
def generate_latex_document(paper, problem, methodology, data, results):
    title = escape_latex(paper['title'])
    authors = escape_latex(', '.join(paper['authors'][:5]))
    if len(paper['authors']) > 5:
        authors += " et al."
    
    published = paper.get('published', '')[:10] if paper.get('published') else 'N/A'
    url = paper.get('url', 'N/A')
    categories = ', '.join(paper.get('categories', []))
    
    problem_text = escape_latex(problem) if problem else "Problem statement not available."
    methodology_text = escape_latex(methodology) if methodology else "Methodology description not available."
    data_text = escape_latex(data) if data else "Data description not available."
    results_text = escape_latex(results) if results else "Results not available."
    abstract_text = escape_latex(paper['abstract'])
    
    latex_content = r"""
    
\documentclass[11pt,a4paper]{article}

% Packages
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{geometry}
\usepackage{hyperref}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{enumitem}
\usepackage{xcolor}
\usepackage{fancyhdr}
\usepackage{titlesec}

% Page setup
\geometry{margin=1in}
\pagestyle{fancy}
\fancyhf{}
\rhead{Scientific Study Summary}
\lhead{Agent 4 Report}
\cfoot{\thepage}

% Colors
\definecolor{titlecolor}{RGB}{0,51,102}
\definecolor{sectioncolor}{RGB}{0,102,153}

% Title formatting
\titleformat{\section}{\Large\bfseries\color{sectioncolor}}{\thesection}{1em}{}
\titleformat{\subsection}{\large\bfseries\color{sectioncolor!80}}{\thesubsection}{1em}{}

\begin{document}

% Title Page
\begin{titlepage}
    \centering
    \vspace*{2cm}
    
    {\Huge\bfseries\color{titlecolor} Scientific Study Summary\par}
    \vspace{1cm}
    {\Large Generated by Agent 4\par}
    \vspace{2cm}
    
    \rule{\textwidth}{0.4pt}
    \vspace{0.5cm}
    
    {\LARGE\bfseries """ + title + r"""\par}
    
    \vspace{0.5cm}
    \rule{\textwidth}{0.4pt}
    
    \vspace{1.5cm}
    
    {\large\textbf{Authors:} """ + authors + r"""\par}
    \vspace{0.3cm}
    {\large\textbf{Published:} """ + published + r"""\par}
    \vspace{0.3cm}
    {\large\textbf{Categories:} """ + escape_latex(categories) + r"""\par}
    \vspace{0.3cm}
    {\large\textbf{URL:} \url{""" + url + r"""}\par}
    
    \vfill
    
    {\large Report Generated: """ + datetime.now().strftime("%B %d, %Y") + r"""\par}
    
\end{titlepage}

% Table of Contents
\tableofcontents
\newpage

% Abstract Section
\section{Abstract}
""" + abstract_text + r"""

% Problem Statement Section
\section{Research Problem}
""" + problem_text + r"""

% Methodology Section
\section{Methodology}
""" + methodology_text + r"""

% Data Section
\section{Data Description}
""" + data_text + r"""

% Results Section
\section{Results and Conclusions}
""" + results_text + r"""

% References Section
\section{References}
\begin{itemize}
    \item Original Paper: \url{""" + url + r"""}
    \item PDF: \url{""" + paper.get('pdf_url', 'N/A') + r"""}
\end{itemize}

\vfill
\begin{center}
\textit{This report was automatically generated by Agent 4 - PDF Report Generator}
\end{center}

\end{document}
"""
    
    return latex_content

def run_agent(user_prompt):
    vprint(f"\n{'='*60}")
    vprint(f"PDF REPORT GENERATOR AGENT")
    vprint(f"User Prompt: {user_prompt}")
    vprint(f"{'='*60}\n")
    
    pdf_filename = extract_pdf_filename(user_prompt)
    
    if pdf_filename:
        vprint(f"Step 1: Reading local PDF file: {pdf_filename}")
        pdf_content, error = read_local_pdf(pdf_filename)
        
        if error:
            return {"error": error}
        
        vprint(f"PDF read successfully ({len(pdf_content)} characters)\n")
        
        vprint("Step 2: Summarizing PDF content...")
        summary = summarize_pdf_content(pdf_content)
        vprint("Summary generated\n")
        
        vprint("Step 3: Evaluating summary completeness...")
        needs_more_info = check_summary_completeness(summary)
        
        additional_info = ""
        definitions_section = ""
        
        vprint("Step 4: [DYNAMIC HANDOFF] Calling Agent1 for key term definitions...")
        key_terms = extract_key_terms_from_pdf(pdf_content, summary)
        
        if key_terms:
            vprint(f"  Identified key terms: {', '.join(key_terms)}")
            vprint("  Requesting definitions from Agent1 (Wikipedia Definitions)...")
            
            definitions_result = agent1.run_agent(key_terms)
            definitions_section = f"\n\n=== KEY TERM DEFINITIONS (via Agent1) ===\n{definitions_result}"
            vprint(f"  Agent1 returned definitions for {len(key_terms)} terms\n")
        else:
            vprint("  No key terms identified for definitions\n")
        
        if needs_more_info:
            vprint("Summary appears brief. Searching for additional information...\n")
            
            topic = extract_topic_from_summary(summary)
            
            vprint("Step 5a: Searching Wikipedia for supplementary info...")
            wiki_pages = search_wikipedia(topic, limit=2)
            if wiki_pages:
                for page in wiki_pages:
                    additional_info += f"\n\nFrom Wikipedia ({page['title']}):\n{page['extract'][:1500]}"
                vprint(f"Found {len(wiki_pages)} Wikipedia articles\n")
            
            vprint("Step 5b: Searching arXiv for related papers...")
            arxiv_papers = search_arxiv(topic, max_results=2)
            if arxiv_papers:
                for paper in arxiv_papers:
                    additional_info += f"\n\nFrom arXiv ({paper['title']}):\n{paper['abstract']}"
                vprint(f"Found {len(arxiv_papers)} related papers\n")
        else:
            vprint("Summary is comprehensive enough.\n")
        
        vprint("Step 6: Generating report sections...")
        
        full_content = pdf_content[:8000] + additional_info + definitions_section
        
        problem = extract_problem_from_content(full_content)
        methodology = extract_methodology_from_content(full_content)
        data = extract_data_from_content(full_content)
        results = extract_results_from_content(full_content)
        
        paper = {
            'title': extract_title_from_content(pdf_content, pdf_filename),
            'authors': ['(extracted from local PDF)'],
            'abstract': summary,
            'published': '',
            'url': pdf_filename,
            'pdf_url': pdf_filename,
            'categories': []
        }
        
        vprint("\nStep 7: Generating LaTeX document...")
        latex_content = generate_latex_document_local(paper, summary, problem, methodology, data, results, additional_info + definitions_section)
        
        safe_title = "".join(c if c.isalnum() else "_" for c in pdf_filename.replace('.pdf', '')[:50])
        
        result_text = f"PDF Report generated from: {pdf_filename}\n\n"
        result_text += f"Summary:\n{summary[:800]}...\n\n"
        if additional_info:
            result_text += "Additional information was retrieved from Wikipedia and arXiv to supplement the content.\n\n"
        result_text += f"Problem Statement:\n{problem[:400]}...\n\n"
        result_text += f"Methodology:\n{methodology[:400]}...\n\n"
        result_text += f"Results:\n{results[:400]}...\n\n"
        result_text += "LaTeX code generated successfully.\n"
        
        return {"text": result_text, "latex_code": latex_content, "filename": safe_title}
    
    else:
        vprint("Step 1: Searching for scientific paper on arXiv...")
        papers = search_arxiv(user_prompt, max_results=1)
        
        if not papers:
            return {"error": "No paper found for the given query. If you want to analyze a local PDF, specify the filename (e.g., paper1.pdf)"}
        
        paper = papers[0]
        vprint(f"Found paper: {paper['title'][:60]}...\n")
        
        vprint("Step 2: Extracting problem statement...")
        problem = extract_problem_statement(paper)
        
        vprint("Step 3: Extracting methodology...")
        methodology = extract_methodology(paper)
        
        vprint("Step 4: Extracting data description...")
        data = extract_data_description(paper)
        
        vprint("Step 5: Extracting results...")
        results = extract_results(paper)
        
        vprint("\nStep 6: Generating LaTeX document...")
        latex_content = generate_latex_document(paper, problem, methodology, data, results)
        
        safe_title = "".join(c if c.isalnum() else "_" for c in paper['title'][:50])
        
        result_text = f"PDF Report for: {paper['title']}\n\n"
        result_text += f"Authors: {', '.join(paper['authors'][:3])}\n"
        result_text += f"Published: {paper.get('published', 'N/A')[:10]}\n"
        result_text += f"URL: {paper.get('url', 'N/A')}\n\n"
        
        result_text += f"Problem Statement:\n{problem[:500]}...\n\n"
        result_text += f"Methodology:\n{methodology[:500]}...\n\n"
        result_text += f"Data:\n{data[:500]}...\n\n"
        result_text += f"Results:\n{results[:500]}...\n\n"
        result_text += f"LaTeX code generated successfully.\n"
        
        return {"text": result_text, "latex_code": latex_content, "filename": safe_title}

def summarize_pdf_content(content):
    prompt = f"""Summarize this document content. Extract the main topic, key points, and conclusions.
Content:{content[:6000]}
Write a comprehensive summary in flowing paragraphs without any special formatting."""
    
    return call_llm(prompt,
                    system_message="You are a scientific document summarizer. Write plain paragraphs suitable for LaTeX documents. Do NOT use markdown formatting like **, ##, *, bullet points, or numbered lists. Use complete sentences and flowing prose only.",
                    max_tokens=1000)

def extract_key_terms_from_pdf(pdf_content, summary):
    prompt = f"""Analyze this document content and summary to extract 3-5 key technical terms or concepts that would benefit from definitions.
Summary: {summary[:1000]}
Document excerpt: {pdf_content[:2000]}
Focus on:
- Technical or scientific terms
- Domain-specific concepts
- Important methodologies or frameworks mentioned
- Key theories or models
Return ONLY the terms, comma-separated. Example: machine learning, neural networks, gradient descent
Key terms:"""
    
    result = call_llm(prompt,
                      system_message="Extract key technical terms that need definitions. Return comma-separated list only.",
                      max_tokens=150)
    
    if result:
        result = result.replace("Key terms:", "").replace("Terms:", "").strip()
        terms = [t.strip() for t in result.split(',') if t.strip() and len(t.strip()) > 2]
        stop_words = {'the', 'and', 'for', 'are', 'this', 'that', 'with', 'from', 'document', 'paper', 'study'}
        terms = [t for t in terms if t.lower() not in stop_words]
        return terms[:5]
    
    return []

def check_summary_completeness(summary):
    if not summary:
        return True
    if len(summary) < 300:
        return True
    incomplete_indicators = ['not available', 'not mentioned', 'unclear', 'not specified', 'insufficient']
    for indicator in incomplete_indicators:
        if indicator in summary.lower():
            return True
    return False

def extract_topic_from_summary(summary):
    prompt = f"""Extract the main research topic or subject from this summary. Return only 2-5 key words suitable for a search query.
Summary: {summary[:1000]}
Search topic:"""
    
    result = call_llm(prompt, system_message="Extract key search terms only.", max_tokens=50)
    return result if result else "research"

def extract_title_from_content(content, filename):
    prompt = f"""Extract the title of this document. If you can't find a clear title, use the filename as basis.
First 500 characters of document:{content[:500]}
Filename: {filename}
Document title:"""
    
    result = call_llm(prompt, system_message="Extract document titles.", max_tokens=100)
    return result if result else filename.replace('.pdf', '').replace('_', ' ')

def extract_problem_from_content(content):
    prompt = f"""Based on this content, identify and explain the main research problem or topic:{content[:4000]}
Describe the problem or topic and why it matters. Write in flowing paragraphs without any special formatting."""
    
    return call_llm(prompt,
                    system_message="You are a scientific writer. Write plain paragraphs suitable for LaTeX documents. Do NOT use markdown formatting like **, ##, *, bullet points, or numbered lists. Use complete sentences and flowing prose only.",
                    max_tokens=600)

def extract_methodology_from_content(content):
    prompt = f"""Based on this content, describe the methodology or approach used:{content[:4000]}
Describe the methods, techniques, or approach. Write in flowing paragraphs without any special formatting."""
    
    return call_llm(prompt,
                    system_message="You are a scientific writer. Write plain paragraphs suitable for LaTeX documents. Do NOT use markdown formatting like **, ##, *, bullet points, or numbered lists. Use complete sentences and flowing prose only.",
                    max_tokens=600)

def extract_data_from_content(content):
    prompt = f"""Based on this content, describe the data, sources, or materials used:{content[:4000]}
Describe the data or materials. Write in flowing paragraphs without any special formatting."""
    
    return call_llm(prompt,
                    system_message="You are a scientific writer. Write plain paragraphs suitable for LaTeX documents. Do NOT use markdown formatting like **, ##, *, bullet points, or numbered lists. Use complete sentences and flowing prose only.",
                    max_tokens=500)

def extract_results_from_content(content):
    prompt = f"""Based on this content, describe the main findings, results, and conclusions:{content[:4000]}
Describe the results and conclusions. Write in flowing paragraphs without any special formatting."""
    
    return call_llm(prompt,
                    system_message="You are a scientific writer. Write plain paragraphs suitable for LaTeX documents. Do NOT use markdown formatting like **, ##, *, bullet points, or numbered lists. Use complete sentences and flowing prose only.",
                    max_tokens=700)

def generate_latex_document_local(paper, summary, problem, methodology, data, results, additional_info):
    title = escape_latex(paper['title'])
    
    summary_text = escape_latex(summary) if summary else "Summary not available."
    problem_text = escape_latex(problem) if problem else "Problem statement not available."
    methodology_text = escape_latex(methodology) if methodology else "Methodology description not available."
    data_text = escape_latex(data) if data else "Data description not available."
    results_text = escape_latex(results) if results else "Results not available."
    
    additional_section = ""
    if additional_info:
        additional_text = escape_latex(additional_info[:2000])
        additional_section = r"""
\section{Supplementary Information}
The following information was gathered from external sources to provide additional context:

""" + additional_text
    
    latex_content = r"""
    
\documentclass[11pt,a4paper]{article}

% Packages
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{geometry}
\usepackage{hyperref}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{enumitem}
\usepackage{xcolor}
\usepackage{fancyhdr}
\usepackage{titlesec}

% Page setup
\geometry{margin=1in}
\pagestyle{fancy}
\fancyhf{}
\rhead{Document Analysis Report}
\lhead{Agent 4 Report}
\cfoot{\thepage}

% Colors
\definecolor{titlecolor}{RGB}{0,51,102}
\definecolor{sectioncolor}{RGB}{0,102,153}

% Title formatting
\titleformat{\section}{\Large\bfseries\color{sectioncolor}}{\thesection}{1em}{}
\titleformat{\subsection}{\large\bfseries\color{sectioncolor!80}}{\thesubsection}{1em}{}

\begin{document}

% Title Page
\begin{titlepage}
    \centering
    \vspace*{2cm}
    
    {\Huge\bfseries\color{titlecolor} Document Analysis Report\par}
    \vspace{1cm}
    {\Large Generated by Agent 4\par}
    \vspace{2cm}
    
    \rule{\textwidth}{0.4pt}
    \vspace{0.5cm}
    
    {\LARGE\bfseries """ + title + r"""\par}
    
    \vspace{0.5cm}
    \rule{\textwidth}{0.4pt}
    
    \vfill
    
    {\large Report Generated: """ + datetime.now().strftime("%B %d, %Y") + r"""\par}
    
\end{titlepage}

% Table of Contents
\tableofcontents
\newpage

% Summary Section
\section{Summary}
""" + summary_text + r"""

% Problem Statement Section
\section{Research Problem / Topic}
""" + problem_text + r"""

% Methodology Section
\section{Methodology / Approach}
""" + methodology_text + r"""

% Data Section
\section{Data / Materials}
""" + data_text + r"""

% Results Section
\section{Results and Conclusions}
""" + results_text + additional_section + r"""

\vfill
\begin{center}
\textit{This report was automatically generated by Agent 4 - PDF Report Generator}
\end{center}

\end{document}
"""
    
    return latex_content

if __name__ == "__main__":
    user_prompt = input("Enter the PDF filename or topic: ")
    run_agent(user_prompt)
