# deep_researcher_agent.py
import re
import math
from collections import Counter

try:
    from fpdf import FPDF
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

# ----------------- Utils -----------------
def simple_sent_tokenize(text):
    return re.split(r'(?<=[.!?]) +', text)

def chunk_text(text, max_len=400):
    sentences = simple_sent_tokenize(text)
    chunks = []
    current_chunk = ""
    for sentence in sentences:
        if len(current_chunk) + len(sentence) > max_len:
            chunks.append(current_chunk.strip())
            current_chunk = sentence
        else:
            current_chunk += " " + sentence
    if current_chunk:
        chunks.append(current_chunk.strip())
    return chunks

def summarize_text(text, max_sentences=3):
    sentences = simple_sent_tokenize(text)
    return " ".join(sentences[:max_sentences])

def text_to_vector(text):
    words = re.findall(r'\w+', text.lower())
    return Counter(words)

def cosine_similarity(vec1, vec2):
    common = set(vec1.keys()) & set(vec2.keys())
    num = sum(vec1[k]*vec2[k] for k in common)
    sum1 = sum(v**2 for v in vec1.values())
    sum2 = sum(v**2 for v in vec2.values())
    if sum1 == 0 or sum2 == 0:
        return 0.0
    return num / (math.sqrt(sum1) * math.sqrt(sum2))

# ----------------- Deep Researcher -----------------
class DeepResearcher:
    def __init__(self, documents):
        self.data = []
        for doc_name, text in documents:
            chunks = chunk_text(text)
            for chunk in chunks:
                vector = text_to_vector(chunk)
                self.data.append((doc_name, chunk, vector))

    def retrieve_relevant_chunks(self, query, top_k=5):
        query_vec = text_to_vector(query)
        scored_chunks = []
        for i, (doc_name, chunk, vec) in enumerate(self.data):
            score = cosine_similarity(query_vec, vec)
            scored_chunks.append((score, doc_name, chunk))
        scored_chunks.sort(reverse=True, key=lambda x: x[0])
        return scored_chunks[:top_k]

    def answer_query(self, query, explain=True):
        relevant_chunks = self.retrieve_relevant_chunks(query)
        if not relevant_chunks:
            return "No relevant information found.", ""

        answer_parts = []
        explanation = []
        combined_text = ""
        for idx, (score, doc_name, chunk) in enumerate(relevant_chunks, 1):
            summary = summarize_text(chunk, max_sentences=4)
            answer_parts.append(f"**Point {idx}:** {summary}")
            explanation.append(f"[Doc: {doc_name}, Score: {score:.3f}] Keywords: {list(text_to_vector(query).keys())}")
            combined_text += " " + chunk

        overall_summary = summarize_text(combined_text, max_sentences=5)
        answer_parts.append(f"**Overall Summary:** {overall_summary}")

        answer_text = "\n\n".join(answer_parts)
        explanation_text = "\n".join(explanation) if explain else ""
        return answer_text, explanation_text

    def generate_markdown_report(self, query, answer_text, explanation_text=""):
        report = f"# Research Report\n\n**Query:** {query}\n\n"
        report += f"## Answer:\n{answer_text}\n\n"
        if explanation_text:
            report += f"## Reasoning Steps:\n{explanation_text}\n"
        return report

    def generate_pdf_report(self, query, answer_text, explanation_text="", pdf_name="research_report.pdf"):
        if not PDF_AVAILABLE:
            return None
        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.set_font("Arial", 'B', 16)
        pdf.multi_cell(0, 10, f"Research Report\n\nQuery: {query}\n\n")
        pdf.set_font("Arial", '', 12)
        pdf.multi_cell(0, 8, "Answer:\n" + answer_text + "\n\n")
        if explanation_text:
            pdf.multi_cell(0, 8, "Reasoning Steps:\n" + explanation_text + "\n")
        return pdf.output(dest='S').encode('latin1')  # returns PDF bytes

# ----------------- Main -----------------
def main():
    documents = [
        ("doc1", "Python is a high-level programming language. It is widely used for web development, data science, and automation. Python supports multiple programming paradigms including procedural, object-oriented, and functional programming."),
        ("doc2", "Machine learning allows computers to learn from data. Popular algorithms include decision trees, SVMs, and neural networks. ML is widely used in AI applications such as recommendation systems, image recognition, and natural language processing."),
        ("doc3", "AI research is rapidly growing. It includes natural language processing, computer vision, and reinforcement learning. AI applications are transforming industries including healthcare, finance, and transportation."),
        ("doc4", "Data science is the field of extracting knowledge from data. It combines statistics, machine learning, and domain knowledge. Visualization and data preprocessing are key steps in data science pipelines."),
        ("doc5", "Deep learning is a subset of machine learning that uses neural networks with multiple layers. It has achieved state-of-the-art performance in NLP, computer vision, and speech recognition.")
    ]

    agent = DeepResearcher(documents)
    print("=== Deep Researcher Agent ===")

    while True:
        query = input("\nEnter your research question (or type 'exit' to quit): ")
        if query.lower() in ['exit', 'quit']:
            print("Exiting agent. Goodbye!")
            break

        answer_text, explanation_text = agent.answer_query(query)
        print("\n=== Answer ===\n")
        print(answer_text)
        print("\n=== Reasoning Steps ===\n")
        print(explanation_text)

        # Markdown
        md_report = agent.generate_markdown_report(query, answer_text, explanation_text)
        print("\n=== Markdown Report ===\n")
        print(md_report)
        print("\nCopy the Markdown report from above.\n")

        # PDF (if available)
        if PDF_AVAILABLE:
            pdf_bytes = agent.generate_pdf_report(query, answer_text, explanation_text)
            print("PDF report generated as bytes. You can save it locally if allowed.")

if __name__ == "__main__":
    main()
