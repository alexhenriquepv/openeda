from pypdf import PdfReader

def extract_pdf():
    reader = PdfReader("Qualificação.pdf")
    text = ""
    for idx, page in enumerate(reader.pages):
        text += f"--- Page {idx+1} ---\n"
        text += page.extract_text() or ""
        text += "\n\n"
    
    with open("qualificacao_text.txt", "w", encoding="utf-8") as f:
        f.write(text)

if __name__ == "__main__":
    extract_pdf()
