import os
import json
from   pptx     import Presentation
import pypandoc

def extract_text_from_file(file_path):
    """Extract text from PPTX or PPT file."""
    try:
        prs       = Presentation(file_path)
        text      = ""
        slide_num = 0
        for slide in prs.slides:
            slide_num += 1
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text:
                    text += shape.text + "\n"
        return text.strip(), slide_num
    except Exception:
        # Fallback to pypandoc for older formats
        try:
            text      = pypandoc.convert_file(file_path, 'plain')
            lines     = text.split('\n')
            slide_num = len([line for line in lines if line.strip()]) // 10
            return text.strip(), max(1, slide_num)
        except Exception as e:
            print(f"Error extracting from {file_path}: {e}")
            return "", 0

def preprocess_arabic_text(text):
    """Basic preprocessing for Arabic text."""
    # TODO: Add Farasa when setup is fixed
    return text

def chunk_text(text, chunk_size=800):
    """Chunk text into pieces of approx chunk_size characters."""
    chunks        = []
    words         = text.split()
    current_chunk = ""
    for word in words:
        if len(current_chunk) + len(word) + 1 <= chunk_size:
            current_chunk     += word + " "
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = word + " "
    if current_chunk:
        chunks.append(current_chunk.strip())
    return chunks

def process_pptx_files(directory, output_file="processed_data.json"):
    """Process all PPTX/PPT files in directory."""
    data = []
    for filename in os.listdir(directory):
        if filename.endswith((".pptx", ".ppt")):
            file_path = os.path.join(directory, filename)
            print(f"Processing {filename}...")
            text, total_slides = extract_text_from_file(file_path)
            if text:
                preprocessed_text = preprocess_arabic_text(text)
                chunks            = chunk_text(preprocessed_text)
                for i, chunk in enumerate(chunks):
                    data.append({
                        "text"    : chunk,
                        "metadata": {
                        "filename": filename,
                           "slide": i + 1
                        }
                    })
            else:
                print(f"No text found in {filename}")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    print(f"Processed data saved to {output_file}")

if __name__ == "__main__":
    lectures_dir = "Lectures"
    process_pptx_files(lectures_dir)
