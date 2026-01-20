import streamlit as st
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pypdf import PdfReader
import subprocess
import json
import re

# Functions from rag_pipeline.py
def load_data(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def clean_arabic_text(text):
    p_tashkeel = re.compile(r'[\u0617-\u061A\u064B-\u0652]')
    text = re.sub(p_tashkeel, "", text)
    p_longation = re.compile(r'(.)\1+')
    subst = r"\1\1"
    text = re.sub(p_longation, subst, text)
    text = re.sub(r'[^\w\s]', '', text).strip()
    return text

def create_embeddings(data, save_path='embeddings.pkl'):
    texts = [clean_arabic_text(item['text']) for item in data]
    metadatas = [item['metadata'] for item in data]
    
    vectorizer = TfidfVectorizer()
    embeddings = vectorizer.fit_transform(texts).toarray()
    
    data_to_save = {
        'embeddings': embeddings,
        'texts': texts,
        'metadatas': metadatas,
        'vectorizer': vectorizer
    }
    
    with open(save_path, 'wb') as f:
        pickle.dump(data_to_save, f)
    
    return embeddings, texts, metadatas, vectorizer

def retrieve(query, embeddings, texts, metadatas, vectorizer, top_k=3):
    query_clean = clean_arabic_text(query)
    query_embedding = vectorizer.transform([query_clean]).toarray()
    similarities = cosine_similarity(query_embedding, embeddings)[0]
    top_indices = np.argsort(similarities)[-top_k:][::-1]
    
    results = []
    for idx in top_indices:
        results.append({
            'text': texts[idx],
            'metadata': metadatas[idx],
            'similarity': similarities[idx]
        })
    return results

def generate_response(query, context):
    prompt = f"Context: {context}\nQuestion: {query}\nAnswer:"
    try:
        result = subprocess.run(['curl', '-s', '-X', 'POST', 'http://localhost:11434/api/generate', '-H', 'Content-Type: application/json', '-d', json.dumps({
            'model': 'qwen2.5:1.5b',
            'prompt': prompt,
            'stream': False,
            'options': {'num_predict': 50}
        })], capture_output=True, text=True, timeout=120)
        if result.returncode == 0 and result.stdout:
            data_resp = json.loads(result.stdout)
            return data_resp['response']
        else:
            return f"Error: {result.stderr}"
    except Exception as e:
        return f"Error: {e}"

# Streamlit app
st.title("Lecture-Saver 3000: Arabic NLP Chat")

# PDF Upload
uploaded_file = st.file_uploader("Upload a PDF file", type="pdf")
if uploaded_file is not None:
    # Extract text
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    
    # Process text
    cleaned_text = clean_arabic_text(text)
    # Filter lines with high Arabic content
    lines = cleaned_text.split('\n')
    filtered_lines = []
    for line in lines:
        arabic_chars = sum(1 for c in line if '\u0600' <= c <= '\u06FF')
        total_chars = len(line.replace(' ', ''))
        if total_chars > 10 and arabic_chars / total_chars > 0.5:  # >50% Arabic
            filtered_lines.append(line)
    cleaned_text = '\n'.join(filtered_lines[:10])  # Limit to first 10 Arabic-rich lines
    words = cleaned_text.split()
    chunks = []
    chunk_size = 200  # Shorter chunks
    current_chunk = ""
    for word in words:
        if len(current_chunk) + len(word) + 1 <= chunk_size:
            current_chunk += word + " "
        else:
            chunks.append(current_chunk.strip())
            current_chunk = word + " "
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    data = [{"text": chunk, "metadata": {"filename": uploaded_file.name, "page": i+1}} for i, chunk in enumerate(chunks)]
    
    # Create embeddings
    embeddings, texts, metadatas, vectorizer = create_embeddings(data)
    st.session_state['embeddings'] = embeddings
    st.session_state['texts'] = texts
    st.session_state['metadatas'] = metadatas
    st.session_state['vectorizer'] = vectorizer
    st.success(f"PDF processed into {len(chunks)} chunks! Ready to chat.")

# Chat interface
if 'embeddings' in st.session_state:
    user_query = st.text_input("Ask a question about the PDF:")
    if user_query:
        results = retrieve(user_query, st.session_state['embeddings'], st.session_state['texts'], st.session_state['metadatas'], st.session_state['vectorizer'], top_k=1)
        context = results[0]['text'][:100] if results else ""  # Shorter context
        st.write(f"Retrieved context: {context[:50]}...")
        response = generate_response(user_query, context)
        
        st.write("**Response:**", response)
        st.write("**Source:**", f"{results[0]['metadata']['filename']} (Page {results[0]['metadata']['page']})" if results else "No source")
        
        # Add to chat history
        if 'chat' not in st.session_state:
            st.session_state['chat'] = []
        st.session_state['chat'].append({"query": user_query, "response": response, "source": f"{results[0]['metadata']['filename']} (Page {results[0]['metadata']['page']})" if results else "No source"})
    
    # Display chat history
    if 'chat' in st.session_state:
        st.subheader("Chat History")
        for msg in st.session_state['chat']:
            st.write(f"**Q:** {msg['query']}")
            st.write(f"**A:** {msg['response']}")
            st.write(f"**Source:** {msg['source']}")
            st.write("---")