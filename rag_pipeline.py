import json
import numpy as np
import pickle
from   sklearn.feature_extraction.text import TfidfVectorizer
from   sklearn.metrics.pairwise        import cosine_similarity
import subprocess
import re

def load_data(file_path):
    """Load processed data from JSON."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def clean_arabic_text(text):
    """Basic cleaning for Arabic text."""
    # Remove Tashkeel
    p_tashkeel = re.compile(r'[\u0617-\u061A\u064B-\u0652]')
    text = re.sub(p_tashkeel, "", text)
    # Normalize elongations
    p_longation = re.compile(r'(.)\1+')
    subst = r"\1\1"
    text = re.sub(p_longation, subst, text)
    # Remove extra spaces and normalize
    text = re.sub(r'[^\w\s]', '', text).strip()
    return text

def create_embeddings(data, save_path='embeddings.pkl'):
    """Create TF-IDF embeddings and save."""
    texts = [clean_arabic_text(item['text']) for item in data]
    metadatas = [item['metadata'] for item in data]
    
    vectorizer = TfidfVectorizer()
    embeddings = vectorizer.fit_transform(texts).toarray()
    
    data_to_save = {
        'embeddings': embeddings,
        'texts'     : texts     ,
        'metadatas' : metadatas ,
        'vectorizer': vectorizer
    }
    
    with open(save_path, 'wb') as f:
        pickle.dump(data_to_save, f)
    
    print(f"Created TF-IDF embeddings for {len(data)} chunks and saved to {save_path}.")
    return embeddings, texts, metadatas, vectorizer

def retrieve(query, embeddings, texts, metadatas, vectorizer, top_k=3):
    """Retrieve top_k similar chunks for a query."""
    query_clean     = clean_arabic_text(query)
    query_embedding = vectorizer.transform([query_clean]).toarray()
    similarities    = cosine_similarity(query_embedding, embeddings)[0]
    top_indices     = np.argsort(similarities)[-top_k:][::-1]
    
    results = []
    for idx in top_indices:
        results.append({
            'text'      : texts[idx]    ,
            'metadata'  : metadatas[idx],
            'similarity': similarities[idx]
        })
    return results

def generate_response(query, context):
    """Generate response using Ollama API via curl."""
    prompt = f"Context: {context}\nQuestion: {query}\nAnswer:"
    try:
        result = subprocess.run(['curl', '-s', '-X', 'POST', 'http://localhost:11434/api/generate', '-H', 'Content-Type: application/json', '-d', json.dumps({
            'model'  : 'qwen2.5:1.5b',
            'prompt' : prompt,
            'stream' : False,
            'options': {'num_predict': 100}
        })], capture_output=True, text=True, timeout=120)
        if result.returncode == 0 and result.stdout:
            data_resp = json.loads(result.stdout)
            return data_resp['response']
        else:
            return f"Curl Error: {result.returncode} - {result.stderr}"
    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    data = load_data('processed_data.json')
    embeddings, texts, metadatas, vectorizer = create_embeddings(data)
    print("Ingestion complete. Ready for retrieval.")
    

    # Test full pipeline
    query   = "ما هو الفرق بين التشفير والفك؟"
    results = retrieve(query, embeddings, texts, metadatas, vectorizer, top_k=1)
    
    context = results[0]['text'][:100] if results else ""  # Limit context to 100 chars
    print(f"Context length: {len(context)}")
    print("Starting generation...")
    response= generate_response(query, context)
    print("Generation done.")
    
    print("Query:"   , query)
    print("Response:", response)
    print("Sources:")
    if results:
        res = results[0]
        print(f"- {res['metadata']['filename']} (Slide {res['metadata']['slide']})")
