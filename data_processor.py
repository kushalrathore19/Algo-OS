import json
import time
import pandas as pd
import re
import os
from transformers import pipeline

# --- CONFIGURATION ---
DATA_ROOT = "algo_mind_data"
RELEVANT_KEYWORDS = [
    "python", "java", "c++", "sql", "dbms", "recursion", "array", 
    "linked list", "tree", "graph", "machine learning", "pandas", 
    "numpy", "error", "bug", "fix", "code", "algorithm", "normalization",
    "debug", "compile", "loop", "function", "class"
]

# Initialize Zero-Shot Classifier (Lazy load)
print("Loading AI Classifier...")
try:
    classifier = pipeline("zero-shot-classification", model="valhalla/distilbart-mnli-12-1")
except Exception as e:
    print(f"Warning: Classifier failed to load (Offline?): {e}")
    classifier = None

if not os.path.exists(DATA_ROOT):
    os.makedirs(DATA_ROOT)

def is_relevant_basic(text):
    """Layer 1: Fast Keyword Check"""
    if not isinstance(text, str): 
        return False
    return any(keyword in text.lower() for keyword in RELEVANT_KEYWORDS)

def is_relevant_ai(text):
    """Layer 2: Semantic AI Check"""
    if classifier is None: return True # Fallback
    if len(text) < 50: return False
    
    labels = ["software engineering coding problem", "casual conversation cooking travel"]
    result = classifier(text[:500], candidate_labels=labels)
    return result['labels'][0] == "software engineering coding problem"

def smart_compress(text):
    """Reduces data size by removing code bloat"""
    if not text: return ""
    text = re.sub(r'```.*?```', ' [CODE_BLOCK] ', text, flags=re.DOTALL)
    text = " ".join(text.split())
    if len(text) > 200:
        return text[:100] + "..." + text[-50:]
    return text

def get_user_folder(user_id):
    """Creates/Returns user-specific folder"""
    user_path = os.path.join(DATA_ROOT, user_id)
    if not os.path.exists(user_path): 
        os.makedirs(user_path)
    return user_path

def save_toon(df, user_id, session_id=None):
    """
    Saves data to a specific SESSION file.
    Format: chat_[TIMESTAMP].toon
    """
    user_path = get_user_folder(user_id)
    
    # If no session ID provided, it generates one based on current time
    if not session_id:
        session_id = str(int(time.time()))
        
    filename = os.path.join(user_path, f"chat_{session_id}.toon")
    
    # Append mode ('a') allows adding to the same session file if called multiple times quickly
    # 'w': if want to overwrite. 'a' is safer for chat streams.
    with open(filename, 'a', encoding='utf-8') as f:
        for index, row in df.iterrows():
            ts = row.get('ts', int(time.time()))
            uid = row.get('uid', user_id)
            act = row.get('act', 0)
            length = row.get('len', 0)
            topic = row.get('topic', 'General')
            text = row.get('text_snippet', row.get('text', ''))
            
            # Pipe-delimited TOON format
            f.write(f"{ts}|{uid}|{act}|{length}|{topic}|{text}\n")

def load_toon(user_id):
    """
    Loads ALL history for a user by reading every file in their folder.
    """
    user_path = get_user_folder(user_id)
    all_data = []
    
    if os.path.exists(user_path):
        for file in os.listdir(user_path):
            if file.endswith(".toon"):
                try:
                    file_path = os.path.join(user_path, file)
                    # Read each file
                    df = pd.read_csv(file_path, sep='|', names=['ts', 'uid', 'act', 'len', 'topic', 'text_snippet'])
                    all_data.append(df)
                except:
                    pass
    
    if all_data:
        return pd.concat(all_data, ignore_index=True)
    return pd.DataFrame(columns=['ts', 'uid', 'act', 'len', 'topic', 'text_snippet'])

def process_chatgpt_export(file_path, user_id="u_me"):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
            
        print(f"Scanning {len(raw_data)} conversations...")
        all_new_data = []

        # Process limit for demo speed
        for convo in raw_data[:15]: 
            # Use ChatGPT's conversation ID as the session filename
            convo_id = convo.get('id', f"import_{int(time.time())}")
            
            session_events = []
            
            for node in convo['mapping'].values():
                message = node.get('message')
                if message and message.get('content') and message['content'].get('content_type') == 'text':
                    text_parts = message['content']['parts']
                    if text_parts:
                        raw_text = str(text_parts[0])
                        
                        # Layer 1 Filter
                        if is_relevant_basic(raw_text):
                            author = message['author']['role']
                            action_type = 1 if author == 'user' else 2
                            
                            topic = "General"
                            if "recursion" in raw_text.lower(): topic = "Recursion"
                            elif "sql" in raw_text.lower(): topic = "SQL"
                            
                            entry = {
                                'ts': int(message['create_time']),
                                'uid': user_id,
                                'act': action_type,
                                'len': len(raw_text),
                                'topic': topic,
                                'text_snippet': smart_compress(raw_text)
                            }
                            session_events.append(entry)
                            all_new_data.append(entry)
            
            # Save this specific conversation to its own file
            if session_events:
                session_df = pd.DataFrame(session_events)
                save_toon(session_df, user_id, session_id=convo_id)
        
        return pd.DataFrame(all_new_data)

    except Exception as e:
        print(f"Error: {e}")
        return pd.DataFrame()