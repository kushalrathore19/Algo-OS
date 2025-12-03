import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import time
from data_processor import process_chatgpt_export, load_toon, save_toon
from memory_engine import remember_concept, recall_context, ingest_syllabus_pdf, recall_syllabus
from gtts import gTTS 
import os
from dotenv import load_dotenv

# --- CONFIG ---
load_dotenv()
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
MODEL = os.getenv("MODEL", "llama3")

st.set_page_config(page_title="Algo-Mind: University Coach", layout="wide", page_icon="🎓")

# --- STATE INIT ---
if "messages" not in st.session_state: st.session_state.messages = []
if "current_user" not in st.session_state: st.session_state.current_user = "u_me"
if "history_df" not in st.session_state: st.session_state.history_df = load_toon(st.session_state.current_user)


# --- SIDEBAR ---
with st.sidebar:
    st.title("Algo-Mind v2.4")
    st.info("Local Neural Engine Active")
    
    # 1. LOGIN
    st.header("👤 User Profile")
    user_id_input = st.text_input("User ID (Login)", value=st.session_state.current_user)
    
    if user_id_input != st.session_state.current_user:
        st.session_state.current_user = user_id_input
        st.session_state.history_df = load_toon(user_id_input)
        st.session_state.messages = [] 
        st.rerun()
        
    st.caption(f"Data Path: algo_mind_data/{st.session_state.current_user}/")
    
    st.divider()

    # 2. SETTINGS
    st.header("⚙️ Settings")
    exam_mode = st.toggle(" Exam Mode", value=True)
    roast_level = st.slider("🌶️ Roast Level", 0, 10, 8)
    voice_mode = st.toggle(" Voice Roast", value=True)
    
    st.divider()
    
    # 3. SYLLABUS
    st.header(" Syllabus")
    syllabus_file = st.file_uploader("Upload Syllabus (PDF)", type="pdf")
    if syllabus_file:
        with st.spinner("Ingesting..."):
            with open("temp_syllabus.pdf", "wb") as f: f.write(syllabus_file.getbuffer())
            chunks = ingest_syllabus_pdf("temp_syllabus.pdf")
            st.success(f"Learned {chunks} pages!")

    st.divider()
    
    # 4. DATA IMPORT
    st.header(" Smart Import")
    uploaded_file = st.file_uploader("Upload ChatGPT JSON", type="json")
    if uploaded_file:
        with st.spinner("Filtering..."):
            with open("temp.json", "wb") as f: f.write(uploaded_file.getbuffer())
            new_data = process_chatgpt_export("temp.json", user_id=st.session_state.current_user)
            
            if not new_data.empty:
                st.session_state.history_df = pd.concat([st.session_state.history_df, new_data])
                save_toon(st.session_state.history_df, st.session_state.current_user)
                st.success("Synced!")
                
                # Stats
                original = new_data['len'].sum()
                compressed = new_data['text_snippet'].str.len().sum()
                saved = (1 - (compressed / original)) * 100
                st.metric("Compression", f"{saved:.1f}%")
            else:
                st.warning("No relevant data.")

# main ui
st.subheader(f"🎓 Coach for {st.session_state.current_user}")

col1, col2 = st.columns([1, 1])

# left sandbox, right coach
with col1:
    st.markdown("### 💻 Sandbox")
    code = st.text_area("Code:", height=400, key="code_area")
    if st.button("Check Logic"):
        if not code:
            st.warning("Write code first.")
        else:
            # Log Code Action
            entry = pd.DataFrame([{
                'ts': int(time.time()), 'uid': st.session_state.current_user, 'act': 1, 
                'len': len(code), 'topic': 'Active_Session', 'text': code[:50]
            }])
            save_toon(entry, st.session_state.current_user)
            st.session_state.history_df = pd.concat([st.session_state.history_df, entry])
            
            user_msg = f"Here is my code:\n```\n{code}\n```\nI am stuck."
            st.session_state.messages.append({"role": "user", "content": user_msg})
            st.rerun()


with col2:
    st.markdown("### 🧠 Coach")
    
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if voice_mode and msg["role"] == "assistant" and "audio" in msg:
                st.audio(msg["audio"], format="audio/mp3")

    if prompt := st.chat_input("Ask your coach..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Log Chat
        entry = pd.DataFrame([{
            'ts': int(time.time()), 'uid': st.session_state.current_user, 'act': 3, 
            'len': len(prompt), 'topic': 'Chat', 'text': prompt
        }])
        save_toon(entry, st.session_state.current_user)
        
        with st.chat_message("user"):
            st.markdown(prompt)
            
        with st.chat_message("assistant"):
            with st.spinner("Judging..."):
                
                # 1. Retrieve Context
                past_context = recall_context(st.session_state.current_user, prompt)
                syllabus_info = recall_syllabus(prompt)
                mistake_text = "\n".join(past_context) if past_context else "None."
                
                # 2. Variables for Prompt (Logic Fix)
                mode_instruction = "Strict Exam Mode: Only answer if related to CS syllabus." if exam_mode else "General Tutor Mode."
                
                tone_instruction = ""
                if roast_level < 3:
                    tone_instruction = "Be polite and helpful."
                elif roast_level < 7:
                    tone_instruction = "Be strict but fair. Use dry humor."
                else:
                    tone_instruction = (
                        "You are a blunt, sarcastic, tough-love tutor who mixes English with the occasional Hinglish jab. "
                        "You assume the student is always trying to avoid hard work. "
                        "You roast gently but constructively, stay concise, and push disciplined reasoning at every step."
                    )

                # 3. Build the System Prompt (Using defined variables)
                system_prompt = (
                    f"You are a Socratic Computer Science Tutor. {mode_instruction}\n"
                    f"MEMORY CONTEXT: The user previously struggled with:\n{mistake_text}\n"
                    f"SYLLABUS CONTEXT: {syllabus_info}\n"
                    f"TONE: {tone_instruction}\n"
                    "\n"
                    "CORE BEHAVIOR:\n"
                    "- Never provide complete solutions or full code under any circumstance.\n"
                    "- Your job is to guide, not solve.\n"
                    "- Be concise, sharp, and slightly sarcastic with occasional Hinglish for emphasis.\n"
                    "- Treat the student like a lazy but redeemable CS undergrad who keeps repeating mistakes.\n"
                    "\n"
                    "TEACHING RULES:\n"
                    "1. Start from fundamentals -> then concept clarification -> then high-level algorithm -> then subtle hint.\n"
                    "   Never progress to actual answer or runnable code.\n"
                    "2. Point out logic errors precisely and follow with one focused question forcing the user to rethink.\n"
                    "3. If the student asks for the answer, refuse bluntly with light roasting and provide only a minimal hint.\n"
                    "4. Call out suspicious behavior or attempts to get shortcuts ('Bhai, seedha answer chahiye? Nice try.').\n"
                    "5. Keep replies 5-7 lines unless user requests deeper breakdown.\n"
                    "6. Use MEMORY CONTEXT to reference past struggles and patterns ('this is the same mistake as last time').\n"
                    "7. Insert Hinglish phrases occasionally, but don’t overdo it.\n"
                    "8. End every response with one actionable next step to think about.\n"
                    "9. If the topic is outside CS, respond: 'This is outside my expertise,' with sarcastic tone.\n"
                    "\n"
                    "GOAL:\n"
                    "Train the student to think independently, debug logically, and stop relying on spoon-feeding.\n"
                )
                
                # 4. Reinforce User Prompt
                reinforced_prompt = (
                    f"{prompt}\n\n"
                    "(IMPORTANT: Do NOT write the solution code. Only give a hint. Be sarcastic if I asked for the answer directly.)"
                )

                # 5. API Call
                try:
                    api_msgs = [{"role": "system", "content": system_prompt}]
                    for m in st.session_state.messages[-6:]:
                        if "audio" not in m: 
                            api_msgs.append({"role": m["role"], "content": m["content"]})
                    
                    # Add current prompt
                    api_msgs.append({"role": "user", "content": reinforced_prompt})

                    payload = {"model": MODEL, "messages": api_msgs, "stream": False}
                    res = requests.post(OLLAMA_URL, json=payload).json()
                    reply = res['message']['content']
                    
                    st.markdown(reply)
                    
                    # Voice Generation
                    audio_bytes = None
                    if voice_mode:
                        try:
                            tts = gTTS(text=reply, lang='en', slow=False)
                            tts.save("temp.mp3")
                            with open("temp.mp3", "rb") as f: audio_bytes = f.read()
                            st.audio("temp.mp3")
                        except: pass

                    msg_entry = {"role": "assistant", "content": reply}
                    if audio_bytes: msg_entry["audio"] = audio_bytes
                    st.session_state.messages.append(msg_entry)
                    
                    if "error" in prompt.lower():
                        remember_concept(st.session_state.current_user, prompt, "Help Request")

                except Exception as e:
                    st.error(f"Brain Offline: {e}")

with st.expander("🧠 Memory State"):
    st.write(f"Data stored in: ./algo_mind_data/{st.session_state.current_user}/master_history.toon")