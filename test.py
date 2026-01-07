import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import login


# ======================================
# Hugging Face Login (from secrets)
# ======================================
HF_TOKEN = st.secrets.get("HF_TOKEN")

if HF_TOKEN:
    login(token=HF_TOKEN)
else:
    st.warning("⚠️ Hugging Face token not found in secrets.")


# ======================================
# CPU Safety Settings
# ======================================
torch.set_num_threads(2)

MODEL_ID = "cropinailab/aksara_v1"


# ======================================
# Streamlit Page Config
# ======================================
st.set_page_config(
    page_title="🌱 Agricultural Disease Advisor",
    page_icon="🌱",
    layout="wide",
)


# ======================================
# Load Model (Cached)
# ======================================
@st.cache_resource(show_spinner=True)
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        use_fast=True,
    )

    # 🔴 Critical fix
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )

    model.eval()
    return tokenizer, model


with st.spinner("🔄 Loading agricultural AI model (CPU)..."):
    tokenizer, model = load_model()


# ======================================
# Generation Function
# ======================================
def generate_agri_response(plant, disease):
    prompt = f"""
You are an agricultural expert specializing in plant pathology, crop nutrition, and safe farm management.

Plant: {plant}
Issue: {disease}

Provide safe, scientifically accurate advice using this structure:

1. About the Disease
2. Symptoms
3. Safe & Legal Treatment Options (NO dosages)
4. Prevention
5. Nutrient Requirements
6. Fertilizer Recommendations (NO dosages)
7. Additional Good Practices
"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        padding=True,
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=False,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id,
        )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    if text.startswith(prompt):
        return text[len(prompt):].strip()

    return text.strip()


# ======================================
# Streamlit UI
# ======================================
st.title("🌱 Agricultural Disease Advisor")
st.markdown(
    """
This AI assistant provides **safe, scientific, and legal agricultural guidance**  
for plant diseases and nutrient management.

⚠️ *Always consult local agricultural experts before applying treatments.*
"""
)

col1, col2 = st.columns([1, 2])

with col1:
    plant = st.text_input("🌾 Plant / Crop", placeholder="Potato")
    disease = st.text_input("🦠 Disease / Issue", placeholder="Late Blight")

    generate_btn = st.button("🔍 Generate Advice", type="primary")

with col2:
    output_box = st.empty()

if generate_btn:
    if not plant or not disease:
        st.warning("Please enter both plant and disease.")
    else:
        with st.spinner("🧠 Generating expert advice... (CPU may take time)"):
            response = generate_agri_response(plant, disease)
            output_box.markdown(response)


# ======================================
# Footer
# ======================================
st.markdown("---")
st.caption(
    "⚠️ Educational use only • No chemical dosages provided • CPU-based inference"
)
