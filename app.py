import os
import json
import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# ==========================================================
# ⚙️ 설정 및 4비트 양자화 모델 로드
# ==========================================================
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct" 
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"🚀 [{MODEL_NAME}] 4비트 양자화 모델 로딩 중... (Device: {device})")

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",
    quantization_config=quantization_config
)

# 모델의 입력 임베딩 레이어 추출 (단어의 의미적 위치를 담은 벡터 공간)
embeddings_layer = model.get_input_embeddings()

# ==========================================================
# 📂 정적 파일 서빙 (UI 통합)
# ==========================================================
@app.get("/")
async def read_index():
    return FileResponse('index.html')

# ==========================================================
# 🧠 의미론적 엔트로피(Semantic Entropy) 연산 로직
# ==========================================================
async def generate_with_entropy(prompt: str):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    input_ids = model_inputs.input_ids
    generated_ids = input_ids

    with torch.no_grad():
        token_buffer = []
        semantic_entropy_buffer = []
        alt_buffer = []

        for _ in range(512):
            outputs = model(generated_ids)
            next_token_logits = outputs.logits[:, -1, :]
            
            # 1. 원본 섀넌 엔트로피 계산
            probs = torch.softmax(next_token_logits, dim=-1)
            log_probs = torch.log_softmax(next_token_logits, dim=-1)
            raw_entropy = -torch.sum(probs * log_probs, dim=-1).item()
            
            # 다음 토큰 선택
            next_token_id = torch.argmax(next_token_logits, dim=-1).unsqueeze(-1)
            generated_ids = torch.cat([generated_ids, next_token_id], dim=-1)
            
            token_val = next_token_id.item()
            if token_val == tokenizer.eos_token_id:
                break

            # 2. Top-3 후보군 추출
            top_probs, top_indices = torch.topk(probs, 3)
            alternatives = []
            for p, idx in zip(top_probs[0], top_indices[0]):
                alternatives.append({
                    "token": tokenizer.decode([idx.item()]),
                    "prob": round(p.item() * 100, 1)
                })

            # ====================================================
            # 💡 [핵심 알고리즘] 의미론적 엔트로피 보정(Penalty)
            # ====================================================
            # Top-3 토큰들의 임베딩 벡터 가져오기
            top3_vectors = embeddings_layer(top_indices[0]) # Shape: (3, hidden_size)
            
            # 벡터 간의 코사인 유사도 계산 (0-1, 0-2, 1-2 쌍)
            sim_01 = F.cosine_similarity(top3_vectors[0].unsqueeze(0), top3_vectors[1].unsqueeze(0)).item()
            sim_02 = F.cosine_similarity(top3_vectors[0].unsqueeze(0), top3_vectors[2].unsqueeze(0)).item()
            sim_12 = F.cosine_similarity(top3_vectors[1].unsqueeze(0), top3_vectors[2].unsqueeze(0)).item()
            
            # 세 후보군 간의 평균 유사도 산출 (음수 방지를 위해 0 이상으로 클리핑)
            avg_sim = max(0.0, (sim_01 + sim_02 + sim_12) / 3.0)
            
            # 최종 의미론적 엔트로피: 유사도가 높을수록(유의어) 스코어를 강하게 깎아냄
            semantic_entropy = raw_entropy * (1.0 - avg_sim)
            # ====================================================

            # 버퍼에 정보 저장
            token_buffer.append(token_val)
            semantic_entropy_buffer.append(semantic_entropy)
            alt_buffer.append(alternatives)
            
            decoded_string = tokenizer.decode(token_buffer)
            
            # 글자 깨짐 방지 디코딩 로직
            if '\ufffd' not in decoded_string or len(token_buffer) >= 4:
                # 보정된 엔트로피 대푯값 사용
                chunk_entropy = max(semantic_entropy_buffer)
                
                data = {
                    "token": decoded_string,
                    "entropy": round(chunk_entropy, 4),
                    "alternatives": alt_buffer[-1]
                }
                yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                
                # 버퍼 초기화
                token_buffer = []
                semantic_entropy_buffer = []
                alt_buffer = []

# ==========================================================
# 🔌 API 엔드포인트
# ==========================================================
@app.post("/api/generate")
async def generate_endpoint(request: Request):
    body = await request.json()
    prompt = body.get("prompt", "")
    return StreamingResponse(generate_with_entropy(prompt), media_type="text/event-stream")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

