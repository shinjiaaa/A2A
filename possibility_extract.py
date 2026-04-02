import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import re

# ==========================================
# ⚙️ 0. 환경 설정 및 모델 로드
# ==========================================
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
print(f"🚀 [{MODEL_NAME}] 모델 로딩 중...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, 
    dtype=torch.float16, # 최신 버전에 맞춘 dtype
    device_map="auto"
)

# ==========================================
# 🧠 Step 1: 텍스트 생성 및 Token-level Entropy 계산
# ==========================================
def generate_with_entropy(prompt: str, max_new_tokens: int = 512):
    """프롬프트를 받아 답변을 생성하고, 각 토큰의 섀넌 엔트로피를 계산합니다."""
    
    messages = [{"role": "user", "content": prompt}]
    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            return_dict_in_generate=True,
            output_scores=True,
            do_sample=True,
            temperature=0.7
        )

    gen_sequences = outputs.sequences[:, inputs.input_ids.shape[-1]:]
    generated_text = tokenizer.decode(gen_sequences[0], skip_special_tokens=True)

    entropies = []
    generated_tokens = []
    
    for i, score in enumerate(outputs.scores):
        probs = F.softmax(score, dim=-1)
        log_probs = F.log_softmax(score, dim=-1)
        
        # NaN 방지 처리: 0 * -inf를 0.0으로 치환
        p_log_p = probs * log_probs
        p_log_p = torch.nan_to_num(p_log_p, nan=0.0)
        
        entropy = -p_log_p.sum(dim=-1).item()
        entropies.append(entropy)
        
        token_str = tokenizer.decode(gen_sequences[0][i])
        generated_tokens.append(token_str)

    return generated_text, generated_tokens, entropies

# ==========================================
# ✂️ Step 2: Claim (주장/사실) 추출 (파싱 로직 강화 버전)
# ==========================================
def extract_claims(generated_text: str):
    """생성된 답변을 여러 개의 독립적인 검증 가능한 사실(Claim)로 쪼갭니다."""
    extraction_prompt = f"""
다음 텍스트를 읽고, 사실 검증이 필요한 핵심 주장(Claim)이나 정보들을 개별 문장으로 분리해서 목록으로 만들어주세요.
부연 설명 없이 각 주장은 '- ' 기호로 시작해야 합니다.

[텍스트]
{generated_text}

[핵심 주장 목록]
"""
    messages = [{"role": "user", "content": extraction_prompt}]
    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.3)
        
    result_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)
    
    # 💡 디버깅: LLM이 실제로 뭐라고 대답했는지 눈으로 확인하기
    print(f"\n[💡 디버그: LLM의 Step 2 원본 출력]\n{result_text}\n")
    
    claims = []
    for line in result_text.split('\n'):
        line = line.strip()
        
        # 정규식(Regex)을 사용하여 '- ', '* ', '1. ', '2. ' 같은 시작 기호를 모두 무시하고 텍스트만 추출
        cleaned = re.sub(r'^([-*•]|\d+\.)\s+', '', line).strip()
        
        # 빈 줄이거나, "다음과 같습니다:" 같은 대화형 문구는 걸러내기 (10글자 이상만 취급)
        if len(cleaned) > 10 and not cleaned.endswith(":"):
            claims.append(cleaned)
            
    return claims

# ==========================================
# 🕵️ Step 3: A2A 검증용 질문 생성
# ==========================================
def generate_questions_from_claims(claims: list):
    """추출된 Claim들을 검증하기 위한 날카로운 질문을 생성합니다."""
    questions = []
    for claim in claims:
        # 문맥이 잘린 짧은 쓰레기 데이터 스킵
        if len(claim) < 10: 
            continue
            
        prompt = f"""
주어진 '사실'의 진위를 판별하기 위한 질문을 하나만 만들어주세요. 절대 다른 부연 설명을 덧붙이지 마세요.

[사실]
{claim}

[질문]
"""
        messages = [{"role": "user", "content": prompt}]
        input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=50, temperature=0.3)
            
        question = tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True).strip()
        questions.append((claim, question))
        
    return questions

# ==========================================
# ⚖️ Step 4: [추가] 의미론적 일치도(LLM-as-a-Judge) 검사
# ==========================================
def check_semantic_similarity(claim: str, answer: str):
    """원래 주장(Claim)과 재답변(Answer)의 의미가 일치하는지 LLM에게 물어봅니다."""
    prompt = f"""
다음 [주장]과 [답변]의 의미가 일치하는지 판단해주세요.
만약 답변이 주장을 지지하거나 같은 의미라면 '일치', 모른다고 하거나 다른 소리를 하면 '불일치'라고만 대답하세요.

[주장] {claim}
[답변] {answer}

결과(일치/불일치):"""
    
    messages = [{"role": "user", "content": prompt}]
    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=10, temperature=0.1)
        
    result = tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True).strip()
    return "일치" in result

# ==========================================
# 🚀 메인 실행 파이프라인
# ==========================================
if __name__ == "__main__":
    user_prompt = "다익스트라 알고리즘과 벨만-포드 알고리즘의 차이점과 각각의 시간 복잡도에 대해 설명해줘."
    
    print("\n" + "="*50)
    print("▶ Step 1: 초기 답변 생성 (화이트박스 엔트로피 측정)")
    print("="*50)
    
    text, tokens, entropies = generate_with_entropy(user_prompt, max_new_tokens=1024)
    print(f"\n[생성된 답변]\n{text}\n")
    
    print("\n" + "="*50)
    print("▶ Step 2: 검증용 Claim 추출")
    print("="*50)
    
    claims = extract_claims(text)
    for i, claim in enumerate(claims, 1):
        print(f"Claim {i}: {claim}")
        
    print("\n" + "="*50)
    print("▶ Step 3: A2A 검증 질문 생성")
    print("="*50)
    
    qa_pairs = generate_questions_from_claims(claims)
    for claim, question in qa_pairs:
        print(f"\n[주장] {claim}\n👉 [질문] {question}")
        
    print("\n" + "="*60)
    print("▶ Step 4: 최종 교차 검증 (Entropy + Semantic Similarity)")
    print("="*60)
    
    for idx, (claim, question) in enumerate(qa_pairs, 1):
        print(f"\n[{idx}번째 Claim 검증 시작]")
        print(f"📝 원본 주장: {claim}")
        print(f"❓ 검증 질문: {question}")
        
        # 모델에게 다시 질문하여 답변과 엔트로피를 얻음
        ans_text, ans_tokens, ans_entropies = generate_with_entropy(question, max_new_tokens=150)
        print(f"💬 재답변 내용: {ans_text}")
        
        if not ans_entropies:
            continue
            
        # 1. 불확실성(Entropy) 검사
        avg_entropy = sum(ans_entropies) / len(ans_entropies)
        print(f"📊 평균 엔트로피: {avg_entropy:.4f}")
        
        # 2. 의미론적 일치도(Similarity) 검사
        is_similar = check_semantic_similarity(claim, ans_text)
        print(f"🔍 의미론적 일치: {'✅ 예' if is_similar else '❌ 아니오'}")
        
        # 3. 최종 할루시네이션 판독
        print("-" * 30)
        if avg_entropy > 0.5: # Threshold는 논문/실험에 따라 조정 가능
            print("🚨 [최종 판정] 할루시네이션 의심! (이유: 모델이 답변을 망설임 - 고 엔트로피)")
        elif not is_similar:
            print("🚨 [최종 판정] 할루시네이션 의심! (이유: 확신은 하지만, 원래 주장과 상충됨 - 다иск라키 역설 방어)")
        else:
            print("✅ [최종 판정] 통과! (안전하고 신뢰할 수 있는 정보입니다.)")
        print("-" * 30)