import streamlit as st
import pandas as pd
import numpy as np
import openai
import os
import re
from numpy import dot
from numpy.linalg import norm

# 1. OpenAI API Key 불러오기
def get_openai_api_key():
    try:
        return st.secrets["openai"]["api_key"]
    except Exception:
        return os.getenv("OPENAI_API_KEY")

openai.api_key = get_openai_api_key()
if not openai.api_key:
    st.error("OpenAI API 키가 설정되지 않았습니다. secrets.toml 또는 환경변수를 확인하세요.")
    st.stop()

# 2. 상황극 텍스트 파일에서 데이터 추출 & 데이터프레임 생성 (띄어쓰기 보존!)
def load_situation_data(txt_path):
    with open(txt_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    data = []
    situation = ""
    patient_q = ""
    nurse_a = ""
    for line in lines:
        line = line.strip()
        if line.startswith('###'):
            situation = line.replace('###', '').replace('*', '').strip()
        elif line.startswith('**환자:**'):
            patient_q = line.replace('**환자:**', '').strip()
        elif line.startswith('**보호자:**'):
            patient_q = line.replace('**보호자:**', '').strip()
        elif line.startswith('**표준 응답:**'):
            nurse_a = line.replace('**표준 응답:**', '').strip()
            data.append({'situation': situation, 'patient_question': patient_q, 'nurse_response': nurse_a})
            patient_q = ""
            nurse_a = ""
    return pd.DataFrame(data)

# 3. 임베딩 함수 (openai 최신버전)
def get_embedding(text):
    response = openai.embeddings.create(
        input=[text],
        model="text-embedding-ada-002"
    )
    return response.data[0].embedding

def cos_sim(A, B):
    return dot(A, B)/(norm(A)*norm(B))

# 4. 임베딩 저장/불러오기 (최초 실행 이후 캐시 활용)
@st.cache_data(show_spinner="임베딩 계산 중... (최초 1회만 기다려주세요)")
def get_dataframe_with_embedding(txt_path):
    pkl_path = txt_path.replace('.txt', '_with_embedding.pkl')
    if os.path.exists(pkl_path):
        return pd.read_pickle(pkl_path)
    df = load_situation_data(txt_path)
    df['embedding'] = df['patient_question'].apply(get_embedding)
    df.to_pickle(pkl_path)
    return df

# 5. 입력값과 가장 유사한 표준 응답 반환
def get_best_response(df, user_input):
    query_embedding = get_embedding(user_input)
    df['similarity'] = df['embedding'].apply(lambda x: cos_sim(np.array(x), np.array(query_embedding)))
    best = df.sort_values('similarity', ascending=False).iloc[0]
    # 유사도 0.7 미만이면 안내
    if best['similarity'] < 0.7:
        return "해당 상황에 딱 맞는 표준 응답이 없습니다. 조금 더 다르게 질문해보세요."
    return f"상황: {best['situation']}\n\n표준 간호사 응답: {best['nurse_response']}"

# 6. Streamlit UI
st.title("🩺 간호사 상황극 수동형 대화봇")
st.caption("환자 역할로 질문을 입력하면, 표준 간호사 응답을 안내해줍니다.")

# 상황극 텍스트 파일명 (동일 폴더에 있어야 함)
situation_txt = "간호사 교육용 상황극 자료.txt"
df = get_dataframe_with_embedding(situation_txt)

user_input = st.text_input("환자 역할로 질문을 입력하세요. 예시: '이 주사는 뭔가요?'", key="user_input")
if user_input:
    with st.spinner("응답 찾는 중..."):
        response = get_best_response(df, user_input)
    st.markdown(f"<div style='background:#f7f7fa; padding:1em; border-radius:0.8em'>{response.replace(chr(10), '<br>')}</div>", unsafe_allow_html=True)

st.markdown("---")
st.caption("💡 Powered by OpenAI · 챗봇 활용 문의 언제든 질문하세요.")
