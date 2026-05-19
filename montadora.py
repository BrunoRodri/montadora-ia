import streamlit as st
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_classic.chains import RetrievalQA

# Carrega as variáveis de ambiente do arquivo .env
load_dotenv()

# --- CONFIGURAÇÃO DA PÁGINA ---
st.set_page_config(
    page_title="CrisisBot | Montadora",
    page_icon="🛡️",
    layout="centered"
)

# --- CACHE DO BACKEND (RAG) ---
# O cache evita que o servidor processe os PDFs a cada nova mensagem no chat
@st.cache_resource(show_spinner=False)
def inicializar_rag():
    # 1. Carregamento
    # Crie uma pasta 'documentos' no mesmo diretório deste script e coloque os PDFs lá
    loader = PyPDFDirectoryLoader("./documentos")
    docs = loader.load()

    # Se a pasta estiver vazia, retorna None para não quebrar o app
    if not docs:
        return None

    # 2. Chunking
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)

    # 3. Vector Store
    # A chave da OpenAI deve estar configurada no ambiente ou no secrets do Streamlit
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)

    # 4. LLM e Chain (Temperatura 0 para respostas factuais e precisas)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever
    )
    return qa_chain

# --- INTERFACE LATERAL (SIDEBAR) ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3204/3204003.png", width=80) # Ícone genérico de carro/segurança
    st.title("S.O.S Recall Automotivo")
    st.markdown("---")
    
    st.subheader("🚨 Diagnóstico da Crise")
    st.markdown("""
    * **Cenário:** Defeito crítico no software de frenagem.
    * **Público-Alvo:** Atendentes de Concessionária e SAC.
    * **A Dor do Usuário:** Lidar com clientes irritados/preocupados ao telefone e precisar de informações técnicas e jurídicas (PROCON) rápidas e 100% corretas.
    """)
    st.markdown("---")
    
    st.subheader("💡 Perguntas-Chave (Pitch)")
    st.markdown("""
    Use as perguntas abaixo para testar o RAG com a banca:
    1. 📝 *Quais lotes e chassis foram afetados por esse recall?*
    2. 🛠️ *Qual é o procedimento técnico de atualização do software de freio?*
    3. ⚖️ *O cliente tem direito a carro reserva se o reparo demorar?*
    4. 📞 *Qual o posicionamento da montadora e o canal oficial do SAC?*
    """)
    st.markdown("---")
    
    st.subheader("✨ O Diferencial RAG")
    st.info("Centraliza boletins de engenharia, comunicados de relações públicas e regras do PROCON. Reduz o tempo de atendimento sob pressão de minutos para segundos, com respostas 100% embasadas na documentação.")

# --- INTERFACE PRINCIPAL ---
st.title("🛡️ Assistente Virtual de Crise")
st.markdown("Consulte os manuais técnicos, comunicados oficiais e legislação (PROCON) em tempo real.")

# Inicializa o motor RAG
with st.spinner("Processando base de conhecimento técnica e jurídica..."):
    qa_chain = inicializar_rag()

if qa_chain is None:
    st.warning("⚠️ Nenhum documento encontrado. Por favor, adicione PDFs na pasta 'documentos'.")
else:
    # Inicializa o histórico de mensagens no estado da sessão
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Olá! Sou o assistente de suporte ao recall de freios. Como posso ajudar no atendimento ao cliente hoje?"}
        ]

    # Exibe as mensagens anteriores do chat
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Campo de input para o usuário
    if prompt := st.chat_input("Digite sua dúvida técnica ou jurídica aqui..."):
        
        # Adiciona a pergunta do usuário ao histórico e exibe na tela
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Gera e exibe a resposta do assistente
        with st.chat_message("assistant"):
            with st.spinner("Buscando diretrizes na base de dados..."):
                try:
                    resposta = qa_chain.invoke(prompt)
                    texto_resposta = resposta["result"]
                    st.markdown(texto_resposta)
                    
                    # Adiciona a resposta ao histórico
                    st.session_state.messages.append({"role": "assistant", "content": texto_resposta})
                except Exception as e:
                    st.error(f"Erro ao processar a consulta: {e}")