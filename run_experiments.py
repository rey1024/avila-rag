# ===============================================================
#  FINAL RAG EXPERIMENTS PIPELINE
#  Ollama for generation + GPT-4o-mini for RAGAS evaluator
#  Fully stable, complete, and ready for production use
# ===============================================================

import os
import json
import yaml
import faiss
import numpy as np

import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import openpyxl

from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

from sentence_transformers import SentenceTransformer


import asyncio
import sys

if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


from datasets import Dataset

# OpenAI evaluator
load_dotenv()




# ===============================================================
# 1. UTILITIES
# ===============================================================

def fmt(value, decimals=2):
    """
    Membulatkan angka ke sejumlah desimal yang ditentukan.
    Jika value None/NaN/error → kembalikan 0.0
    """
    try:
        return round(float(value), decimals)
    except:
        return 0.0

def load_yaml(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def auto_output_folder(exp_id: str):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = os.path.join("outputs", f"{exp_id}_{stamp}")
    ensure_dir(folder)
    return folder


# ===============================================================
# 2. LOAD PDF TEXT
# ===============================================================

def load_pdf_texts(pdf_dir: str):
    import pypdf
    from docx import Document
    base = Path(pdf_dir)

    pdf_files = list(base.glob("*.pdf"))
    docx_files = list(base.glob("*.docx"))

    if not pdf_files and not docx_files:
        raise ValueError(f"Tidak ada PDF atau DOCX di folder: {pdf_dir}")

    texts = []

    # --------------------------
    # Load semua PDF
    # --------------------------
    for p in pdf_files:
        reader = pypdf.PdfReader(str(p))
        text = " ".join(page.extract_text() or "" for page in reader.pages)
        texts.append(text)

    # --------------------------
    # Load semua DOCX
    # --------------------------
    for d in docx_files:
        doc = Document(str(d))
        doc_text = []
        for para in doc.paragraphs:
            if para.text:
                doc_text.append(para.text)
        texts.append("\n".join(doc_text))

    return "\n".join(texts)


# ===============================================================
# 3. CHUNKING
# ===============================================================

def fixed_chunk(text: str, size: int, overlap: float):
    tokens = text.split()
    step = max(1, int(size * (1 - overlap)))

    chunks = []
    for i in range(0, len(tokens), step):
        seg = tokens[i:i + size]
        if not seg:
            break
        chunks.append(" ".join(seg))
    return chunks


def semantic_chunk(text: str, max_tokens: int):
    import nltk
    from nltk.tokenize import sent_tokenize

    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")

    sentences = sent_tokenize(text)

    chunks = []
    current = []
    cur_len = 0

    for s in sentences:
        t = s.split()

        if cur_len + len(t) > max_tokens and current:
            chunks.append(" ".join(current))
            current = []
            cur_len = 0

        current.append(s)
        cur_len += len(t)

    if current:
        chunks.append(" ".join(current))

    return chunks


def run_chunking(full_text: str, cfg: dict):
    if "use_best_from" in cfg:
        raise ValueError("use_best_from belum didukung. Pilih konfigurasi chunk eksplisit.")

    ctype = cfg["type"]
    size = cfg["size"]
    overlap = cfg.get("overlap", 0.0)

    if ctype == "fixed":
        return fixed_chunk(full_text, size, overlap)

    elif ctype == "semantic":
        return semantic_chunk(full_text, size)

    else:
        raise ValueError(f"Jenis chunking tidak dikenali: {ctype}")
# ===============================================================
# 4. EMBEDDING: SENTENCE TRANSFORMER
# ===============================================================

def load_embedder(model_name: str, device: str = "cpu"):
    model = SentenceTransformer(model_name)
    model.to(device)
    return model


def embed_chunks(embedder: SentenceTransformer, chunks, normalize=True):
    emb = embedder.encode(
        chunks,
        convert_to_tensor=True,
        normalize_embeddings=normalize
    )
    return emb.cpu().numpy()


# ===============================================================
# 5. VECTOR DB — FAISS
# ===============================================================

def build_faiss_index(vectors):
    dim = vectors.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(vectors)
    return index


def faiss_retrieve(query: str, embedder, index, chunks, top_k=5):
    q_vec = embedder.encode(
        [query],
        convert_to_tensor=True,
        normalize_embeddings=True
    ).cpu().numpy()

    scores, idx = index.search(q_vec, top_k)
    return [chunks[i] for i in idx[0]]


# ===============================================================
# 6. LLM GENERATION — OLLAMA
# ===============================================================

def generate_with_ollama(prompt, endpoint, model):
    url = endpoint.rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False
    }
    r = requests.post(url, json=payload, timeout=600)
    r.raise_for_status()
    data = r.json()
    return data.get("response", "")


# ===============================================================
# 7. PROMPT BUILDER
# ===============================================================

def build_prompt(context: str, question: str):
    return f"""
Berikut konteks yang relevan:

{context}

Pertanyaan:
{question}

Berikan jawaban yang tepat berdasarkan konteks.
faktual sama, gaya bisa alami atau komunikatif
"""


# ===============================================================
# 8. DATASET EVALUASI (EXCEL)
# ===============================================================

import pandas as pd

def load_eval_dataset(master: dict):
    dataset_dir = Path(master["dataset_dir"])
    eval_file = master["eval_file"]
    path = dataset_dir / eval_file

    if not path.exists():
        raise ValueError(f"Dataset evaluasi tidak ditemukan: {path}")

    df = pd.read_excel(path)

    df.columns = (
        df.columns
        .str.strip()
        .str.replace("\ufeff", "")
        .str.lower()
    )

    required = ["id", "context", "question", "answer"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Kolom '{col}' tidak ada di Excel.")

    # shorten for debugging if needed:
    #df = df.head(3)

    data = []
    for _, row in df.iterrows():
        data.append({
            "id": row["id"],
            "context": row["context"],
            "question": row["question"],
            "groundtruth_answer": row["answer"],
        })

    print(f"Dataset evaluasi berhasil dimuat: {len(data)} item")
    return data, df




# ===============================================================
# 9. RAG PIPELINE
# ===============================================================

def run_rag_pipeline(exp: dict, master: dict):
    from sentence_transformers import util

    exp_id = exp["id"]
    device = master.get("device", "cpu")
    top_k = master.get("top_k", 5)

    print(f"\n=== Menjalankan eksperimen {exp_id} ===")

    # -------------------------------------------------------------
    # 1. LOAD PDF / DOCX
    # -------------------------------------------------------------
    full_text = load_pdf_texts(master["pdf_dir"])
    print(f"Memuat PDF/DOCX... panjang teks: {len(full_text)}")

    # -------------------------------------------------------------
    # 2. CHUNKING
    # -------------------------------------------------------------
    chunks = run_chunking(full_text, exp["chunking"])
    print(f"Jumlah chunk: {len(chunks)}")

    # -------------------------------------------------------------
    # 3. EMBEDDING
    # -------------------------------------------------------------
    emb_cfg = exp["embedding"]
    embedder = load_embedder(emb_cfg["model"], device=device)

    vectors = embed_chunks(
        embedder,
        chunks,
        normalize=emb_cfg.get("normalize", True)
    )

    index = build_faiss_index(vectors)
    print("Embedding dan index FAISS siap.")
    # Precompute embeddings for all chunks (cosine normalized)
    all_chunk_embs = embedder.encode(chunks, normalize_embeddings=True)


    # -------------------------------------------------------------
    # 4. OLLAMA LLM
    # -------------------------------------------------------------
    endpoint = master["endpoint"]
    model_name = exp["llm"]["model"]
    from langchain_openai import ChatOpenAI

    # Jika model OpenAI → inisialisasi di sini
    if model_name.startswith("gpt") or "4o" in model_name:
        rag_llm = ChatOpenAI(
            model=model_name,
            temperature=0,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
    else:
        rag_llm = None


    def llm_generate(ctx: str, q: str):
        prompt = build_prompt(ctx, q)

        # Jika model OpenAI → pakai ChatOpenAI
        if rag_llm is not None:
            response = rag_llm.invoke(prompt)
            return response.content

        # Selain itu → fallback ke Ollama
        return generate_with_ollama(prompt, endpoint, model_name)



    # -------------------------------------------------------------
    # 5. LOAD DATASET
    # -------------------------------------------------------------
    data, df_source = load_eval_dataset(master)
    print(f"Jumlah item evaluasi: {len(data)}")

    # OUTPUT STORAGE
    predictions = []
    references = []
    contexts_used = []
    questions = []

    retrieval_hits = []
    semantic_scores = []

        # NEW: retrieval diagnostic storage
    gt_chunk_ids = []
    gt_chunk_retrieved_list = []
    gt_chunk_rank_list = []
    gt_chunk_rr_list = []
    gt_topk_sims = []


    # -------------------------------------------------------------
    # 6. LOOP EVALUASI
    # -------------------------------------------------------------
    for i, item in enumerate(data, start=1):

        q = item["question"]
        gt_answer = item["groundtruth_answer"]
        gt_context = item["context"]

        # Retrieve k chunk
        retrieved = faiss_retrieve(q, embedder, index, chunks, top_k=top_k)
        joined_context = "\n".join(retrieved)
        # contexts_used.append(retrieved)  
        # simpan retrieved sebagai list bukan string
        contexts_used.append(retrieved)

        # LLM generate answer
        answer = llm_generate(joined_context, q)

        # Store
        questions.append(q)
        predictions.append(answer)
        references.append(gt_answer)
        #contexts_used.append(joined_context)

        # =============================
        # Retrieval Diagnostics
        # =============================

        # 1. Retrieval Hit (exact match)
        # SEMANTIC retrieval match
        retrieved_embeddings = embedder.encode(retrieved, normalize_embeddings=True)
        gt_emb = embedder.encode(gt_context, normalize_embeddings=True)


        semantic_sim_list = util.cos_sim(gt_emb, retrieved_embeddings)[0].tolist()

        gt_topk_sims.append(semantic_sim_list)


        # ---------------------------------------------------------
        # NEW: QUERY-LEVEL HEATMAP (TOP 20)
        # ---------------------------------------------------------
  


        #old

        semantic_hit_score = max(semantic_sim_list)

        retrieval_hit = 1 if semantic_hit_score >= 0.25 else 0



        # 2. Semantic similarity (retrieved chunks vs groundtruth)
        # retrieved_embeddings = embedder.encode(retrieved)
        # gt_emb = embedder.encode(gt_context)

        semantic_sim_list = util.cos_sim(gt_emb, retrieved_embeddings)[0].tolist()
        semantic_hit_score = max(semantic_sim_list) if semantic_sim_list else 0.0

        # Simpan hasil
        retrieval_hits.append(retrieval_hit)
        semantic_scores.append(semantic_hit_score)
           # Show progress

        # ---------------------------------------------------------
        # NEW METRICS: GT CHUNK MATCHING
        # ---------------------------------------------------------

        # ---------------------------------------------------------
        # NEW METRICS: GT CHUNK MATCHING (OPTIMIZED)
        # ---------------------------------------------------------

        # 1) Encode groundtruth context once
        gt_emb_single = embedder.encode(gt_context, normalize_embeddings=True)

        # 2) Similarity matrix: gt_emb_single vs all chunk embeddings
        sims_all = util.cos_sim(gt_emb_single, all_chunk_embs)[0].tolist()

        # 3) Ambil chunk paling relevan
        gt_chunk_id = int(np.argmax(sims_all)) + 1  # 1-based

        # 4) Cek apakah gt_chunk_id ada di top-k retrieval
        retrieved_ids_int = [
            chunks.index(ch) + 1    # 1-based id
            for ch in retrieved
        ]
        gt_chunk_retrieved = 1 if gt_chunk_id in retrieved_ids_int else 0

        # 5) Ranking chunk groundtruth
        sorted_ranks = np.argsort(sims_all)[::-1]
        gt_chunk_rank = int(np.where(sorted_ranks == (gt_chunk_id - 1))[0][0]) + 1

        # 6) RR (Reciprocal Rank)
        gt_chunk_rr = round(1.0 / gt_chunk_rank, 4)

        # Save
        try:
            gt_chunk_ids.append(gt_chunk_id)
            gt_chunk_retrieved_list.append(gt_chunk_retrieved)
            gt_chunk_rank_list.append(gt_chunk_rank)
            gt_chunk_rr_list.append(gt_chunk_rr)
        except NameError:
            gt_chunk_ids = [gt_chunk_id]
            gt_chunk_retrieved_list = [gt_chunk_retrieved]
            gt_chunk_rank_list = [gt_chunk_rank]
            gt_chunk_rr_list = [gt_chunk_rr]


    # -------------------------------------------------------------
    # 7. RAGAS EVALUATION
    # -------------------------------------------------------------
    from ragas import evaluate
    from ragas.metrics import (
        Faithfulness,
        AnswerRelevancy,
        AnswerCorrectness,
        ContextPrecision,
        ContextRecall
    )
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    ragas_llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )



    ragas_embed = OpenAIEmbeddings(
        model="text-embedding-3-large",
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )

    ragas_ds = Dataset.from_dict({
        "question": questions,
        "answer": predictions,
        #"contexts": [[c] for c in contexts_used],
        "contexts": contexts_used,

        "ground_truth": references,
    })

    metrics = [
        ContextPrecision(),
        ContextRecall(),
        AnswerRelevancy(),
        Faithfulness(),
        AnswerCorrectness(),
    ]

    scores = evaluate(
        ragas_ds,
        metrics=metrics,
        llm=ragas_llm,
        embeddings=ragas_embed
    )

    # -------------------------------------------------------------
    # 8. RAGAS SCORES
    # -------------------------------------------------------------
 

    ragas_scores_per_item = []
    for i in range(len(questions)):
        ragas_scores_per_item.append({
            "context_precision": fmt(scores["context_precision"][i]),
            "context_recall": fmt(scores["context_recall"][i]),
            "answer_relevancy": fmt(scores["answer_relevancy"][i]),
            "faithfulness": fmt(scores["faithfulness"][i]),
            "answer_correctness": fmt(scores["answer_correctness"][i])
        })

    ragas_aggregate = {
        "context_precision": fmt(np.mean(scores["context_precision"])),
        "context_recall": fmt(np.mean(scores["context_recall"])),
        "answer_relevancy": fmt(np.mean(scores["answer_relevancy"])),
        "faithfulness": fmt(np.mean(scores["faithfulness"])),
        "answer_correctness": fmt(np.mean(scores["answer_correctness"])),
    }



    # -------------------------------------------------------------
    # 9. RETURN FORMAT (untuk main dan save_excel_report)
    # -------------------------------------------------------------
    return (
        questions,
        predictions,
        references,
        contexts_used,
        ragas_aggregate,
        ragas_scores_per_item,
        df_source,
        chunks,
        retrieval_hits,
        semantic_scores,
        embedder,
        gt_chunk_ids,
        gt_chunk_retrieved_list,
        gt_chunk_rank_list,
        gt_chunk_rr_list,
        gt_topk_sims                    

    )



# ===============================================================
# 11. CONFUSION-LIKE MATRIX
# ===============================================================

def build_confusion_matrix(scores_item, threshold_correct=0.8, threshold_mid=0.4):
    """
    Membuat confusion-like matrix berdasarkan skor correctness:
      >= 0.8   → Correct
      >= 0.4   → Partially Correct
      <  0.4   → Incorrect
    """
    matrix = {
        "Correct": 0,
        "Partially Correct": 0,
        "Incorrect": 0
    }

    for row in scores_item:
        v = row["answer_correctness"]
        if v >= threshold_correct:
            matrix["Correct"] += 1
        elif v >= threshold_mid:
            matrix["Partially Correct"] += 1
        else:
            matrix["Incorrect"] += 1

    return matrix


# ===============================================================
# 12. VISUALISASI — RAGAS AGGREGATE
# ===============================================================

def plot_ragas_aggregate(ragas_aggregate, out_dir):
    fig, ax = plt.subplots(figsize=(6,4))

    metrics = list(ragas_aggregate.keys())
    values = list(ragas_aggregate.values())

    ax.bar(metrics, values, color=["#4e79a7", "#f28e2b", "#e15759"])
    ax.set_ylim(0, 1)
    ax.set_title("RAGAS Aggregate Scores", fontsize=12)
    ax.set_ylabel("Score")

    path = os.path.join(out_dir, "ragas_aggregate.png")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return path


def plot_ragas_distribution(ragas_scores, out_dir):
    fig, ax = plt.subplots(figsize=(7,4))

    vals = [r["answer_correctness"] for r in ragas_scores]

    ax.plot(vals, marker="o", markersize=3)
    ax.set_ylim(0, 1)
    ax.set_title("Correctness Trend Per Item", fontsize=12)
    ax.set_ylabel("Correctness Score")
    ax.set_xlabel("Item Index")

    path = os.path.join(out_dir, "correctness_trend.png")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return path


# ===============================================================
#  EXTRA METRICS FOR CHUNKING QUALITY
# ===============================================================
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

def jaccard_similarity(a: str, b: str):
    set_a = set(a.lower().split())
    set_b = set(b.lower().split())
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)

def bleu_similarity(a: str, b: str):
    smoothie = SmoothingFunction().method2
    try:
        return sentence_bleu([b.split()], a.split(), smoothing_function=smoothie)
    except:
        return 0.0

def char_overlap(a: str, b: str):
    set_a = set(a.lower())
    set_b = set(b.lower())
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a)


def plot_correctness_histogram(ragas_scores, out_dir):
    values = [r["answer_correctness"] for r in ragas_scores]

    fig, ax = plt.subplots(figsize=(6,4))
    ax.hist(values, bins=10)
    ax.set_title("Distribution of Answer Correctness")
    ax.set_xlabel("Correctness Score")
    ax.set_ylabel("Frequency")

    path = os.path.join(out_dir, "correctness_histogram.png")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return path

import nltk
from nltk.tokenize import sent_tokenize
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")


from sentence_transformers import util

def cite_answer_sentences_multichunk(
    answer,
    retrieved_chunks,
    retrieved_ids,
    embedder,
    threshold=0.30,
    top_k=3
):
    """
    Memberi citation multi-chunk untuk setiap kalimat dalam jawaban LLM.
    - Satu kalimat bisa memiliki banyak sumber [src:1,3,4]
    - Jika tidak ada chunk yang cocok -> [src:LLM]
    """

    sentences = sent_tokenize(answer)
    cited_sentences = []

    # Pre-encode chunks untuk efisiensi
    chunk_embs = embedder.encode(retrieved_chunks, normalize_embeddings=True)

    for s in sentences:
        s_emb = embedder.encode(s, normalize_embeddings=True)

        # Hitung similarity cosine antara kalimat dan semua chunk
        sims = util.cos_sim(s_emb, chunk_embs)[0].tolist()

        # Pasangkan similarity dengan chunk id
        sim_pairs = list(zip(sims, retrieved_ids))

        # Urutkan dari paling mirip
        sim_pairs.sort(reverse=True, key=lambda x: x[0])

        # Ambil top_k
        top_pairs = sim_pairs[:top_k]

        # Filter yang memenuhi threshold
        valid_sources = [cid for sim, cid in top_pairs if sim >= threshold]

        if valid_sources:
            # Contoh: [src:1,3,7]
            src_tag = ", ".join(str(c) for c in valid_sources)
            cited_sentences.append(f"{s} [src:{src_tag}]")
        else:
            cited_sentences.append(f"{s} [src:LLM]")

    return " ".join(cited_sentences)


def cite_answer_sentences(answer, question, retrieved_chunks, retrieved_ids, embedder, threshold=0.30):
    """
    Memberi citation per kalimat dalam jawaban LLM.
    Jika kalimat tidak cocok dengan chunk mana pun → src: LLM
    """

    sentences = sent_tokenize(answer)
    cited_sentences = []

    for s in sentences:
        # Embedding kalimat
        s_emb = embedder.encode(s, normalize_embeddings=True)

        sims = []
        for idx, chunk_text in enumerate(retrieved_chunks):
            c_emb = embedder.encode(chunk_text, normalize_embeddings=True)
            sim = float(np.dot(s_emb, c_emb))
            sims.append((sim, retrieved_ids[idx]))

        if not sims:
            cited_sentences.append(f"{s} [src:LLM]")
            continue

        # Ambil chunk dengan similarity tertinggi
        sims.sort(reverse=True, key=lambda x: x[0])
        best_sim, best_cid = sims[0]

        # Threshold citation
        if best_sim >= threshold and best_cid is not None:
            cited_sentences.append(f"{s} [src:{best_cid}]")
        else:
            cited_sentences.append(f"{s} [src:LLM]")

    return " ".join(cited_sentences)

# ===============================================================
# 13. EXPORT EXCEL
# ===============================================================

def save_excel_report(
    exp_id,
    out_dir,
    questions,
    predictions,
    references,
    contexts,
    ragas_scores_per_item,
    ragas_aggregate,
    df_source,
    chunks,
    retrieval_hits,
    semantic_scores,
    embedder,
    gt_chunk_ids,
    gt_chunk_retrieved_list,
    gt_chunk_rank_list,
    gt_chunk_rr_list,
    gt_topk_sims,
    
):


    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    excel_path = os.path.join(out_dir, f"{exp_id}_{stamp}.xlsx")

    df_items = df_source.copy()

    # ============================================================
    # 1. CHUNK → ID MAP
    # ============================================================
    chunk_to_id = {chunks[i]: i+1 for i in range(len(chunks))}

    # ============================================================
    # 2. RECONSTRUCT CONTEXT PER ITEM
    # ============================================================
    formatted_contexts = []
    retrieved_ids_list = []
    retrieved_sim_scores_list = []
    retrieved_avg_sim_list = []
    retrieved_top_sim_list = []

    from sentence_transformers import util

    for q, retrieved_chunk_list in zip(questions, contexts):

        formatted = []
        chunk_ids = []
        sim_scores = []

        q_emb = embedder.encode(q, normalize_embeddings=True)

        for chunk_text in retrieved_chunk_list:
            cid = chunk_to_id.get(chunk_text, None)
            chunk_ids.append(cid)

            c_emb = embedder.encode(chunk_text, normalize_embeddings=True)
            sim = float(util.cos_sim(q_emb, c_emb)[0][0])
            sim_scores.append(sim)

            if cid:
                formatted.append(f"[{cid}] {chunk_text}")
            else:
                formatted.append(f"[?] {chunk_text}")

        formatted_contexts.append("\n".join(formatted))
        retrieved_ids_list.append(chunk_ids)
        retrieved_sim_scores_list.append(sim_scores)
        retrieved_avg_sim_list.append(sum(sim_scores)/len(sim_scores))
        retrieved_top_sim_list.append(max(sim_scores))

    df_items["contexts"] = formatted_contexts
    df_items["retrieved_chunk_ids"] = retrieved_ids_list
    df_items["retrieved_semantic_scores"] = retrieved_sim_scores_list
    df_items["retrieved_avg_similarity"] = retrieved_avg_sim_list
    df_items["retrieved_top_similarity"] = retrieved_top_sim_list
    df_items["gt_chunk_id"] = gt_chunk_ids
    df_items["gt_chunk_retrieved"] = gt_chunk_retrieved_list
    df_items["gt_chunk_rank"] = gt_chunk_rank_list
    df_items["gt_chunk_rr"] = gt_chunk_rr_list

    # ============================================================
    # 3. LLM ANSWER + CITED ANSWER
    # ============================================================
    df_items["llm_answer"] = predictions

    cited_answers = []
    for pred, retrieved_texts, retrieved_ids in zip(predictions, contexts, retrieved_ids_list):

        cited = cite_answer_sentences_multichunk(
            answer=pred,
            retrieved_chunks=retrieved_texts,
            retrieved_ids=retrieved_ids,
            embedder=embedder,
            threshold=0.30,
            top_k=3
        )

        cited_answers.append(cited)

    df_items["llm_answer_cited"] = cited_answers

    # ============================================================
    # 4. RAGAS METRICS
    # ============================================================
    df_items["context_precision"] = [x["context_precision"] for x in ragas_scores_per_item]
    df_items["context_recall"] = [x["context_recall"] for x in ragas_scores_per_item]
    df_items["answer_relevancy"] = [x["answer_relevancy"] for x in ragas_scores_per_item]
    df_items["faithfulness"] = [x["faithfulness"] for x in ragas_scores_per_item]
    df_items["answer_correctness"] = [x["answer_correctness"] for x in ragas_scores_per_item]

    df_items["retrieval_hit"] = retrieval_hits
    df_items["semantic_hit_score"] = semantic_scores


    # --- NEW METRICS ---
    df_items["gt_chunk_id"] = gt_chunk_ids
    df_items["gt_chunk_retrieved"] = gt_chunk_retrieved_list
    df_items["gt_chunk_rank"] = gt_chunk_rank_list
    df_items["gt_chunk_rr"] = gt_chunk_rr_list

    # ============================================================
    # 5. SUMMARY SHEET
    # ============================================================
    df_summary = pd.DataFrame({
        "metric": list(ragas_aggregate.keys()),
        "score": list(ragas_aggregate.values())
    })

    # ============================================================
    # 6. HALLUCINATION CLASS
    # ============================================================
    df_items["hallucination_flag"] = [
        classify_hallucination(r) for r in ragas_scores_per_item
    ]

    # ============================================================
    # 7. CHUNKING METRICS
    # ============================================================
    contexts_list = df_source["context"].tolist()
    context_embs = embedder.encode(contexts_list, normalize_embeddings=True)
    chunk_embs = embedder.encode(chunks, normalize_embeddings=True)

    similarity_matrix = util.cos_sim(chunk_embs, context_embs).cpu().numpy()

    df_chunks = pd.DataFrame({
        "chunk_id": list(range(1, len(chunks)+1)),
        "chunk_text": chunks,
        "length_chars": [len(c) for c in chunks],
        "length_tokens": [len(c.split()) for c in chunks],
        "max_similarity": similarity_matrix.max(axis=1),
        "is_groundtruth": (similarity_matrix.max(axis=1) >= 0.25).astype(int),
    })

    # retrieval probability (softmax)
    prob = np.exp(similarity_matrix) / np.sum(np.exp(similarity_matrix), axis=1, keepdims=True)
    df_chunks["retrieval_probability"] = prob.max(axis=1)

    # multi-threshold flags
    for t in [0.25, 0.35, 0.50, 0.70]:
        df_chunks[f"match_t{int(t*100)}"] = (similarity_matrix.max(axis=1) >= t).astype(int)

    # ===================================================================
    # 8. TOP MATCHES SHEET
    # ===================================================================
    top_entries = []
    for cid, row in enumerate(similarity_matrix):
        top3 = np.argsort(row)[::-1][:3]
        for rank, idx in enumerate(top3, start=1):
            top_entries.append({
                "chunk_id": cid+1,
                "rank": rank,
                "gt_context": contexts_list[idx],
                "similarity": float(row[idx]),
            })

    df_top = pd.DataFrame(top_entries)


    # ============================================================
    # NEW: RETRIEVAL DIAGNOSTICS SHEET
    # ============================================================
    df_diag = pd.DataFrame({
        "question": questions,
        "gt_chunk_id": gt_chunk_ids,
        "gt_rank": gt_chunk_rank_list,
        "gt_rr": gt_chunk_rr_list,
        "gt_retrieved_topk": gt_chunk_retrieved_list,
        "topk_similarity_values": gt_topk_sims
    })




    # NEW: GT Rank Histogram
    fig, ax = plt.subplots(figsize=(6,4))
    ax.hist(gt_chunk_rank_list, bins=20)
    ax.set_title("GT Chunk Rank Distribution")
    ax.set_xlabel("Rank in Corpus")
    ax.set_ylabel("Frequency")
    gt_rank_hist_path = os.path.join(out_dir, "gt_rank_hist.png")
    plt.tight_layout()
    plt.savefig(gt_rank_hist_path)
    plt.close()

    # NEW: MRR Curve
    fig, ax = plt.subplots(figsize=(6,4))
    ax.plot(gt_chunk_rr_list, marker="o")
    ax.set_title("Reciprocal Rank Curve (MRR per Query)")
    ax.set_ylabel("RR")
    ax.set_xlabel("Query Index")
    rr_curve_path = os.path.join(out_dir, "gt_rr_curve.png")
    plt.tight_layout()
    plt.savefig(rr_curve_path)
    plt.close()




    # ===================================================================
    # 9. GENERATE GRAPHICS
    # ===================================================================
    img_aggr = plot_ragas_aggregate(ragas_aggregate, out_dir)
    img_trend = plot_ragas_distribution(ragas_scores_per_item, out_dir)
    img_hist = plot_correctness_histogram(ragas_scores_per_item, out_dir)

    # heatmap
    import seaborn as sns
    fig, ax = plt.subplots(figsize=(10,6))
    sns.heatmap(similarity_matrix, cmap="Blues", ax=ax)
    ax.set_title("Chunk-to-Groundtruth Semantic Similarity Heatmap")
    heatmap_path = os.path.join(out_dir, "chunk_heatmap.png")
    plt.tight_layout()
    plt.savefig(heatmap_path)
    plt.close()

    # ============================================================
    # 10. WRITE EXCEL
    # ============================================================
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        df_items.to_excel(writer, index=False, sheet_name="results")
        df_summary.to_excel(writer, index=False, sheet_name="summary")
        df_chunks.to_excel(writer, index=False, sheet_name="chunking")
        df_top.to_excel(writer, index=False, sheet_name="chunk_top_matches")
        df_diag.to_excel(writer, index=False, sheet_name="retrieval_diagnostics")

        # add heatmap sheet
        ws_h = writer.book.create_sheet("chunk_heatmap")
        img_h = openpyxl.drawing.image.Image(heatmap_path)
        img_h.anchor = "A1"
        ws_h.add_image(img_h)

        # insert images in summary
        ws_sum = writer.sheets["summary"]
        ws_sum.add_image(openpyxl.drawing.image.Image(img_aggr), "D2")
        ws_sum.add_image(openpyxl.drawing.image.Image(img_trend), "D20")
        ws_sum.add_image(openpyxl.drawing.image.Image(img_hist), "D38")

        ws_sum.add_image(openpyxl.drawing.image.Image(gt_rank_hist_path), "D56")
        ws_sum.add_image(openpyxl.drawing.image.Image(rr_curve_path), "D75")

        # ============================================================
        # 🔥 ADVANCED FORMATTING (DITAMBAHKAN)
        # ============================================================
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.formatting.rule import ColorScaleRule

        target_sheets = ["results", "summary", "chunking", "chunk_top_matches"]

        for sheet_name in target_sheets:
            ws = writer.sheets[sheet_name]

            # Freeze header
            ws.freeze_panes = "A2"

            # Header bold + background
            header_fill = PatternFill(start_color="DDDDDD", end_color="DDDDDD", fill_type="solid")
            for cell in ws[1]:
                cell.font = Font(bold=True)
                cell.fill = header_fill

            # Wrap + align + auto width
            for column_cells in ws.columns:
                max_len = 0
                col_letter = column_cells[0].column_letter

                for cell in column_cells:
                    cell.alignment = Alignment(wrap_text=True, vertical="top", horizontal="left")
                    try:
                        max_len = max(max_len, len(str(cell.value)))
                    except:
                        pass

                ws.column_dimensions[col_letter].width = min(max_len + 2, 40)

            # Auto row height
            for r in range(1, ws.max_row + 1):
                ws.row_dimensions[r].height = 30

            # Conditional formatting
            if sheet_name == "results":
                if "faithfulness" in df_items.columns:
                    col = df_items.columns.get_loc("faithfulness") + 1
                    ws.conditional_formatting.add(
                        f"{chr(64+col)}2:{chr(64+col)}{ws.max_row}",
                        ColorScaleRule(start_type='num', start_value=0, start_color='FF0000',
                                       mid_type='num', mid_value=0.5, mid_color='FFFF00',
                                       end_type='num', end_value=1, end_color='00FF00')
                    )

    return excel_path

def classify_hallucination(row):
    c = row["answer_correctness"]
    f = row["faithfulness"]
    r = row["answer_relevancy"]

    # Faithfulness rendah = hallucination berat
    if f < 0.4:
        return "Hallucination"

    # Correctness rendah tapi relevansi tinggi = subtle hallucination
    if c < 0.5 and r > 0.5:
        return "Potential-Hallucination"

    # lainnya netral
    return "Safe"


# ===============================================================
# 14. MAIN PROGRAM
# ===============================================================

def main():
    config_path = "configs/experiments.yaml"
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config tidak ditemukan: {config_path}")

    cfg = load_yaml(config_path)
    master = cfg["master"]
    experiments = cfg["experiments"]

    ensure_dir("outputs")
    summary = {}

    for exp in experiments:
        exp_id = exp["id"]

        if not exp.get("active", False):
            print(f"Melewati {exp_id} (active=false)")
            continue

        try:
            (
                questions,
                predictions,
                references,
                contexts_used,
                ragas_aggregate,
                ragas_scores_per_item,
                df_source,
                chunks ,
                retrieval_hits,
                semantic_scores,
                embedder,
                gt_chunk_ids,
                gt_chunk_retrieved_list,
                gt_chunk_rank_list,
                gt_chunk_rr_list,
                gt_topk_sims                    
            ) = run_rag_pipeline(exp, master)

            out_dir = auto_output_folder(exp_id)
            excel_path = save_excel_report(
                exp_id,
                out_dir,
                questions,
                predictions,
                references,
                contexts_used,
                ragas_scores_per_item,
                ragas_aggregate,
                df_source,
                chunks,
                retrieval_hits,
                semantic_scores,
                embedder,
                gt_chunk_ids,
                gt_chunk_retrieved_list,
                gt_chunk_rank_list,
                gt_chunk_rr_list,
                gt_topk_sims
            )



            summary[exp_id] = {
                "status": "ok",
                "scores": ragas_aggregate,
                "output_dir": out_dir,
                "excel": excel_path
            }

            print(f"✔ Eksperimen {exp_id} selesai. Excel: {excel_path}")

        except Exception as e:
            print(f"❌ Error pada {exp_id}: {e}")
            summary[exp_id] = {"status": "error", "error": str(e)}

    with open("outputs/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== Semua eksperimen selesai ===")
    print("Ringkasan tersimpan di outputs/summary.json")


if __name__ == "__main__":
    main()
