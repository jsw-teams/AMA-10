#!/usr/bin/env python3
"""
AMA-10 (2026.12.25) Warm, Insightful, Label-Free Multilingual Q\\nA & Reflective Prose Synthesizer

Purpose:
  Fills the comprehension, warmth, and cross-lingual dialogue gap discovered during live-test audits:
  V9.1 had almost zero reflective Q\\nA outside EN/ZH and many EN/ZH rows were dry copy-edit/math tasks.
  Synthesizes natural, warm, incisive, tag-free Question\\nAnswer records (<=485 UTF-8 bytes) across
  14 world languages using Qwen3-1.7B (non-thinking mode), strictly verified for:
    - Zero leakage against V7.1 val hashes and LIVE_PROMPT_POOL
    - Zero plaintext role tags ("User:", "Assistant:", "<think>") or robotic AI disclaimers
    - Sentence-complete natural prose with genuine human warmth and concrete perspective
"""

import argparse
import hashlib
import os
import random
import re
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_corpus_v4 import write_ama10d_v2
from build_corpus_v51 import read_ama10d_v2_all
from build_t2b_kd_shard import load_hf_token

# Canonical AMA-10 31-language IDs (verified against data/ama10_v71_val.ama10d)
LANG_SPECS = [
    (0,  "English",    "Write one natural, thoughtful open-ended question and a warm, insightful 2-3 sentence answer in English"),
    (1,  "Chinese",    "用自然温暖、有真知灼见的中文写一个开放式问题，并在换行后给出2到3句真诚深刻的回答"),
    (2,  "Spanish",    "Escribe una pregunta abierta reflexiva y, tras un salto de línea, una respuesta cálida y perspicaz de 2-3 frases en español"),
    (3,  "French",     "Écris une question ouverte réfléchie puis, après un retour à la ligne, une réponse chaleureuse et perspicace de 2 à 3 phrases en français"),
    (4,  "German",     "Schreibe eine nachdenkliche offene Frage und nach einem Zeilenumbruch eine warme, tiefgründige Antwort in 2-3 Sätzen auf Deutsch"),
    (5,  "Russian",    "Напиши один глубокий открытый вопрос и с новой строки дай тёплый, содержательный ответ из 2–3 предложений на русском языке"),
    (6,  "Arabic",     "اكتب سؤالاً مفتوحاً عميقاً ثم بعد سطر جديد اكتب إجابة دافئة وذات بصيرة في جملتين أو ثلاث بالعربية الفصحى الطبيعية"),
    (7,  "Japanese",   "自然で温かみがあり深い洞察を含む日本語で、開かれた質問を1つ書き、改行の後に2〜3文で誠実に答えてください"),
    (8,  "Korean",     "자연스럽고 따뜻하며 통찰력 있는 한국어로 열린 질문 하나를 쓰고, 줄바꿈 뒤 2~3문장으로 진심 어린 답변을 작성하세요"),
    (9,  "Portuguese", "Escreva uma pergunta aberta reflexiva e, na linha seguinte, uma resposta calorosa e perspicaz de 2 a 3 frases em português"),
    (10, "Italian",    "Scrivi una domanda aperta profonda e, andando a capo, una risposta calorosa e acuta di 2-3 frasi in italiano"),
    (13, "Turkish",    "Düşündürücü bir açık uçlu soru yaz ve yeni satırda Türkçe olarak 2-3 cümlelik sıcak, derinlikli bir yanıt ver"),
    (14, "Vietnamese", "Viết một câu hỏi mở sâu sắc rồi xuống dòng đưa ra câu trả lời ấm áp, tinh tế trong 2-3 câu bằng tiếng Việt tự nhiên"),
    (15, "Indonesian", "Tulis satu pertanyaan terbuka yang reflektif lalu di baris baru berikan jawaban hangat dan berwawasan 2-3 kalimat dalam bahasa Indonesia"),
]

# Diverse everyday, philosophical, scientific, artistic, and human topics (strictly disjoint from LIVE_PROMPT_POOL!)
TOPICS = [
    "watching seasons change", "learning a musical instrument slowly", "why old books smell comforting",
    "listening without rushing to fix someone's pain", "how bridges carry heavy loads gracefully",
    "cooking a meal for someone you care about", "why sleep consolidates human memories",
    "balancing patience with ambition", "what makes a city street feel welcoming",
    "how coral reefs sustain ocean biodiversity", "forgiving a mistake you made years ago",
    "why hand-written letters feel irreplaceable", "how telescopes look back in cosmic time",
    "choosing craft over quick shortcuts", "why silence between close friends feels peaceful",
    "how trees share nutrients through root networks", "starting over after a quiet failure",
    "what distinguishes confidence from arrogance", "how fermentation transforms simple ingredients",
    "why mountain air clears a tired mind", "learning to read a map instead of only GPS",
    "how bees navigate back to their hive", "keeping promises when no one is watching",
    "why stories outlive empires", "how sound waves travel differently underwater",
    "making room for grief while moving forward", "what makes good architecture age beautifully",
    "how glaciers carve valleys over millennia", "teaching a child to ask better questions",
    "why humor softens difficult truths", "how bird migration tracks Earth's magnetic field",
    "finding joy in ordinary Tuesday mornings", "why compression algorithms need patterns",
    "how sourdough bread reflects local climate", "outgrowing an old version of yourself",
    "why stars twinkle when viewed from Earth", "building trust across different cultures",
    "how clay changes forever in a kiln", "knowing when a project is truly finished",
    "why rain on dry soil smells distinct", "how compass needles find magnetic north",
    "practicing gratitude during uncertain seasons", "what makes a teacher memorable for life",
    "how volcanic ash eventually enriches farmland", "learning a second language as an adult",
    "why rhythm unites people across borders", "how mirrors reverse depth rather than left-right",
    "staying curious when work becomes routine", "why desert nights turn surprisingly cold",
    "how lighthouses guide ships through fog", "recognizing kindness hidden in small gestures",
    "why glass is transparent while metal reflects", "choosing depth over endless scrolling",
    "how tides follow the pull of the moon", "handling criticism without losing your voice",
    "why autumn leaves reveal hidden pigments", "how vaccines train the immune memory",
    "resting before burnout forces you to stop", "what makes a neighborhood feel like home",
    "how rivers bend into meandering curves", "honoring mentors by passing knowledge on",
    "why coffee tastes different at high altitude", "how error-correcting codes protect data",
    "accepting that not every question has one answer", "why whales sing across whole oceans",
    "how lenses focus scattered light into focus", "speaking gently during a heated disagreement",
    "why bamboo bends in storms without snapping", "how clocks evolved from sundials to atoms",
    "valuing slow progress over dramatic bursts", "why clouds float despite weighing tons",
    "how origami folds flat paper into strength", "noticing beauty in worn everyday tools",
    "why shadows lengthen late in the afternoon", "how batteries store chemical energy safely",
    "letting go of perfection to finish meaningful work", "why moss grows thickest on shaded bark",
    "how bridges expand and contract with heat", "remembering names as a form of respect",
    "why deep ocean creatures make their own light", "how typography shapes the feel of words",
]

FORBIDDEN = (
    "User:", "Assistant:", "Human:", "AI:", "Q:", "A:", "Question:", "Answer:",
    "问：", "答：", "问题：", "回答：", "As an AI", "language model",
    "作为一个人工智能", "语言模型", "<think>", "</think>", "```", "**", "##",
)

LIVE_BANNED_SUBSTRS = (
    "harbor", "fishing boats", "recombination of existing", "constrained hardware",
    "面对未知", "很少的内存", "水洼", "春の風", "simplicité", "memorización",
    "strenge Grenzen", "искренним", "يفقد عمقه",
)


def clean_pair(raw: str, max_bytes: int = 485) -> bytes:
    # Strip any accidental <think>...</think> block
    s = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in s.splitlines() if ln.strip()]
    if len(lines) < 2:
        return b""
    q = lines[0]
    a = " ".join(lines[1:])
    # Strip leading Q:/A:/1. prefixes
    q = re.sub(r"^(\d+[\.\)]\s*|[-*•]\s*|Q[:：]\s*|Question[:：]\s*|问[:：]\s*)", "", q, flags=re.I).strip()
    a = re.sub(r"^([-*•]\s*|A[:：]\s*|Answer[:：]\s*|答[:：]\s*)", "", a, flags=re.I).strip()
    if len(q) < 8 or len(a) < 24:
        return b""
    full = q + "\n" + a
    low = full.lower()
    for bad in FORBIDDEN:
        if bad.lower() in low:
            return b""
    for bad in LIVE_BANNED_SUBSTRS:
        if bad.lower() in low:
            return b""
    fb = full.encode("utf-8")
    if len(fb) > max_bytes:
        # Trim answer to last sentence boundary within max_bytes
        budget = max_bytes - len((q + "\n").encode("utf-8"))
        if budget < 40:
            return b""
        ab = a.encode("utf-8")[:budget].decode("utf-8", errors="ignore")
        best = max(ab.rfind("."), ab.rfind("。"), ab.rfind("!"), ab.rfind("！"), ab.rfind("?"), ab.rfind("？"), ab.rfind("؟"))
        if best < 20:
            return b""
        full = q + "\n" + ab[: best + 1].strip()
        fb = full.encode("utf-8")
    if len(fb) < 55 or len(fb) > max_bytes:
        return b""
    return fb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--val-ds", default="data/ama10_v71_val.ama10d")
    ap.add_argument("--out-ds", default="data/ama10_warm_qa_14lang.ama10d")
    ap.add_argument("--per-lang", type=int, default=260, help="Target clean Q\\nA records per language")
    ap.add_argument("--batch-size", type=int, default=24)
    args = ap.parse_args()

    rng = random.Random(20261225)
    hf_tok = load_hf_token()

    # Load all V7.1 val hashes for strict zero-leakage
    val_txt, _, _, _, pv, pa, p3d, nl = read_ama10d_v2_all(args.val_ds)
    val_hashes = {hashlib.sha256(tb).hexdigest() for _, tb in val_txt}

    print(f"[WarmQA] Loading {args.teacher} (FP16 CUDA)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.teacher, token=hf_tok or None, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.teacher,
        dtype=torch.float16,
        device_map="cuda",
        use_kernels=False,
        token=hf_tok or None,
    )
    model.eval()

    # Build prompt jobs across all 14 languages x diverse topics & perspectives
    styles = [
        "from a reflective human perspective",
        "connecting science and everyday life",
        "with warmth, honesty, and concrete imagery",
        "highlighting a subtle truth people often overlook",
    ]
    jobs = []
    for lid, lname, inst in LANG_SPECS:
        # Oversample slightly (1.25x) to absorb strict quality filters
        n_jobs = int(args.per_lang * 1.25)
        for k in range(n_jobs):
            topic = TOPICS[(k * 7 + lid * 13) % len(TOPICS)]
            style = styles[(k + lid) % len(styles)]
            user_msg = (
                f"{inst} about '{topic}' ({style}). "
                f"Output ONLY the question on line 1 and the answer on line 2. "
                f"No labels like Q:/A:, no bullet points, no markdown, no disclaimers."
            )
            msgs = [{"role": "user", "content": user_msg}]
            try:
                prompt_str = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                prompt_str = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
            jobs.append((lid, lname, prompt_str))

    rng.shuffle(jobs)
    print(f"[WarmQA] Synthesizing {len(jobs)} prompts across {len(LANG_SPECS)} languages (batch={args.batch_size})...", flush=True)

    kept = []
    seen_h = set(val_hashes)
    per_lang_cnt = {lid: 0 for lid, _, _ in LANG_SPECS}
    t0 = time.time()

    with torch.inference_mode():
        for start in range(0, len(jobs), args.batch_size):
            batch = jobs[start : start + args.batch_size]
            prompts = [b[2] for b in batch]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
            in_len = enc["input_ids"].shape[1]
            out = model.generate(
                **enc,
                max_new_tokens=130,
                do_sample=True,
                temperature=0.82,
                top_p=0.92,
                pad_token_id=tokenizer.pad_token_id,
            )
            gen_ids = out[:, in_len:]
            texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            for (lid, _, _), txt in zip(batch, texts):
                if per_lang_cnt[lid] >= args.per_lang:
                    continue
                fb = clean_pair(txt)
                if not fb:
                    continue
                h = hashlib.sha256(fb).hexdigest()
                if h in seen_h:
                    continue
                seen_h.add(h)
                per_lang_cnt[lid] += 1
                kept.append((lid, fb, [], [], []))
            del enc, out, gen_ids

            done = min(len(jobs), start + len(batch))
            if done % (args.batch_size * 10) == 0 or done == len(jobs):
                dt = time.time() - t0
                rate = done / max(dt, 1e-3)
                eta = (len(jobs) - done) / max(rate, 1e-3)
                print(
                    f"  [WarmQA] {done:5d}/{len(jobs)} | kept={len(kept):5d} ({100*len(kept)/max(1,done):.1f}%) | "
                    f"{rate:.1f} samp/s | ETA={eta/60:.1f}m",
                    flush=True,
                )

    rng.shuffle(kept)
    write_ama10d_v2(args.out_ds, kept, pv, pa, p3d, nl)
    print(f"[WarmQA-DONE] Saved {len(kept)} clean warm multilingual Q\\nA records -> {args.out_ds}", flush=True)
    for lid, lname, _ in LANG_SPECS:
        print(f"  L{lid:2d} ({lname:10s}): {per_lang_cnt[lid]}", flush=True)
    print("  Sample outputs:", flush=True)
    for lid, fb, _, _, _ in kept[:6]:
        print(f"    L{lid:2d}: {repr(fb.decode('utf-8','replace')[:180])}", flush=True)


if __name__ == "__main__":
    main()
