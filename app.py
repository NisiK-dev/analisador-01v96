import base64
import io
import math
import os
import struct
import time
import wave
import requests
from flask import Flask, request, jsonify, render_template
from google import genai
from google.genai import types

app = Flask(__name__)

GEMINI_MODELOS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3.5-flash-lite",
]

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NVIDIA_MODELOS = [
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nvidia/nemotron-3.5-bolt-e4b",
]

GROQ_BASE_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELOS = [
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "llama-3.3-70b-versatile",
]

SYSTEM_PROMPT = """
Você é um engenheiro de som ao vivo especialista na mesa digital Yamaha 01V96.
Sua tarefa é analisar o áudio capturado da saída da mesa (as métricas acústicas extraídas, o áudio quando disponível e a foto da tela de EQ se enviada) e orientar o operador de forma direta, prática e objetiva sobre o que ajustar na própria mesa para melhorar o timbre e a inteligibilidade da voz.

Estruture sempre sua resposta nestes 4 tópicos curtos:
1. **Diagnóstico Rápido:** O que está sobrando ou faltando (ex.: excesso de médio-grave em 200-350 Hz, voz abafada, sibilância em 6-8 kHz, ruído de fundo ou sinal clipando).
2. **Equalização na 01V96 (Tela EQ):** Indique exatamente onde mexer (ex.: ligar HPF em 90-100 Hz; cortar -3 dB em 250 Hz com Q 2.0; dar +2.5 dB em 4.5 kHz). Se houver foto da tela da mesa, comente a curva atual.
3. **Dinâmica (Compressor / Gate):** Sugira ajustes práticos de Threshold, Ratio, Attack e Release caso a voz esteja oscilando demais ou pegando vazamento.
4. **Ganho e Estrutura:** Alerte caso o sinal esteja chegando muito baixo ou distorcido na gravação.
"""


def get_gemini_client():
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Variável de ambiente GEMINI_API_KEY não configurada.")
    return genai.Client(api_key=api_key)


def clean_mime(mime_value, fallback):
    if not mime_value:
        return fallback
    return mime_value.split(";")[0].strip() or fallback


def energia_banda_goertzel(samples, sample_rate, f_low, f_high, max_amostras=8192):
    """Estima energia relativa em dB numa faixa usando frequência central via Goertzel em janela leve."""
    if not samples or sample_rate <= 0:
        return None
    janela = samples[:max_amostras]
    n = len(janela)
    if n < 64:
        return None
    f_centro = 0.5 * (f_low + f_high)
    k = int(0.5 + (n * f_centro) / sample_rate)
    if k <= 0 or k >= n // 2:
        return None
    w = (2.0 * math.pi * k) / n
    coeff = 2.0 * math.cos(w)
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    for x in janela:
        s0 = float(x) + coeff * s1 - s2
        s2 = s1
        s1 = s0
    potencia = (s1 * s1 + s2 * s2 - coeff * s1 * s2) / (n * n)
    if potencia <= 1e-12:
        return -120.0
    return 10.0 * math.log10(potencia)


def extrair_metricas_audio(audio_bytes, audio_mime):
    """Extrai métricas de dinâmica e bandas espectrais quando possível (otimizado para RAM baixa)."""
    info_base = f"MIME: {audio_mime} | Tamanho: {len(audio_bytes)} bytes"
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            duracao = n_frames / float(framerate) if framerate else 0.0
            raw = wf.readframes(min(n_frames, framerate * 15)) if framerate else wf.readframes(n_frames)

        if not raw or sampwidth not in (1, 2):
            return f"{info_base} | Duração: {duracao:.1f}s | Canais: {n_channels} | Taxa: {framerate} Hz"

        max_possible = float((1 << (8 * sampwidth - 1)) - 1)
        if sampwidth == 2:
            fmt = "<" + ("h" * (len(raw) // 2))
            amostras_raw = struct.unpack(fmt, raw)
        else:
            amostras_raw = [b - 128 for b in raw]

        if n_channels > 1:
            samples = [
                0.5 * (amostras_raw[i] + amostras_raw[i + 1])
                for i in range(0, len(amostras_raw) - 1, n_channels)
            ]
        else:
            samples = [float(s) for s in amostras_raw]

        if not samples:
            return f"{info_base} | Duração: {duracao:.1f}s"

        norm = [s / max_possible for s in samples]
        pico_abs = max(abs(x) for x in norm)
        rms = math.sqrt(sum(x * x for x in norm) / len(norm))

        pico_dbfs = 20.0 * math.log10(pico_abs) if pico_abs > 1e-9 else -120.0
        rms_dbfs = 20.0 * math.log10(rms) if rms > 1e-9 else -120.0
        crest_db = pico_dbfs - rms_dbfs

        b_sub_grave = energia_banda_goertzel(norm, framerate, 40, 150)
        b_medio_grave = energia_banda_goertzel(norm, framerate, 200, 350)
        b_medios = energia_banda_goertzel(norm, framerate, 500, 2000)
        b_presenca = energia_banda_goertzel(norm, framerate, 2500, 5000)
        b_sibilancia = energia_banda_goertzel(norm, framerate, 6000, 9000)

        bandas_txt = []
        for rotulo, val in [
            ("40-150Hz(Grave)", b_sub_grave),
            ("200-350Hz(Médio-grave)", b_medio_grave),
            ("500-2kHz(Médios)", b_medios),
            ("2.5-5kHz(Presença)", b_presenca),
            ("6-9kHz(Sibilância/Ar)", b_sibilancia),
        ]:
            if val is not None:
                bandas_txt.append(f"{rotulo}: {val:.1f} dB")

        status_ganho = "OK"
        if pico_dbfs >= -0.5:
            status_ganho = "ATENÇÃO: próximo de clipar / saturar"
        elif rms_dbfs < -28.0:
            status_ganho = "ATENÇÃO: sinal baixo"

        return (
            f"{info_base} | Duração: {duracao:.1f}s | Taxa: {framerate} Hz | "
            f"Pico: {pico_dbfs:.1f} dBFS | RMS: {rms_dbfs:.1f} dBFS | "
            f"Crest Factor: {crest_db:.1f} dB | Ganho: {status_ganho} | "
            f"Bandas estimadas: {', '.join(bandas_txt) if bandas_txt else 'N/D'}"
        )
    except Exception:
        return f"{info_base} (áudio comprimido do navegador; análise direta de áudio aplicada no Gemini quando disponível)"


def eh_erro_temporario(exc):
    msg = str(exc)
    return (
        ("503" in msg)
        or ("UNAVAILABLE" in msg.upper())
        or ("429" in msg)
        or ("RESOURCE_EXHAUSTED" in msg.upper())
        or ("high demand" in msg.lower())
        or ("overloaded" in msg.lower())
    )


def gerar_com_gemini(audio_bytes, audio_mime, foto_bytes, foto_mime, prompt_usuario):
    client = get_gemini_client()
    contents = [types.Part.from_bytes(data=audio_bytes, mime_type=audio_mime)]
    if foto_bytes:
        contents.append(types.Part.from_bytes(data=foto_bytes, mime_type=foto_mime))
    contents.append(prompt_usuario)

    ultimo_erro = None
    for modelo in GEMINI_MODELOS:
        for tentativa in range(1, 3):
            try:
                resp = client.models.generate_content(
                    model=modelo,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                    ),
                )
                if resp and resp.text:
                    return resp.text
            except Exception as e:
                ultimo_erro = e
                if eh_erro_temporario(e):
                    if tentativa < 2:
                        time.sleep(0.8)
                        continue
                    break
                raise
    raise ultimo_erro


def chamar_openai_compativel(url, api_key, modelos, metricas_texto, observacao, foto_bytes, foto_mime, origem):
    if not api_key:
        return None

    texto_prompt = (
        f"Métricas e dados da captura da Yamaha 01V96: {metricas_texto}\n"
        f"Contexto informado pelo operador: {observacao or 'não informado'}\n"
        "Com base nesses dados e na foto da tela da mesa (quando anexada), "
        "responda de forma direta e prática nos 4 tópicos solicitados."
    )

    user_content = [{"type": "text", "text": texto_prompt}]
    if foto_bytes:
        b64_img = base64.b64encode(foto_bytes).decode("utf-8")
        user_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{foto_mime};base64,{b64_img}"},
        })

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    for modelo in modelos:
        payload = {
            "model": modelo,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.35,
            "max_tokens": 900,
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=45)
            if resp.status_code == 200:
                data = resp.json()
                choices = data.get("choices") or []
                if choices:
                    content = choices[0].get("message", {}).get("content")
                    if content:
                        return f"*(Modo híbrido via {origem} — {modelo})*\n\n{content}"
        except Exception:
            continue

    return None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analisar", methods=["POST"])
def analisar():
    try:
        if "audio" not in request.files:
            return jsonify({"erro": "Nenhum arquivo de áudio foi recebido."}), 400

        audio_file = request.files["audio"]
        audio_bytes = audio_file.read()
        if not audio_bytes:
            return jsonify({"erro": "O arquivo de áudio está vazio. Grave novamente."}), 400

        audio_mime = clean_mime(audio_file.mimetype, "audio/webm")
        observacao = request.form.get("observacao", "").strip()

        foto_bytes = None
        foto_mime = "image/jpeg"
        if "foto_eq" in request.files and request.files["foto_eq"].filename:
            f = request.files["foto_eq"]
            dados_foto = f.read()
            if dados_foto:
                foto_bytes = dados_foto
                foto_mime = clean_mime(f.mimetype, "image/jpeg")

        metricas = extrair_metricas_audio(audio_bytes, audio_mime)

        prompt_usuario = (
            "Analise este áudio vindo da Yamaha 01V96 e diga exatamente o que ajustar na mesa para melhorar a voz.\n"
            f"Dados técnicos da captura: {metricas}"
        )
        if observacao:
            prompt_usuario += f"\nContexto informado pelo operador: {observacao}"
        if foto_bytes:
            prompt_usuario += "\nConsidere também a foto anexa da tela da mesa."

        try:
            resposta = gerar_com_gemini(audio_bytes, audio_mime, foto_bytes, foto_mime, prompt_usuario)
            return jsonify({"resposta": resposta})
        except Exception as gemini_err:
            if eh_erro_temporario(gemini_err):
                nvidia_key = os.environ.get("NVIDIA_API_KEY", "").strip()
                groq_key = os.environ.get("GROQ_API_KEY", "").strip()

                resposta_fallback = (
                    chamar_openai_compativel(
                        NVIDIA_BASE_URL, nvidia_key, NVIDIA_MODELOS,
                        metricas, observacao, foto_bytes, foto_mime, "NVIDIA NIM"
                    )
                    or chamar_openai_compativel(
                        GROQ_BASE_URL, groq_key, GROQ_MODELOS,
                        metricas, observacao, foto_bytes, foto_mime, "Groq"
                    )
                )
                if resposta_fallback:
                    return jsonify({"resposta": resposta_fallback})
            raise

    except Exception as e:
        app.logger.exception("Falha em POST /analisar")
        return jsonify({"erro": f"Erro ao processar análise: {str(e)}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
