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
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
]

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NVIDIA_MODELOS = [
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nvidia/nemotron-3.5-bolt-e4b",
]

SYSTEM_PROMPT = """
Você é um engenheiro de som ao vivo especialista na mesa digital Yamaha 01V96.
Sua tarefa é analisar o áudio capturado da saída da mesa (as métricas acústicas extraídas e/ou o áudio, além da foto da tela de EQ se enviada) e orientar o operador de forma direta, prática e objetiva sobre o que ajustar na própria mesa para melhorar o timbre e a inteligibilidade da voz.

Estruture sempre sua resposta nestes 4 tópicos curtos:
1. **Diagnóstico Rápido:** O que está sobrando ou faltando (ex.: excesso de médio-grave em 200-350 Hz, voz abafada, sibilância em 6-8 kHz, ruído de fundo ou sinal clipando).
2. **Equalização na 01V96 (Tela EQ):** Indique exatamente onde mexer (ex.: ligar HPF em 90-100 Hz; cortar -3 dB em 250 Hz com Q 2.0; dar +2.5 dB em 4.5 kHz). Se houver foto da tela da mesa, comente a curva atual.
3. **Dinâmica (Compressor / Gate):** Sugira ajustes práticos de Threshold, Ratio, Attack e Release caso a voz esteja oscilando demais ou pegando vazamento.
4. **Ganho e Estrutura:** Alerte caso o sinal esteja chegando muito baixo ou distorcido na gravação.
"""


def get_gemini_client():
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Variável de ambiente GEMINI_API_KEY não configurada no Render.")
    return genai.Client(api_key=api_key)


def clean_mime(mime_value, fallback):
    if not mime_value:
        return fallback
    return mime_value.split(";")[0].strip() or fallback


def analisar_metricas_wav(audio_bytes):
    """Extrai pico, RMS e fator de crista em dBFS caso o áudio seja WAV PCM."""
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            duracao = n_frames / float(framerate) if framerate else 0.0
            raw = wf.readframes(n_frames)

        if not raw or sampwidth not in (1, 2):
            return f"Tamanho do arquivo: {len(audio_bytes)} bytes (formato não-WAV)."

        max_possible = float((1 << (8 * sampwidth - 1)) - 1)
        if sampwidth == 2:
            fmt = "<" + ("h" * (len(raw) // 2))
            samples = struct.unpack(fmt, raw)
        else:
            samples = [b - 128 for b in raw]

        if not samples:
            return f"Tamanho do arquivo: {len(audio_bytes)} bytes, duração ~{duracao:.1f}s (sem amostras)."

        pico_abs = max(abs(s) for s in samples)
        soma_quadrados = sum(s * s for s in samples)
        rms = math.sqrt(soma_quadrados / len(samples))

        pico_dbfs = 20.0 * math.log10(pico_abs / max_possible) if pico_abs > 0 else -120.0
        rms_dbfs = 20.0 * math.log10(rms / max_possible) if rms > 0 else -120.0
        crest_db = pico_dbfs - rms_dbfs

        return (
            f"Duração: {duracao:.1f}s | Canais: {n_channels} | Taxa: {framerate} Hz | "
            f"Pico: {pico_dbfs:.1f} dBFS | RMS médio: {rms_dbfs:.1f} dBFS | "
            f"Fator de crista (dinâmica): {crest_db:.1f} dB"
        )
    except Exception:
        return f"Tamanho do arquivo: {len(audio_bytes)} bytes (áudio comprimido do navegador)."


def eh_erro_temporario(exc):
    msg = str(exc)
    return (
        ("503" in msg)
        or ("UNAVAILABLE" in msg.upper())
        or ("429" in msg)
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
                        time.sleep(1.0)
                        continue
                    break
                raise
    raise ultimo_erro


def gerar_com_nvidia_nim(metricas_texto, observacao, foto_bytes, foto_mime):
    api_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if not api_key:
        return None

    texto_prompt = (
        f"Métricas de captura do áudio da Yamaha 01V96: {metricas_texto}\n"
        f"Contexto do operador: {observacao or 'não informado'}\n"
        "Com base nesses dados e na foto da tela da mesa (se enviada), "
        "gere a orientação prática nos 4 tópicos solicitados."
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

    for modelo in NVIDIA_MODELOS:
        payload = {
            "model": modelo,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.4,
            "max_tokens": 900,
        }
        try:
            r = requests.post(NVIDIA_BASE_URL, headers=headers, json=payload, timeout=45)
            if r.status_code == 200:
                data = r.json()
                choices = data.get("choices") or []
                if choices:
                    content = choices[0].get("message", {}).get("content")
                    if content:
                        return f"*(Análise via NVIDIA NIM — {modelo})*\n\n{content}"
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

        prompt_usuario = "Analise este áudio vindo da Yamaha 01V96 e diga exatamente o que ajustar na mesa para melhorar a voz."
        if observacao:
            prompt_usuario += f"\nContexto informado pelo operador: {observacao}"
        if foto_bytes:
            prompt_usuario += "\nConsidere também a foto anexa da tela da mesa."

        try:
            resposta = gerar_com_gemini(audio_bytes, audio_mime, foto_bytes, foto_mime, prompt_usuario)
            return jsonify({"resposta": resposta})
        except Exception as gemini_err:
            if eh_erro_temporario(gemini_err):
                metricas = analisar_metricas_wav(audio_bytes)
                resposta_nim = gerar_com_nvidia_nim(metricas, observacao, foto_bytes, foto_mime)
                if resposta_nim:
                    return jsonify({"resposta": resposta_nim})
            raise

    except Exception as e:
        app.logger.exception("Falha em POST /analisar")
        return jsonify({"erro": f"Erro ao processar análise: {str(e)}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
