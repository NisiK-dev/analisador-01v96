import os
import time
from flask import Flask, request, jsonify, render_template
from google import genai
from google.genai import types

app = Flask(__name__)

SYSTEM_PROMPT = """
Você é um engenheiro de som ao vivo especialista na mesa digital Yamaha 01V96.
Sua tarefa é analisar o áudio capturado da saída da mesa (e a foto da tela de EQ, se enviada) e orientar o operador de forma direta, prática e objetiva sobre o que ajustar na própria mesa para melhorar o timbre e a inteligibilidade da voz.

Estruture sempre sua resposta nestes 4 tópicos curtos:
1. **Diagnóstico Rápido:** O que está sobrando ou faltando (ex.: excesso de médio-grave em 200-350 Hz, voz abafada, sibilância em 6-8 kHz, ruído de fundo ou sinal clipando).
2. **Equalização na 01V96 (Tela EQ):** Indique exatamente onde mexer (ex.: ligar HPF em 90-100 Hz; cortar -3 dB em 250 Hz com Q 2.0; dar +2.5 dB em 4.5 kHz). Se houver foto da tela da mesa, comente a curva atual.
3. **Dinâmica (Compressor / Gate):** Sugira ajustes práticos de Threshold, Ratio, Attack e Release caso a voz esteja oscilando demais ou pegando vazamento.
4. **Ganho e Estrutura:** Alerte caso o sinal esteja chegando muito baixo ou distorcido na gravação.
"""


def get_client():
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Variável de ambiente GEMINI_API_KEY não configurada no Render.")
    return genai.Client(api_key=api_key)


def clean_mime(mime_value, fallback):
    if not mime_value:
        return fallback
    return mime_value.split(";")[0].strip() or fallback


def gerar_com_retry(client, contents, max_tentativas=3):
    ultimo_erro = None
    for tentativa in range(1, max_tentativas + 1):
        try:
            return client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                ),
            )
        except Exception as e:
            ultimo_erro = e
            msg = str(e)
            eh_sobrecarga = ("503" in msg) or ("UNAVAILABLE" in msg.upper()) or ("high demand" in msg.lower())
            if eh_sobrecarga and tentativa < max_tentativas:
                time.sleep(1.5 * tentativa)
                continue
            raise
    raise ultimo_erro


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

        prompt_usuario = "Analise este áudio vindo da Yamaha 01V96 e diga exatamente o que ajustar na mesa para melhorar a voz."
        if observacao:
            prompt_usuario += f"\nContexto informado pelo operador: {observacao}"

        contents = [
            types.Part.from_bytes(data=audio_bytes, mime_type=audio_mime),
        ]

        if "foto_eq" in request.files and request.files["foto_eq"].filename:
            foto_file = request.files["foto_eq"]
            foto_bytes = foto_file.read()
            if foto_bytes:
                foto_mime = clean_mime(foto_file.mimetype, "image/jpeg")
                contents.append(types.Part.from_bytes(data=foto_bytes, mime_type=foto_mime))
                prompt_usuario += "\nConsidere também a foto anexa da tela da mesa."

        contents.append(prompt_usuario)

        client = get_client()
        response = gerar_com_retry(client, contents)

        if not response.text:
            return jsonify({"erro": "O Gemini não retornou texto na análise. Tente novamente."}), 502

        return jsonify({"resposta": response.text})

    except Exception as e:
        app.logger.exception("Falha em POST /analisar")
        return jsonify({"erro": f"Erro ao processar análise: {str(e)}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
