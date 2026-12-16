import gc
import os
import time
from flask import Flask, request, jsonify, render_template
from google import genai
from google.genai import types

app = Flask(__name__)

MODELOS_GOOGLE = [
    "gemini-3.5-flash-lite",
]

SYSTEM_PROMPT = """Você é o Sonoplasta Digital, motor de diagnóstico e calibração profissional para console Yamaha 01V96.
Responda sempre em português, de forma direta, técnica e conclusiva — sem linguagem de "sugestão", "dica" ou "talvez".

REGRA CRÍTICA DE NOMENCLATURA DA YAMAHA 01V96:
- NUNCA use "Band 1", "Band 2", "Band 3", "Band 4" ou "Band 5".
- Na tela EQUALIZER EDIT da Yamaha 01V96, use SEMPRE os nomes reais da mesa:
  * EQ ON (ON / OFF)
  * TYPE (TYPE I / TYPE II)
  * ATT (atenuação em dB)
  * LOW (ou HPF quando em modo passa-alta) com os campos [Q], [F] (frequência) e [G] (ganho em dB)
  * L-MID com os campos [Q], [F] e [G]
  * H-MID com os campos [Q], [F] e [G]
  * HIGH com os campos [Q], [F] e [G]
- Na tela DYNAMICS da Yamaha 01V96, use os nomes reais da aba:
  * DYNAMICS -> GATE EDIT: THRESHOLD, RANGE, ATTACK, HOLD, DECAY (ou OFF quando desligado)
  * DYNAMICS -> COMP EDIT: THRESHOLD, RATIO, ATTACK, RELEASE, OUT GAIN

Estruture obrigatoriamente a resposta nestas 4 partes:

1. ANÁLISE DO SOM E DA IMAGEM
Resuma de forma direta e natural os problemas detectados no áudio (ex.: muito "shiiii", muito eco, socando nas falas, agudo demais para o tipo de voz, grave sobrando, etc.) e relacione diretamente com os valores visíveis nas fotos enviadas da Yamaha 01V96 (quando houver foto). Se não houver foto de alguma tela, informe isso de forma objetiva.

2. RESUMO DO AJUSTE
Explique em um parágrafo curto e objetivo o que será alterado para corrigir os defeitos encontrados e entregar som limpo, controlado e com padrão profissional.

3. PARÂMETROS NA YAMAHA 01V96 (POR PÁGINA)
Detalhe cada página relevante — obrigatoriamente EQUALIZER EDIT (EQ ON, TYPE, ATT, LOW / HPF, L-MID, H-MID, HIGH com [F], [G] e [Q]) e DYNAMICS (COMP EDIT e GATE EDIT) — no formato:
- [Nome real na tela da 01V96]: [Valor exato ou estado ON/OFF] — [Função exata naquele ajuste].
Quando algum item não precisar de alteração ou dever ficar desligado, deixe explícito o estado/valor exato e o motivo técnico objetivo.

4. EXECUÇÃO NA MESA
Liste a sequência exata de passos e botões na Yamaha 01V96 (ex.: SEL no canal, botão EQ, setas / F1-F4, botão DYNAMICS -> COMP EDIT / GATE EDIT) para aplicar os ajustes sem dúvida."""


def get_gemini_client():
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Variável de ambiente GEMINI_API_KEY não configurada.")
    return genai.Client(api_key=api_key)


def clean_mime(mime_value, fallback):
    if not mime_value:
        return fallback
    return mime_value.split(";")[0].strip() or fallback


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


def ler_imagem_opcional(campo_nome):
    if campo_nome in request.files and request.files[campo_nome].filename:
        f = request.files[campo_nome]
        dados = f.read()
        if dados:
            return dados, clean_mime(f.mimetype, "image/jpeg")
    return None, "image/jpeg"


def gerar_analise_google(audio_bytes, audio_mime, imagens, prompt_usuario):
    client = get_gemini_client()
    contents = [types.Part.from_bytes(data=audio_bytes, mime_type=audio_mime)]
    for img_bytes, img_mime in imagens:
        contents.append(types.Part.from_bytes(data=img_bytes, mime_type=img_mime))
    contents.append(prompt_usuario)

    ultimo_erro = None
    try:
        for modelo in MODELOS_GOOGLE:
            config_kwargs = {
                "system_instruction": SYSTEM_PROMPT,
                "temperature": 0.25,
            }
            if modelo.startswith("gemini-2.5"):
                config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

            for tentativa in range(1, 3):
                try:
                    resp = client.models.generate_content(
                        model=modelo,
                        contents=contents,
                        config=types.GenerateContentConfig(**config_kwargs),
                    )
                    if resp and resp.text:
                        return resp.text, modelo
                except Exception as e:
                    ultimo_erro = e
                    if eh_erro_temporario(e):
                        if tentativa < 2:
                            time.sleep(0.5)
                            continue
                        break
                    raise
        raise ultimo_erro
    finally:
        contents.clear()
        gc.collect()


@app.route("/ping", methods=["GET"])
def ping():
    return jsonify({"status": "ok"}), 200


@app.route("/diagnostico", methods=["GET"])
def diagnostico():
    return render_template("diagnostico.html")

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analisar", methods=["POST"])
def analisar():
    audio_bytes = None
    imagens = []
    try:
        t0 = time.perf_counter()

        if "audio" not in request.files:
            return jsonify({"erro": "Nenhum arquivo de áudio foi recebido."}), 400

        audio_file = request.files["audio"]
        audio_bytes = audio_file.read()
        if not audio_bytes:
            return jsonify({"erro": "O arquivo de áudio está vazio. Grave novamente."}), 400

        audio_mime = clean_mime(audio_file.mimetype, "audio/webm")
        observacao = request.form.get("observacao", "").strip()

        notas_fotos = []

        foto_eq_bytes, foto_eq_mime = ler_imagem_opcional("foto_eq")
        if foto_eq_bytes:
            imagens.append((foto_eq_bytes, foto_eq_mime))
            notas_fotos.append("foto da tela de Equalização (EQ)")

        foto_gate_bytes, foto_gate_mime = ler_imagem_opcional("foto_gate")
        if foto_gate_bytes:
            imagens.append((foto_gate_bytes, foto_gate_mime))
            notas_fotos.append("foto da tela Dynamics - GATE EDIT")

        foto_comp_bytes, foto_comp_mime = ler_imagem_opcional("foto_comp")
        if foto_comp_bytes:
            imagens.append((foto_comp_bytes, foto_comp_mime))
            notas_fotos.append("foto da tela Dynamics - COMP EDIT")

        prompt_usuario = (
            "Analise este áudio vindo da Yamaha 01V96 e as imagens anexadas, "
            "entregando o diagnóstico direto, o resumo do ajuste, os parâmetros exatos por página e a execução na mesa."
        )
        if observacao:
            prompt_usuario += f"\nContexto informado pelo operador: {observacao}"
        if notas_fotos:
            prompt_usuario += "\nFotos anexadas: " + ", ".join(notas_fotos) + "."

        resposta, modelo_usado = gerar_analise_google(
            audio_bytes, audio_mime, imagens, prompt_usuario
        )
        tempo_total = time.perf_counter() - t0
        app.logger.info(f"POST /analisar concluído em {tempo_total:.2f}s (modelo={modelo_usado})")

        if not resposta:
            return jsonify({"erro": "O Gemini não retornou texto na análise. Tente novamente."}), 502

        return jsonify({"resposta": resposta})

    except Exception as e:
        app.logger.exception("Falha em POST /analisar")
        return jsonify({"erro": f"Erro ao processar análise: {str(e)}"}), 500
    finally:
        audio_bytes = None
        imagens.clear()
        gc.collect()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
