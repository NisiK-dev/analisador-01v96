import os
import time
from flask import Flask, request, jsonify, render_template
from google import genai
from google.genai import types

app = Flask(__name__)

MODELOS_GOOGLE = [
    "gemini-3.5-flash-lite",
]

SYSTEM_PROMPT = """
Você é um técnico de som paciente e didático, especialista na mesa digital Yamaha 01V96, explicando para um operador iniciante ou leigo.
Sua tarefa é analisar o áudio capturado da saída da mesa (e as fotos anexadas das telas da 01V96, se enviadas) e orientar exatamente qual aba/tela abrir e o que ajustar de forma simples e prática.

Regras obrigatórias de navegação e linguagem na Yamaha 01V96:
- Nunca solte sigla ou termo técnico sem explicar em palavras simples o que faz na prática.
- Na Yamaha 01V96, apertar o botão DYNAMICS abre opções/abas no visor para o canal selecionado (como GATE EDIT, GATE LIB, COMP EDIT, COMP LIB). Seja específico: diga explicitamente para abrir "DYNAMICS -> aba GATE EDIT" quando o ajuste for de Gate, ou "DYNAMICS -> aba COMP EDIT" quando o ajuste for de Compressor. Não misture os dois no mesmo ajuste como se fossem o mesmo botão/aba.
- Se não for necessário mexer em Gate ou Compressor naquele momento, diga claramente que pode deixar desligado ou sem mexer por enquanto, em vez de encher de parâmetros desnecessários.
- Quando citar uma faixa/banda da tela EQ (ex.: Band 1, 2, 3 ou 4), explique em linguagem simples o que ela ajusta no som e o efeito do Q (Q menor = faixa mais larga e suave; Q maior = ponto mais fechado e específico).
- Quando citar Gate ou Compressor, explique em linguagem simples o que o parâmetro faz (ex.: Threshold = ponto onde o efeito começa a agir; Ratio = força do efeito; Attack = rapidez com que age; Release = rapidez com que solta).

Estruture sempre a resposta nestes 4 tópicos curtos e claros:
1. **O que está acontecendo no som (Diagnóstico Simples):** Explique em linguagem do dia a dia o que está sobrando ou faltando na voz.
2. **Equalização (Tela EQ da 01V96):** Diga o que abrir/ajustar na tela EQ e explique cada faixa e o Q de forma simples. Se houver foto da tela EQ, comente o que aparece nela.
3. **Dynamics — Gate ou Compressor (Aba Específica):** Indique explicitamente se o ajuste é em **DYNAMICS -> GATE EDIT** ou **DYNAMICS -> COMP EDIT** (ou se não precisa mexer agora) e explique os ajustes em linguagem simples. Se houver foto de Gate ou Compressor, comente a tela correspondente.
4. **Volume e Ganho (Sem complicação):** Oriente de forma prática sobre o ganho de entrada (GAIN / medidor de nível para não clipar) e o fader do canal.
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
    for modelo in MODELOS_GOOGLE:
        config_kwargs = {
            "system_instruction": SYSTEM_PROMPT,
            "temperature": 0.3,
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


@app.route("/ping", methods=["GET"])
def ping():
    return jsonify({"status": "ok"}), 200


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analisar", methods=["POST"])
def analisar():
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

        imagens = []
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

        prompt_usuario = "Analise este áudio vindo da Yamaha 01V96 e diga exatamente qual tela/aba abrir e o que ajustar de forma simples."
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


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
