"""
Processamento do áudio (etapa 2): acha o comando VOCALIZE e recorta a vocalização.

Fluxo:
1. Etapa A (extração): divide o áudio nos silêncios, reconhece palavras com Vosk
   e monta uma lista cronológica única de eventos (sons e palavras).
2. Etapa B (split por índice): localiza cada ocorrência do comando na posição i,
   junta os sons anteriores como vocalização e busca o rótulo à frente.
3. Salva cada vocalização recortada em um arquivo .wav.

Dependências:
    pip install vosk pydub
Modelo em português (baixar e descompactar como "model/"):
    https://alphacephei.com/vosk/models  ->  vosk-model-small-pt-0.3

Uso:
    python processar_audio.py uploads/ARQUIVO.wav [pasta_do_modelo]
"""

import json
import sys
from pathlib import Path

from pydub import AudioSegment
from pydub.silence import detect_nonsilent
from vosk import KaldiRecognizer, Model, SetLogLevel

KEYWORD = "rotular"
LABELS = ["raiva", "alegria", "tristeza"]   # PROVISÓRIO: trocar pelos rótulos definidos

# --- Divisão por silêncio ---
MIN_SILENCE_MS = 400          # pausa mínima para separar dois trechos
SILENCE_THRESH_DBFS = None    # None = automático (média do áudio - 16 dB); ou ex.: -45
PADDING_MS = 150              # folga colocada em volta de cada trecho

# --- Recorte da vocalização e rótulo ---
MAX_VOCALIZATION_MS = 5000    # duração máxima do recorte antes do comando
MIN_PRE_MS = 300              # duração mínima para considerar som não transcrito no mesmo trecho
MAX_LABEL_DELAY_MS = 2500     # tempo máximo após o fim do comando para aceitar o rótulo

# --- Reconhecimento ---
USE_GRAMMAR = True           # False = vocabulário aberto; True = lista fechada + [unk]
MIN_CONF = 0.5                # confiança mínima de uma palavra para ser aceita
DEFAULT_MODEL_PATH = "model"
OUTPUT_ROOT = Path("saida")


def segmentar(audio: AudioSegment) -> list[tuple[int, int]]:
    """Divide o áudio nos silêncios. Devolve [(início_ms, fim_ms), ...]."""
    if len(audio) == 0 or audio.dBFS == float("-inf"):
        return []

    limiar = SILENCE_THRESH_DBFS if SILENCE_THRESH_DBFS is not None else audio.dBFS - 16
    faixas = detect_nonsilent(
        audio, min_silence_len=MIN_SILENCE_MS, silence_thresh=limiar, seek_step=10
    )

    trechos = []
    ultimo_fim = 0
    for inicio, fim in faixas:
        inicio = max(ultimo_fim, inicio - PADDING_MS)
        fim = min(len(audio), fim + PADDING_MS)
        if fim > inicio:
            trechos.append((inicio, fim))
            ultimo_fim = fim
    return trechos


def reconhecer(model: Model, trecho: AudioSegment) -> list[dict]:
    """Reconhece palavras em um trecho: [{word, start_ms, end_ms, conf}, ...]
    (tempos relativos ao início do trecho)."""
    trecho = trecho.set_frame_rate(16000).set_channels(1).set_sample_width(2)
    if USE_GRAMMAR:
        gramatica = json.dumps([KEYWORD, *LABELS, "[unk]"])
        rec = KaldiRecognizer(model, 16000, gramatica)
    else:
        rec = KaldiRecognizer(model, 16000)
    rec.SetWords(True)

    dados = trecho.raw_data
    for i in range(0, len(dados), 8000):
        rec.AcceptWaveform(dados[i:i + 8000])
    resultado = json.loads(rec.FinalResult())

    return [
        {
            "word": w["word"].lower(),
            "start_ms": int(w["start"] * 1000),
            "end_ms": int(w["end"] * 1000),
            "conf": w.get("conf", 1.0),
        }
        for w in resultado.get("result", [])
        if w.get("conf", 1.0) >= MIN_CONF
    ]


def extrair_eventos(audio: AudioSegment, model: Model) -> list[dict]:
    """Converte o áudio inteiro em uma lista única e ordenada de eventos:
    [{"inicio_ms": int, "fim_ms": int, "texto": str, "conf": float}, ...]
    """
    faixas = segmentar(audio)
    print(f"{len(faixas)} trecho(s) acústico(s) encontrado(s)\n")

    eventos = []
    for inicio, fim in faixas:
        palavras = reconhecer(model, audio[inicio:fim])

        if not palavras:
            eventos.append({
                "inicio_ms": inicio,
                "fim_ms": fim,
                "texto": "[som]",
                "conf": 1.0,
            })
            continue

        cursor_ms = inicio
        for w in palavras:
            w_ini = inicio + w["start_ms"]
            w_fim = inicio + w["end_ms"]

            if w_ini - cursor_ms >= MIN_PRE_MS:
                eventos.append({
                    "inicio_ms": cursor_ms,
                    "fim_ms": w_ini,
                    "texto": "[som]",
                    "conf": 1.0,
                })

            texto = "[som]" if w["word"] == "[unk]" else w["word"]
            eventos.append({
                "inicio_ms": w_ini,
                "fim_ms": w_fim,
                "texto": texto,
                "conf": w["conf"],
            })
            cursor_ms = max(cursor_ms, w_fim)

        if fim - cursor_ms >= MIN_PRE_MS:
            eventos.append({
                "inicio_ms": cursor_ms,
                "fim_ms": fim,
                "texto": "[som]",
                "conf": 1.0,
            })

    return eventos


def dividir_por_comando(eventos: list[dict]) -> list[dict]:
    """Localiza cada comando na posição i, junta os sons anteriores e busca o rótulo."""
    indices_comando = [i for i, ev in enumerate(eventos) if ev["texto"] == KEYWORD]

    ocorrencias = []
    limite_anterior_ms = 0

    for idx in indices_comando:
        cmd = eventos[idx]

        # Vocalização: volta juntando todos os "[som]" consecutivos antes do comando
        vocalizacao = None
        k = idx - 1
        ini_voc = None
        fim_voc = None

        while k >= 0 and eventos[k]["texto"] == "[som]":
            ev = eventos[k]
            if ev["fim_ms"] <= limite_anterior_ms:
                break
            if fim_voc is None:
                fim_voc = min(ev["fim_ms"], cmd["inicio_ms"])
            ini_voc = max(
                limite_anterior_ms,
                ev["inicio_ms"],
                cmd["inicio_ms"] - MAX_VOCALIZATION_MS,
            )
            k -= 1

        if ini_voc is not None and fim_voc is not None and fim_voc > ini_voc:
            vocalizacao = (ini_voc, fim_voc)

        # Rótulo: avança ignorando "[som]" (respiros/ruídos) até encontrar o rótulo no prazo
        rotulo = None
        fim_evento_ms = cmd["fim_ms"]

        for j in range(idx + 1, len(eventos)):
            prox = eventos[j]
            if prox["texto"] == KEYWORD:
                break
            if prox["inicio_ms"] - cmd["fim_ms"] > MAX_LABEL_DELAY_MS:
                break
            if prox["texto"] in LABELS:
                rotulo = prox["texto"]
                fim_evento_ms = prox["fim_ms"]
                break

        ocorrencias.append({
            "comando_ms": cmd["inicio_ms"],
            "vocalizacao": vocalizacao,
            "rotulo": rotulo,
        })

        limite_anterior_ms = fim_evento_ms

    return ocorrencias


def formatar(ms: int) -> str:
    return f"{ms // 60000:02d}:{(ms // 1000) % 60:02d}.{ms % 1000:03d}"


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("Uso: python processar_audio.py uploads/ARQUIVO.wav [pasta_do_modelo]")

    caminho = Path(sys.argv[1])
    if not caminho.exists():
        sys.exit(f"Erro: arquivo não encontrado: {caminho}")

    model_path = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_MODEL_PATH
    if not Path(model_path).exists():
        sys.exit(f"Erro: pasta do modelo Vosk não encontrada: {model_path}")

    SetLogLevel(-1)
    model = Model(model_path)
    audio = AudioSegment.from_file(caminho)
    print(f"Áudio: {caminho.name} ({formatar(len(audio))})")

    eventos = extrair_eventos(audio, model)
    for n, ev in enumerate(eventos):
        print(f"[{n:02d}] {formatar(ev['inicio_ms'])} → {formatar(ev['fim_ms'])}  {ev['texto']}({ev['conf']:.2f})")

    ocorrencias = dividir_por_comando(eventos)
    print(f"\n{len(ocorrencias)} comando(s) {KEYWORD.upper()} encontrado(s)")

    pasta = OUTPUT_ROOT / caminho.stem
    pasta.mkdir(parents=True, exist_ok=True)
    for n, oc in enumerate(ocorrencias, start=1):
        arquivo = "(sem vocalização antes do comando)"
        if oc["vocalizacao"]:
            ini, fim = oc["vocalizacao"]
            nome_rotulo = oc["rotulo"] or "sem_rotulo"
            destino = pasta / f"{n:02d}_{nome_rotulo}.wav"
            audio[ini:fim].export(destino, format="wav")
            arquivo = f"{destino}  ({formatar(ini)} → {formatar(fim)})"
        print(
            f"  #{n} comando em {formatar(oc['comando_ms'])} | "
            f"rótulo: {oc['rotulo'] or 'não identificado'} | vocalização: {arquivo}"
        )


if __name__ == "__main__":
    main()