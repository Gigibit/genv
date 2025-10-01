import os
import sys
import argparse
import uuid
import threading
import requests
from flask import Flask, request, jsonify, send_from_directory, abort, url_for

# --- Configurazione del percorso per l'importazione ---
# Aggiunge la cartella 'core' al percorso di ricerca di Python per permettere
# a 'generate.py' e ai suoi moduli interni (es. 'wan') di essere trovati.
CORE_DIR = os.path.dirname(os.path.realpath(__file__))
CORE_PATH = os.path.join(CORE_DIR, 'core')
if CORE_PATH not in sys.path:
    sys.path.insert(0, CORE_PATH)

# --- Importazione Diretta dalla cartella 'core' ---
try:
    from generate import generate, _validate_args
except ImportError as e:
    raise ImportError(f"Import fallito: {e}. Controlla che le dipendenze in 'core/requirements.txt' siano installate.")

# --- Inizializzazione dell'Applicazione Flask ---
app = Flask(__name__)

# --- Definizione delle Directory ---
OUTPUTS_FOLDER = os.path.join(os.getcwd(), 'outputs')
TEMP_INPUT_FOLDER = os.path.join(os.getcwd(), 'temp_inputs')
os.makedirs(OUTPUTS_FOLDER, exist_ok=True)
os.makedirs(TEMP_INPUT_FOLDER, exist_ok=True)


def run_generation_in_thread(args):
    """
    Funzione wrapper per eseguire la generazione in un thread separato
    e gestire la pulizia dei file temporanei.
    """
    temp_image_path = getattr(args, 'image', None)
    try:
        print(f"✅ Avvio della generazione in background per: {os.path.basename(args.save_file)}")
        print(f"   Parametri: {args}")
        generate(args)
        print(f"🎉 Generazione completata con successo: {args.save_file}")
    except Exception as e:
        print(f"❌ Errore durante la generazione per {getattr(args, 'save_file', 'N/A')}: {e}")
    finally:
        # Pulisce l'immagine temporanea scaricata, se esiste
        if temp_image_path and os.path.exists(temp_image_path):
            try:
                os.remove(temp_image_path)
                print(f"🗑️ File temporaneo eliminato: {temp_image_path}")
            except OSError as e:
                print(f"⚠️ Impossibile eliminare il file temporaneo {temp_image_path}: {e}")


@app.route('/generate', methods=['POST'])
def handle_generate_request():
    """
    Endpoint principale dell'API per avviare un nuovo processo di generazione.
    """
    if not request.is_json:
        return jsonify({"error": "La richiesta deve essere in formato JSON"}), 400

    data = request.get_json()
    task_name = data.get('task')
    prompt = data.get('prompt')

    # --- Validazione dell'Input Essenziale ---
    if not task_name or not prompt:
        return jsonify({"error": "I campi 'task' e 'prompt' sono obbligatori."}), 400
        
    # --- Impostazione della Directory dei Checkpoint (Solo VACE di default) ---
    # L'API usa di default i modelli VACE. È possibile sovrascrivere questo
    # comportamento specificando un'altra cartella con il campo "ckpt_dir" nel JSON.
    default_vace_ckpt_dir = "./Wan2.1-VACE-1.3B" if 'i2v' in task_name else "./Wan2.1-VACE-1.3B/roberta"
    
    checkpoint_dir = data.get('ckpt_dir', default_vace_ckpt_dir)

    if not os.path.isdir(checkpoint_dir):
        return jsonify({
            "error": f"La directory dei checkpoint ('{checkpoint_dir}') non esiste.",
            "solution": "Controlla che il nome e il percorso della cartella siano corretti."
        }), 400

    # --- Creazione dell'Oggetto Argomenti ---
    args = argparse.Namespace()
    
    # Valori obbligatori dalla richiesta
    args.task = task_name
    args.prompt = prompt
    args.ckpt_dir = checkpoint_dir
    
    # Default (sovrascrivibili via JSON)
    args.size = data.get('size', '832*480')
    args.offload_model = data.get('offload_model', True)
    args.t5_cpu = data.get('t5_cpu', True)
    args.sample_shift = data.get('sample_shift', 8.0)
    args.sample_guide_scale = data.get('sample_guide_scale', 6.0)

    # Altri parametri con valori standard non esposti nell'API per semplicità
    args.frame_num = None
    args.ulysses_size = 1
    args.ring_size = 1
    args.t5_fsdp = False
    args.dit_fsdp = False
    args.src_video = None
    args.src_mask = None
    args.src_ref_images = None
    args.use_prompt_extend = False
    args.base_seed = -1
    args.image = None
    args.first_frame = None
    args.last_frame = None
    args.sample_solver = 'unipc'
    args.sample_steps = None

    request_id = str(uuid.uuid4())

    # --- Gestione dell'Immagine (per task 'i2v') ---
    if 'i2v' in task_name:
        image_url = data.get('image_url')
        
        if not image_url:
            return jsonify({"error": "Il campo 'image_url' è obbligatorio per i task 'i2v'"}), 400
        
        try:
            response = requests.get(image_url, stream=True)
            response.raise_for_status()
            # Estrae l'estensione del file o usa .jpg come default
            content_type = response.headers.get('content-type', '').lower()
            ext = '.jpg' if 'jpeg' in content_type else '.png' if 'png' in content_type else '.jpg'
            temp_image_path = os.path.join(TEMP_INPUT_FOLDER, f"{request_id}{ext}")
            with open(temp_image_path, 'wb') as f:
                f.write(response.content)
            args.image = temp_image_path
        except requests.exceptions.RequestException as e:
            return jsonify({"error": f"Impossibile scaricare l'immagine da {image_url}: {e}"}), 400

    # --- Impostazione del File di Output ---
    suffix = '.png' if 't2i' in task_name else '.mp4'
    output_filename = f"{request_id}{suffix}"
    args.save_file = os.path.join(OUTPUTS_FOLDER, output_filename)

    # --- Validazione Finale degli Argomenti ---
    try:
        _validate_args(args)
    except Exception as e:
        # Se la validazione fallisce, pulisce l'immagine temporanea
        if args.image and os.path.exists(args.image):
            os.remove(args.image)
        return jsonify({'error': f'Argomenti non validi: {e}'}), 400

    # --- Avvio della Generazione in Background ---
    thread = threading.Thread(target=run_generation_in_thread, args=(args,))
    thread.start()

    # --- Risposta Immediata al Client ---
    return jsonify({
        "status": "processing_started",
        "request_id": request_id,
        "output_url": url_for('download_file', filename=output_filename, _external=True)
    }), 202


@app.route('/outputs/<path:filename>')
def download_file(filename):
    """
    Endpoint per servire e permettere il download dei file generati.
    """
    try:
        return send_from_directory(
            OUTPUTS_FOLDER,
            filename,
            as_attachment=True
        )
    except FileNotFoundError:
        abort(404, description="File non trovato. La generazione potrebbe essere ancora in corso o fallita.")


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
