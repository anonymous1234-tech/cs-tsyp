from flask import Flask, request, jsonify
from langdetect import detect, detect_langs, LangDetectException
import logging
import traceback

# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Mapping des codes de langue vers les noms complets
LANGUAGE_NAMES = {
    'af': 'Afrikaans', 'ar': 'Arabic', 'bg': 'Bulgarian', 'bn': 'Bengali',
    'ca': 'Catalan', 'cs': 'Czech', 'cy': 'Welsh', 'da': 'Danish',
    'de': 'German', 'el': 'Greek', 'en': 'English', 'es': 'Spanish',
    'et': 'Estonian', 'fa': 'Persian', 'fi': 'Finnish', 'fr': 'French',
    'gu': 'Gujarati', 'he': 'Hebrew', 'hi': 'Hindi', 'hr': 'Croatian',
    'hu': 'Hungarian', 'id': 'Indonesian', 'it': 'Italian', 'ja': 'Japanese',
    'kn': 'Kannada', 'ko': 'Korean', 'lt': 'Lithuanian', 'lv': 'Latvian',
    'mk': 'Macedonian', 'ml': 'Malayalam', 'mr': 'Marathi', 'ne': 'Nepali',
    'nl': 'Dutch', 'no': 'Norwegian', 'pa': 'Punjabi', 'pl': 'Polish',
    'pt': 'Portuguese', 'ro': 'Romanian', 'ru': 'Russian', 'sk': 'Slovak',
    'sl': 'Slovenian', 'so': 'Somali', 'sq': 'Albanian', 'sv': 'Swedish',
    'sw': 'Swahili', 'ta': 'Tamil', 'te': 'Telugu', 'th': 'Thai',
    'tl': 'Tagalog', 'tr': 'Turkish', 'uk': 'Ukrainian', 'ur': 'Urdu',
    'vi': 'Vietnamese', 'zh-cn': 'Chinese (Simplified)', 'zh-tw': 'Chinese (Traditional)'
}

@app.route('/health', methods=['GET'])
def health_check():
    """Endpoint de santé de l'API"""
    return jsonify({
        "status": "healthy",
        "service": "Language Detection API",
        "version": "1.0.0"
    })

@app.route('/detect', methods=['POST'])
def detect_language():
    """
    Endpoint principal de détection de langue
    Accepte: {"text": "votre texte ici"}
    Retourne: la langue détectée avec confiance
    """
    try:
        # Récupérer les données JSON
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({
                "error": "Le champ 'text' est requis dans le corps de la requête"
            }), 400
        
        text = data['text'].strip()
        
        # Vérifier que le texte n'est pas vide
        if not text:
            return jsonify({
                "error": "Le texte ne peut pas être vide"
            }), 400
        
        # Détection de la langue
        primary_lang = detect(text)
        all_languages = detect_langs(text)
        
        # CORRECTION: Calcul de la confiance de manière sécurisée
        confidence = 0.0
        for lang in all_languages:
            if lang.lang == primary_lang:
                confidence = lang.prob
                break
        
        # Formater la réponse
        response = {
            "input_text": text,
            "detected_language": {
                "code": primary_lang,
                "name": LANGUAGE_NAMES.get(primary_lang, "Unknown"),
                "confidence": round(confidence * 100, 2)
            },
            "all_possibilities": [
                {
                    "code": lang.lang,
                    "name": LANGUAGE_NAMES.get(lang.lang, "Unknown"),
                    "confidence": round(lang.prob * 100, 2)
                }
                for lang in all_languages
            ]
        }
        
        logger.info(f"Langue détectée: {primary_lang} pour le texte: {text[:50]}...")
        
        return jsonify(response)
    
    except LangDetectException as e:
        logger.error(f"Erreur de détection: {str(e)}")
        return jsonify({
            "error": "Impossible de détecter la langue du texte fourni"
        }), 400
    
    except Exception as e:
        logger.error(f"Erreur interne: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")  # Ajout du traceback complet
        return jsonify({
            "error": f"Erreur interne du serveur: {str(e)}"
        }), 500

@app.route('/detect-simple', methods=['GET'])
def detect_language_simple():
    """
    Version simplifiée avec paramètre GET
    Usage: /detect-simple?text=your+text+here
    """
    text = request.args.get('text', '').strip()
    
    if not text:
        return jsonify({
            "error": "Le paramètre 'text' est requis"
        }), 400
    
    try:
        language = detect(text)
        return jsonify({
            "text": text,
            "language": language,
            "language_name": LANGUAGE_NAMES.get(language, "Unknown")
        })
    
    except LangDetectException as e:
        logger.error(f"Erreur de détection simple: {str(e)}")
        return jsonify({
            "error": "Impossible de détecter la langue"
        }), 400

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint non trouvé"}), 404

@app.errorhandler(405)
def method_not_allowed(error):
    return jsonify({"error": "Méthode non autorisée"}), 405

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)