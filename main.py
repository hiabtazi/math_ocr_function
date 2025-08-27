import os
import json
import requests
from datetime import datetime, timedelta
from appwrite.client import Client
from appwrite.services.databases import Databases
from appwrite.services.storage import Storage
import pytesseract
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import torch

# --- التحميل المسبق للنموذج ---
# هذه الخطوة تتم مرة واحدة فقط عندما تبدأ الدالة لأول مرة
try:
    print("Loading TrOCR model for handwritten math...")
    device = torch.device("cpu")
    processor = TrOCRProcessor.from_pretrained('tjoab/latex_finetuned')
    model = VisionEncoderDecoderModel.from_pretrained('tjoab/latex_finetuned').to(device)
    print("TrOCR Model loaded successfully.")
    MODEL_LOAD_ERROR = None
except Exception as e:
    print(f"CRITICAL ERROR: Failed to load the TrOCR model: {e}")
    MODEL_LOAD_ERROR = e
    processor = None
    model = None

def main(context):
    if MODEL_LOAD_ERROR:
        context.error(f"Function cannot run because the model failed to load initially: {MODEL_LOAD_ERROR}")
        return context.res.json({'success': False, 'message': 'Model loading error.'})

    # --- 1. تهيئة Appwrite وقراءة بيانات الـ Trigger ---
    client = Client()
    client.set_endpoint(os.environ["APPWRITE_ENDPOINT"])
    client.set_project(os.environ["APPWRITE_PROJECT_ID"])
    client.set_key(os.environ["APPWRITE_API_KEY"])
    
    storage = Storage(client)
    databases = Databases(client)

    try:
        payload = json.loads(context.req.body)
        file_id = payload['$id']
        bucket_id = payload['bucketId']
        user_id_permission = next((p for p in payload['$permissions'] if p.startswith('read("user:')), None)
        if not user_id_permission:
            raise ValueError("User ID not found.")
        user_id = user_id_permission.split('user:')[1].replace('")', '')
    except Exception as e:
        context.error(f"Failed to parse trigger data: {e}")
        return context.res.json({'success': False, 'message': 'Invalid trigger data.'})

    context.log(f"Starting process for file {file_id}")
    
    # --- 2. تحميل الصورة وتشغيل الـ OCRs ---
    image_path = f"/tmp/{file_id}"
    try:
        file_data = storage.get_file_download(bucket_id, file_id)
        with open(image_path, "wb") as f:
            f.write(file_data)
        
        img = Image.open(image_path).convert("RGB")

        # Tesseract للنص العادي
        text_from_tesseract = pytesseract.image_to_string(img, lang='ara+eng')
        context.log(f"Tesseract result: '{text_from_tesseract}'")

        # TrOCR للمعادلات
        pixel_values = processor(images=img, return_tensors="pt").pixel_values.to(device)
        generated_ids = model.generate(pixel_values, max_length=128)
        latex_from_trocr = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        context.log(f"Math OCR result: '{latex_from_trocr}'")
        
    except Exception as e:
        context.error(f"OCR process failed: {e}")
        return context.res.json({'success': False, 'message': 'OCR failed.'})
    finally:
        if os.path.exists(image_path):
            os.remove(image_path)

    # --- 3. الدمج باستخدام Gemini API ---
    try:
        api_key = os.environ["GEMINI_API_KEY"]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={api_key}"
        headers = {"Content-Type": "application/json"}
        
        prompt = f"""
        Merge these two OCR outputs and create flashcards. Tesseract is for plain text, TrOCR is for LaTeX math.
        TESSERACT: --- {text_from_tesseract} ---
        TrOCR (LATEX): --- {latex_from_trocr} ---
        RULES: Respond ONLY with a valid JSON array of objects (question, answer). Prioritize TrOCR for formulas.
        JSON OUTPUT:
        """
        
        body = { "contents": [{"parts": [{"text": prompt}]}] }
        response = requests.post(url, headers=headers, json=body, timeout=90)
        response.raise_for_status()
        
        response_json = response.json()
        json_string = response_json['candidates'][0]['content']['parts'][0]['text']
        json_string = json_string.strip().replace("```json", "").replace("```", "")
        flashcards = json.loads(json_string)

    except Exception as e:
        context.error(f"Gemini API call failed: {e}")
        return context.res.json({'success': False, 'message': 'Gemini API error.'})

    # --- 4. تخزين البطاقات في قاعدة البيانات ---
    db_id = os.environ['APPWRITE_DATABASE_ID']
    collection_id = os.environ['FLASHCARDS_COLLECTION_ID']
    cards_created_count = 0
    
    for card in flashcards:
        try:
            databases.create_document(
                database_id=db_id, collection_id=collection_id, document_id='unique()',
                data={
                    'question': card.get('question', 'N/A'), 'answer': card.get('answer', 'N/A'),
                    'level': 1, 'next_review_at': (datetime.now() + timedelta(days=1)).isoformat(),
                    'user_id': user_id
                },
                permissions=[f'read("user:{user_id}")', f'update("user:{user_id}")', f'delete("user:{user_id}")']
            )
            cards_created_count += 1
        except Exception as e:
            context.log(f"Failed to save card: {card.get('question', '')}. Error: {e}")

    context.log(f"Process complete. Created {cards_created_count} cards.")
    return context.res.json({'success': True, 'cards_created': cards_created_count})