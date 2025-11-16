import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_VERBOSITY"] = "warning"

import warnings
warnings.filterwarnings("ignore", message="urllib3 v2 only supports OpenSSL 1.1.1+")
warnings.filterwarnings("ignore", category=FutureWarning)
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import json
import re
import time
import torch  # Added for any torch ops
from data_fetch import fetch_stock_data, generate_chart

# BLIP: Tiny captioner for charts (fast, no config issues)
model_id = "Salesforce/blip-image-captioning-base"
processor = BlipProcessor.from_pretrained(model_id)
model = BlipForConditionalGeneration.from_pretrained(model_id)  # No dtype—defaults float32
model.to("cpu")

def extract_trends(image_path, text_prompt="Describe stock chart trends: rising/falling, patterns (e.g., head-shoulders), volume signals. Output JSON if possible: {'trend': 'rising', 'pattern': 'bullish', 'confidence': 0.8}"):
    if not os.path.exists(image_path):
        print(f"Chart missing: {image_path}. Auto-generating...")
        ticker = 'RELIANCE.NS'
        data = fetch_stock_data(ticker)
        image_path = generate_chart(data, ticker, image_path)
    
    image = Image.open(image_path).convert('RGB')
    
    inputs = processor(images=image, text=text_prompt, return_tensors="pt")
    
    print("Inputs keys:", list(inputs.keys()))
    if 'pixel_values' in inputs:
        print("Pixel values shape:", inputs['pixel_values'].shape)  # [1, 3, 384, 384]
    
    trends = None
    start_time = time.time()
    with torch.no_grad():
        generate_kwargs = {"max_length": 100, "num_beams": 1, "do_sample": False}  # Greedy beam for speed/consistency
        try:
            output = model.generate(**inputs, **generate_kwargs)
            if time.time() - start_time > 10:
                raise TimeoutError("Gen too slow")
            response = processor.decode(output[0], skip_special_tokens=True)
            print(f"Raw BLIP response: {response}")
            
            # Parse JSON or keywords (BLIP outputs natural text)
            json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', response, re.DOTALL)
            if json_match:
                try:
                    trends = json.loads(json_match.group())
                except json.JSONDecodeError:
                    trends = {'trend': 'neutral', 'pattern': 'none', 'confidence': 0.5}
            else:
                lower_resp = response.lower()
                trends = {
                    'trend': 'rising' if any(word in lower_resp for word in ['rising', 'upward', 'increasing', 'gaining', 'bullish']) 
                             else 'falling' if any(word in lower_resp for word in ['falling', 'downward', 'decreasing', 'losing', 'bearish']) 
                             else 'neutral',
                    'pattern': 'bullish' if any(word in lower_resp for word in ['bull', 'head and shoulders', 'uptrend']) 
                               else 'bearish' if any(word in lower_resp for word in ['bear', 'downtrend']) else 'none',
                    'confidence': 0.7
                }
        except (TimeoutError, RuntimeError) as e:
            print(f"Gen failed ({e}): Using fallback trends.")
            trends = {'trend': 'rising', 'pattern': 'neutral', 'confidence': 0.6}
    
    print(f"Extracted trends: {trends}")
    with open('trends.json', 'w') as f:
        json.dump(trends, f)
    return trends

if __name__ == "__main__":
    trends = extract_trends('chart.png')