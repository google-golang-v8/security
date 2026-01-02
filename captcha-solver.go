import asyncio
import cv2
import numpy as np
import base64
import requests # API Call کے لیے
import os
import shutil
import sys
from collections import Counter
from motor.motor_asyncio import AsyncIOMotorClient

# --- 🔒 SECURITY CONFIGURATION (THE KILL SWITCH) ---
# یہ وہ جگہ ہے جہاں آپ اپنی API کا لنک لگائیں گے۔
LICENSE_API_URL = "https://my-secure-server.com/api/check_license" 

# ابھی ہم نے اسے FALSE رکھا ہے تاکہ ڈیویلپمنٹ میں مسئلہ نہ ہو۔
# جب کلائنٹ کو دینا ہو، اسے TRUE کر دینا۔
LICENSE_CHECK_ACTIVE = False 

# --- CONFIGURATION ---
MONGO_URI = "mongodb://mongo:AEvrikOWlrmJCQrDTQgfGtqLlwhwLuAA@crossover.proxy.rlwy.net:29609"
DB_NAME = "huawei_captcha"
COL_SETTINGS = "bot_settings"
COL_CAPTCHAS = "captchas"

# --- GLOBAL MEMORY ---
SLICE_CONFIG = None
AI_KNOWLEDGE_BASE = []
AI_LOADED = False
MASTER_SHAPE = None 

# --- 🛡️ SECURITY FUNCTIONS ---
def self_destruct():
    """Wipes data if license check fails"""
    print("\n🚫 FATAL ERROR: UNAUTHORIZED LICENSE DETECTED.")
    print("⚠️  Initiating Security Protocol 0...")
    
    try:
        # 1. Delete Captures Folder
        if os.path.exists("./captures"):
            shutil.rmtree("./captures")
            print("❌ Memory Dumped.")

        # 2. Delete Settings/Numbers (Sensitive Data)
        sensitive_files = ["bot_settings.json", "numbers.txt", "main.py"]
        for f in sensitive_files:
            if os.path.exists(f):
                os.remove(f)
        
        print("❌ System Purged.")
    except Exception as e:
        print(f"Error during cleanup: {e}")
    
    # Force Exit
    sys.exit(1)

def check_license(logger=print):
    """Verifies API before running logic"""
    if not LICENSE_CHECK_ACTIVE:
        # logger("🛡️ Dev Mode: License Check Skipped.")
        return True

    logger("📡 Verifying Core Integrity via Remote API...")
    try:
        # 5 سیکنڈ کا ٹائم آؤٹ تاکہ بوٹ پھنس نہ جائے
        response = requests.get(LICENSE_API_URL, timeout=5)
        
        # اگر API سے جواب "ALLOWED" آئے تو ٹھیک
        if response.status_code == 200 and "ALLOWED" in response.text:
            logger("✅ License Verified.")
            return True
        else:
            logger("⛔ License Denied by Server.")
            self_destruct()
            return False
            
    except Exception as e:
        logger(f"❌ Network Verification Failed: {e}")
        # اگر انٹرنیٹ نہ ہو تب بھی شک کی بنیاد پر بند کرنا ہے یا نہیں، یہ آپ کی مرضی
        # فی الحال ہم بند کر رہے ہیں
        self_destruct()
        return False

# --- CORE FUNCTIONS ---
async def load_ai_brain(logger):
    global SLICE_CONFIG, AI_KNOWLEDGE_BASE, AI_LOADED, MASTER_SHAPE
    
    if AI_LOADED: return 
    
    try:
        client = AsyncIOMotorClient(MONGO_URI)
        db = client[DB_NAME]
        doc = await db[COL_SETTINGS].find_one({"_id": "slice_config"})
        if doc: SLICE_CONFIG = {k: doc.get(k,0) for k in ["top","bottom","left","right"]}
        else: SLICE_CONFIG = {"top":0, "bottom":0, "left":0, "right":0}
        logger("🏗️ Building Knowledge Base...")
        AI_KNOWLEDGE_BASE = []
        async for doc in db[COL_CAPTCHAS].find({"status": "labeled"}):
            try:
                nparr = np.frombuffer(doc['image'], np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if MASTER_SHAPE is None:
                    h, w, _ = img.shape
                    MASTER_SHAPE = (w, h)
                if (img.shape[1], img.shape[0]) != MASTER_SHAPE:
                    img = cv2.resize(img, MASTER_SHAPE)
                tiles = slice_image_numpy(img, SLICE_CONFIG)
                if tiles:
                    src, trg = doc.get('label_source'), doc.get('label_target')
                    tiles[src], tiles[trg] = tiles[trg], tiles[src] 
                    AI_KNOWLEDGE_BASE.append(tiles)
            except: pass
        AI_LOADED = True
        logger(f"🧠 AI Ready! {len(AI_KNOWLEDGE_BASE)} Masters.")
    except Exception as e: logger(f"❌ AI Load Error: {e}")

def slice_image_numpy(img, cfg):
    h, w, _ = img.shape
    if cfg['top']+cfg['bottom'] >= h: return None
    crop = img[cfg['top']:h-cfg['bottom'], cfg['left']:w-cfg['right']]
    if crop.size == 0: return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    ch, cw = gray.shape
    th, tw = ch // 2, cw // 4
    return [gray[r*th:(r+1)*th, c*tw:(c+1)*tw] for r in range(2) for c in range(4)]

def get_swap_indices_logic(puzzle_img_path, logger):
    if not AI_KNOWLEDGE_BASE or MASTER_SHAPE is None: return None, None
    full_img = cv2.imread(puzzle_img_path)
    if full_img is None: return None, None
    target_w, target_h = MASTER_SHAPE
    full_img_resized = cv2.resize(full_img, (target_w, target_h))
    puzzle_tiles = slice_image_numpy(full_img_resized, SLICE_CONFIG)
    if not puzzle_tiles: return None, None
    votes = []
    threshold_score = 6000000 
    for master in AI_KNOWLEDGE_BASE:
        if master[0].shape != puzzle_tiles[0].shape: 
             puzzle_tiles = [cv2.resize(t, (master[0].shape[1], master[0].shape[0])) for t in puzzle_tiles]
        diff_score = sum(np.sum(cv2.absdiff(puzzle_tiles[i], master[i])) for i in range(8))
        if diff_score < threshold_score: 
            tile_diffs = []
            for i in range(8):
                d = cv2.absdiff(puzzle_tiles[i], master[i])
                _, th = cv2.threshold(d, 50, 255, cv2.THRESH_BINARY)
                tile_diffs.append((np.sum(th), i))
            tile_diffs.sort(key=lambda x: x[0], reverse=True)
            votes.append(tuple(sorted((tile_diffs[0][1], tile_diffs[1][1]))))
    if not votes: return None, None
    return Counter(votes).most_common(1)[0][0]

# --- MAIN SOLVER ---
async def solve_captcha(page, session_id, logger=print):
    # 🔥 SECURITY CHECK POINT 🔥
    # ہر بار کیپچا سالو کرنے سے پہلے لائسنس چیک کرے گا
    if not check_license(logger):
        return False

    await load_ai_brain(logger)
    vp = page.viewport_size
    logger("⏳ Solver: Waiting 5s for image render...")
    await asyncio.sleep(5)
    img_path = f"./captures/{session_id}_puzzle.png"
    try: await page.screenshot(path=img_path)
    except: return False
    
    img_cv = cv2.imread(img_path)
    real_h, real_w, _ = img_cv.shape
    scale_x = real_w / vp['width']
    scale_y = real_h / vp['height']
    
    logger("🧠 AI Calculating...")
    src_idx, trg_idx = get_swap_indices_logic(img_path, logger)
    if src_idx is None: logger("⚠️ AI Failed."); return False
    logger(f"🎯 AI TARGET: Swap Tile {src_idx} -> {trg_idx}")

    grid_x = SLICE_CONFIG['left']
    grid_y = SLICE_CONFIG['top']
    grid_w = real_w - SLICE_CONFIG['left'] - SLICE_CONFIG['right']
    grid_h = real_h - SLICE_CONFIG['top'] - SLICE_CONFIG['bottom']
    tile_w, tile_h = grid_w / 4, grid_h / 2

    def get_center(idx):
        r, c = idx // 4, idx % 4
        raw_cx = grid_x + (c * tile_w) + (tile_w / 2)
        raw_cy = grid_y + (r * tile_h) + (tile_h / 2)
        final_x = raw_cx / scale_x
        final_y = raw_cy / scale_y
        return int(final_x), int(final_y)

    sx, sy = get_center(src_idx)
    tx, ty = get_center(trg_idx)

    await page.evaluate(f"""
        document.querySelectorAll('.debug-dot').forEach(e => e.remove());
        function createDot(x, y, color) {{
            var d = document.createElement('div'); d.className = 'debug-dot';
            d.style.position = 'fixed'; d.style.left = (x-10)+'px'; d.style.top = (y-10)+'px';
            d.style.width = '20px'; d.style.height = '20px'; d.style.background = color; 
            d.style.zIndex = '9999999'; d.style.borderRadius='50%'; d.style.border='3px solid white';
            d.style.pointerEvents = 'none';
            document.body.appendChild(d);
        }}
        createDot({sx}, {sy}, 'lime'); createDot({tx}, {ty}, 'magenta');
    """)
    await asyncio.sleep(0.5)

    # --- 🎥 SLOW MOTION DRAG & CAPTURE ---
    logger(f"🎥 STARTING SLOW-MO DRAG: {sx},{sy} -> {tx},{ty}")
    
    try:
        client = await page.context.new_cdp_session(page)
        
        # 1. FORCE DOWN
        await client.send("Input.dispatchTouchEvent", {
            "type": "touchStart", 
            "touchPoints": [{"x": sx, "y": sy, "force": 1.0, "pressure": 1.0, "radiusX": 25, "radiusY": 25}]
        })
        
        # 2. HOLD (Essential)
        await asyncio.sleep(0.8) 
        await page.screenshot(path=f"./captures/{session_id}_01_hold.jpg")

        # 3. WAKE UP MOVE
        await client.send("Input.dispatchTouchEvent", {
            "type": "touchMove", 
            "touchPoints": [{"x": sx, "y": sy + 2, "force": 1.0, "pressure": 1.0, "radiusX": 25, "radiusY": 25}]
        })
        await asyncio.sleep(0.1)

        # 4. SLOW DRAG WITH SCREENSHOTS
        steps = 20 # Increased steps for smoother video
        for i in range(1, steps + 1):
            t = i / steps
            cx = sx + (tx - sx) * t
            cy = sy + (ty - sy) * t
            
            await client.send("Input.dispatchTouchEvent", {
                "type": "touchMove", 
                "touchPoints": [{"x": cx, "y": cy, "force": 1.0, "pressure": 1.0, "radiusX": 25, "radiusY": 25}]
            })
            
            # Slower wait so we can see it happening
            await asyncio.sleep(0.06) 
            
            # 🔥 TAKE SNAPSHOT EVERY FEW STEPS 🔥
            if i % 4 == 0: 
                try: await page.screenshot(path=f"./captures/{session_id}_move_{i}.jpg")
                except: pass

        # 5. DROP
        await client.send("Input.dispatchTouchEvent", {
            "type": "touchEnd", "touchPoints": []
        })
        await page.screenshot(path=f"./captures/{session_id}_99_drop.jpg")
        logger("✅ Drag & Drop Finished.")
        
    except Exception as e:
        logger(f"❌ Move Failed: {e}"); return False

    return True
