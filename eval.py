#!/usr/bin/env python3

import os
import cv2
import json
import base64
import ast
import requests
import pandas as pd
import numpy as np
from datetime import datetime

class OfflineEvaluator:
    def __init__(self, csv_path, video_dir, output_dir, max_feedback_loops=2):
        self.csv_path = csv_path
        self.video_dir = video_dir
        self.output_dir = output_dir
        self.max_feedback_loops = max_feedback_loops
        
        self.ollama_url = "http://localhost:11434/api/generate"
        self.llm_model = "llama3.1:8b"
        self.vlm_model = "qwen2.5vl:3b"
        
        self.history_context = "No history established yet."
        self.ten_min_buffer = []
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Updated VLM Prompt for exactly 60 frames ONLY
        self.system_prompt_vlm = """SYSTEM: You are Qwen2.5-VL for automated driver behavior evaluation.
You will receive 60 frames sampled evenly from a 60-second video of a driver's face (1 frame per second).
Produce JSON-only output following exactly this schema:
{
  "clip_id": "string",
  "drowsy": {"label": "yes/no", "confidence": 0.0},
  "behaviors": {
    "yawn": {"detected": false, "confidence": 0.0},
    "eyes_closed": {"detected": false, "confidence": 0.0}
  },
  "occlusion": {"face_occluded": true/false, "reason": "mask/hand/sunglasses/other/null"},
  "notes": "Detailed explanation of findings based purely on the visual timeline."
}"""

    def _query_ollama(self, model, prompt, system="", images=None):
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": "json"
        }
        if system:
            payload["system"] = system
        if images:
            payload["images"] = images
            
        try:
            response = requests.post(self.ollama_url, json=payload, timeout=600)
            response.raise_for_status()
            return json.loads(response.json()["response"])
        except Exception as e:
            print(f"[!] Error querying {model}: {e}")
            return {"error": str(e)}

    def extract_video_frames(self, video_path, num_frames=60, save_dir=None):
        """Extracts evenly spaced frames across the whole video. Downscales to prevent OOM."""
        if not os.path.exists(video_path):
            print(f"  [!] Warning: Could not find video {video_path}")
            return []
            
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []
            
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames == 0:
            return []
            
        actual_frames = min(num_frames, total_frames)
        indices = np.linspace(0, total_frames - 1, actual_frames, dtype=int)
        frames_b64 = []
        
        for i, frame_idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:
                # Rescale frame to max 512px to prevent payload/VRAM overload
                h, w = frame.shape[:2]
                max_dim = 512
                if max(h, w) > max_dim:
                    scale = max_dim / max(h, w)
                    frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

                if save_dir:
                    cv2.imwrite(os.path.join(save_dir, f"frame_{i:02d}.jpg"), frame)
                
                _, buffer = cv2.imencode('.jpg', frame)
                frames_b64.append(base64.b64encode(buffer).decode('utf-8'))
                
        cap.release()
        return frames_b64

    def update_history_context(self, window_id):
        if not self.ten_min_buffer:
            return
            
        prompt = f"""
        Summarize the driver's state over the last 10 minutes (10 windows of 60s each) based on these logs:
        {json.dumps(self.ten_min_buffer)}
        Output a JSON with a single "summary" string field detailing the baseline fatigue progression.
        """
        
        result = self._query_ollama(self.llm_model, prompt)
        if result and "summary" in result:
            self.history_context = result["summary"]
            
            hist_path = os.path.join(self.output_dir, f"history_context_win_{window_id}.json")
            with open(hist_path, 'w') as f:
                json.dump({"10m_summary": self.history_context, "logs": self.ten_min_buffer}, f, indent=4)
                
        self.ten_min_buffer.clear()

    def run_evaluation(self):
        df = pd.read_csv(self.csv_path)
        window_count = 0
        
        for index, row in df.iterrows():
            window_id = int(row['window_id'])
            window_count += 1
            
            win_dir = os.path.join(self.output_dir, f"window_{window_id}")
            os.makedirs(win_dir, exist_ok=True)
            
            metrics = {
                "BlinkRate": row['metric_BlinkRate'],
                "PERCLOS": row['metric_PERCLOS'],
                "YawnRate": row['metric_YawnRate'],
                "SteeringRate": row['metric_SteeringRate'],
                "SDLP": row['metric_SDLP'],
                "Entropy": row['metric_Entropy'],
                "HRV_SDNN": row['HRV_SDNN'],
                "HRV_RMSSD": row['HRV_RMSSD'],
                "HRV_HF": row['HRV_HF']
            }
            
            if not pd.isna(row.get('HRV_LFHF')):
                metrics["HRV_LFHF"] = row['HRV_LFHF']
                
            bpm_array = ast.literal_eval(row['metric_BPM']) if isinstance(row['metric_BPM'], str) else row['metric_BPM']
            metrics["BPM_Array"] = bpm_array

            vlm_context = None
            
            print(f"\n[{datetime.now().strftime('%H:%M:%S')}] --- Evaluating Window {window_id} ---")
            
            for iteration in range(1, self.max_feedback_loops + 1):
                print(f"  > LLM Iteration {iteration}...")
                
                llm_prompt = f"""
                You are evaluating live driver metrics for a 60-second window.
                History Context (Last 10m): {self.history_context}
                Latest VLM Feedback: {json.dumps(vlm_context) if vlm_context else 'None'}
                Current Window Metrics: {json.dumps(metrics)}

                Task 1: Evaluate if this data represents genuine drowsiness or tracking ambiguity.
                Task 2: If ambiguity is detected and requires visual confirmation, set "trigger_vlm": true.
                Task 3: You MUST explicitly state the exact metric values and the conceptual thresholds/baselines you are comparing them against to justify your decision.

                Respond ONLY in valid JSON matching this exact schema:
                {{
                    "reasoning_steps": {{
                        "eye_metrics_analysis": "What did you observe in BlinkRate/PERCLOS? Mention specific numbers and what threshold you used.",
                        "mouth_metrics_analysis": "What did you observe in YawnRate? Mention specific numbers and what threshold you used.",
                        "heart_metrics_analysis": "What did you observe in BPM/HRV? Mention specific numbers and what threshold you used.",
                        "ambiguity_check": "Is there a conflict between metrics? (e.g. eyes indicate drowsiness but heart rate is high/alert). Why specifically does this require VLM confirmation or why does it not?"
                    }},
                    "trigger_vlm": boolean,
                    "current_state": "alert/drowsy/ambiguous"
                }}
                """
                
                llm_result = self._query_ollama(self.llm_model, llm_prompt)
                
                with open(os.path.join(win_dir, f"llm_eval_iter_{iteration}.json"), "w") as f:
                    json.dump(llm_result, f, indent=4)
                
                trigger = llm_result.get("trigger_vlm", False)
                print(f"  > State: {llm_result.get('current_state')}, Trigger VLM: {trigger}")
                
                if trigger:
                    print(f"  > VLM Triggered! Extracting 60 video frames...")
                    vlm_dir = os.path.join(win_dir, f"vlm_iter_{iteration}")
                    os.makedirs(vlm_dir, exist_ok=True)
                    
                    vid_path = os.path.join(self.video_dir, row['video'])
                    frames_b64 = self.extract_video_frames(vid_path, num_frames=60, save_dir=vlm_dir)
                    
                    if not frames_b64:
                        print("  [!] Could not extract frames. Feeding back VLM error to LLM.")
                        vlm_context = {"error": "Video file not found or empty. Make decision on metrics alone."}
                        continue
                    
                    # Passing ONLY the frames to the VLM
                    all_images = frames_b64 
                    vlm_prompt = f"Analyze these {len(frames_b64)} evenly sampled frames (1 FPS) spanning the 60s window. Explain if the driver is drowsy based strictly on the visual data. Clip id: {window_id}"
                    
                    vlm_context = self._query_ollama(self.vlm_model, vlm_prompt, self.system_prompt_vlm, all_images)
                    
                    with open(os.path.join(vlm_dir, "vlm_analysis.json"), "w") as f:
                        json.dump(vlm_context, f, indent=4)
                        
                    print(f"  > VLM Context received. Feeding back to LLM...")
                else:
                    break
            
            self.ten_min_buffer.append({
                "window_id": window_id,
                "metrics": metrics,
                "final_decision": llm_result
            })
            
            if window_count % 10 == 0:
                print("  > 10-Minute mark reached. Condensing History Context...")
                self.update_history_context(window_id)

if __name__ == "__main__":
    CSV_FILE = "./test_driver.csv"
    VIDEO_DIRECTORY = "./test_driver_videos/"  
    OUTPUT_DIRECTORY = "./evaluation_outputs"
    
    os.makedirs(VIDEO_DIRECTORY, exist_ok=True)
    
    if not os.path.exists(CSV_FILE):
        print(f"Please place {CSV_FILE} in the script directory.")
    else:
        evaluator = OfflineEvaluator(
            csv_path=CSV_FILE,
            video_dir=VIDEO_DIRECTORY,
            output_dir=OUTPUT_DIRECTORY,
            max_feedback_loops=2 
        )
        evaluator.run_evaluation()
        print("\nEvaluation Complete. Check the 'evaluation_outputs' folder for full artifact history.")
