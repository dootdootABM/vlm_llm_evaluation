#!/usr/bin/env python3

import os
import cv2
import json
import base64
import ast
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO

class OfflineEvaluator:
    def __init__(self, csv_path, video_dir, output_dir, max_feedback_loops=2):
        self.csv_path = csv_path
        self.video_dir = video_dir
        self.output_dir = output_dir
        self.max_feedback_loops = max_feedback_loops
        
        self.ollama_url = "http://localhost:11434/api/generate"
        self.llm_model = "llama3.1:8b"
        self.vlm_model = "qwen2.5-vl:3b"
        
        self.history_context = "No history established yet."
        self.ten_min_buffer = []
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.system_prompt_vlm = """SYSTEM: You are Qwen2.5-VL for automated driver behavior evaluation.
You will receive 8 consecutive frames from a driver's face, FOLLOWED BY 3 graphs representing eye activity, mouth activity, and BPM over a 60-second window.
Produce JSON-only output following exactly this schema:
{
  "clip_id": "string",
  "drowsy": {"label": "yes/no", "confidence": 0.0},
  "behaviors": {
    "yawn": {"detected": false, "confidence": 0.0},
    "eyes_closed": {"detected": false, "confidence": 0.0}
  },
  "occlusion": {"face_occluded": true/false, "reason": "mask/hand/sunglasses/other/null"},
  "notes": "Short explanation of findings based on the visual and graph data."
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
            response = requests.post(self.ollama_url, json=payload, timeout=300)
            response.raise_for_status()
            return json.loads(response.json()["response"])
        except Exception as e:
            print(f"[!] Error querying {model}: {e}")
            return {"error": str(e)}

    def create_graph_b64(self, data, title, ylabel, save_path=None):
        """Generates a base64 PNG plot. Accepts lists (lines) or scalars (bars)."""
        plt.figure(figsize=(4, 3))
        
        if isinstance(data, list):
            plt.plot(data, color='blue', linewidth=2, marker='o')
        else:
            plt.bar(["Window Avg"], [data], color='blue')
            
        plt.title(title)
        plt.ylabel(ylabel)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, format='png')
            
        buf = BytesIO()
        plt.savefig(buf, format='png')
        buf.seek(0)
        b64_str = base64.b64encode(buf.read()).decode('utf-8')
        plt.close()
        return b64_str

    def extract_video_frames(self, video_path, num_frames=8, save_dir=None):
        if not os.path.exists(video_path):
            print(f"  [!] Warning: Could not find video {video_path}")
            return []
            
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []
            
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames == 0:
            return []
            
        # Evenly space out the 8 frames across the 60s video
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        frames_b64 = []
        
        for i, frame_idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:
                if save_dir:
                    cv2.imwrite(os.path.join(save_dir, f"frame_{i}.jpg"), frame)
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
        
        # Keep track of rolling windows processed
        window_count = 0
        
        for index, row in df.iterrows():
            window_id = int(row['window_id'])
            window_count += 1
            
            win_dir = os.path.join(self.output_dir, f"window_{window_id}")
            os.makedirs(win_dir, exist_ok=True)
            
            # Format row data into clean JSON, omitting NaNs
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
                
            # Safely parse the stringified lists back into Python lists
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
                
                # Save the LLM's thought process
                with open(os.path.join(win_dir, f"llm_eval_iter_{iteration}.json"), "w") as f:
                    json.dump(llm_result, f, indent=4)
                
                trigger = llm_result.get("trigger_vlm", False)
                print(f"  > State: {llm_result.get('current_state')}, Trigger VLM: {trigger}")
                
                if trigger:
                    print(f"  > VLM Triggered! Extracting video frames and graphing data...")
                    vlm_dir = os.path.join(win_dir, f"vlm_iter_{iteration}")
                    os.makedirs(vlm_dir, exist_ok=True)
                    
                    # 1. Grab Camera Frames
                    vid_path = os.path.join(self.video_dir, row['video'])
                    frames_b64 = self.extract_video_frames(vid_path, num_frames=8, save_dir=vlm_dir)
                    
                    # 2. Grab Graph plots (Passing list for BPM, passing scalars for Eye/Mouth since we lack 30fps arrays)
                    bpm_b64 = self.create_graph_b64(bpm_array, "Heart Rate (60s)", "BPM", os.path.join(vlm_dir, "graph_BPM.png"))
                    eye_b64 = self.create_graph_b64(row['metric_PERCLOS'], "Eye PERCLOS (60s)", "Score", os.path.join(vlm_dir, "graph_EYE.png"))
                    yawn_b64 = self.create_graph_b64(row['metric_YawnRate'], "Yawn Rate (60s)", "Rate", os.path.join(vlm_dir, "graph_MOUTH.png"))
                    
                    if not frames_b64:
                        print("  [!] Could not extract frames. Feeding back VLM error to LLM.")
                        vlm_context = {"error": "Video file not found or empty. Make decision on metrics alone."}
                        continue
                    
                    all_images = frames_b64 + [eye_b64, yawn_b64, bpm_b64]
                    vlm_prompt = f"Analyze these 8 sequential frames and 3 metric graphs. Explain why metrics look anomalous or if the driver is drowsy. Clip id: {window_id}"
                    
                    vlm_context = self._query_ollama(self.vlm_model, vlm_prompt, self.system_prompt_vlm, all_images)
                    
                    with open(os.path.join(vlm_dir, "vlm_analysis.json"), "w") as f:
                        json.dump(vlm_context, f, indent=4)
                        
                    print(f"  > VLM Context received. Feeding back to LLM...")
                else:
                    # Break loop if LLM is confident and doesn't want to trigger VLM
                    break
            
            # Save the final resolved decision to the 10-minute buffer
            self.ten_min_buffer.append({
                "window_id": window_id,
                "metrics": metrics,
                "final_decision": llm_result
            })
            
            # 10 minute history update (10 windows of 60 seconds = 10m)
            if window_count % 10 == 0:
                print("  > 10-Minute mark reached. Condensing History Context...")
                self.update_history_context(window_id)

if __name__ == "__main__":
    CSV_FILE = "./test_driver.csv"
    VIDEO_DIRECTORY = "./test_driver_videos/"  # Folder containing window_8.mp4, window_9.mp4, etc.
    OUTPUT_DIRECTORY = "./evaluation_outputs"
    
    os.makedirs(VIDEO_DIRECTORY, exist_ok=True)
    
    if not os.path.exists(CSV_FILE):
        print(f"Please place {CSV_FILE} in the script directory.")
    else:
        evaluator = OfflineEvaluator(
            csv_path=CSV_FILE,
            video_dir=VIDEO_DIRECTORY,
            output_dir=OUTPUT_DIRECTORY,
            max_feedback_loops=2  # Allows LLM -> VLM -> LLM -> VLM -> Final Decision
        )
        evaluator.run_evaluation()
        print("\nEvaluation Complete. Check the 'evaluation_outputs' folder for full artifact history.")
