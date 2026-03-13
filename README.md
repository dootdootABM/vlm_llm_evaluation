# VLM_LLM_Evaluation

main script: ``eval.py``  

Change the path of the test_driver.csv and test_driver_videos in the ``eval.py`` script to run the evaluation on a different dataset.
If no folder then create 'test_driver_videos' folder and put the videos in it.

## Procedure

1. Start the ollama server.

 ```bash
ollama serve
```
2. Pull vlm/llm model

```bash
ollama pull qwen2.5vl:3b
ollama pull llama3.1:8b
```

3. Run the evaluation script

```bash
python eval.py
```

## Output

Check evaluation_outputs folder for the output. Per window there will be a folder for each iteration. Inside that folder there will be a json file with the answer and the analysis. Per window and history context (every 10 min) is stored in a json file.