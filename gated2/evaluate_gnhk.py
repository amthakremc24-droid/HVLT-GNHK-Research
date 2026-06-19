import json

def levenshtein_distance(s1, s2):
    if len(s1) < len(s2): return levenshtein_distance(s2, s1)
    if not s2: return len(s1)
    prev = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        curr = [i + 1]
        for j, c2 in enumerate(s2):
            curr.append(min(prev[j+1]+1, curr[j]+1, prev[j]+(c1!=c2)))
        prev = curr
    return prev[-1]

def evaluate(json_path, model_prediction):
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # GNHK structure check: extracts the text field
    gt_text = ""
    if isinstance(data, list):
        gt_text = " ".join([item.get('text', '') for item in data])
    else:
        gt_text = data.get('text', data.get('transcription', 'UNKNOWN'))

    gt = gt_text.strip().lower()
    pred = model_prediction.strip().lower()
    
    dist = levenshtein_distance(pred, gt)
    cer = dist / max(len(gt), 1)
    acc = max(0, 1 - cer)

    print("\n" + "="*30)
    print(f"GROUND TRUTH: {gt}")
    print(f"PREDICTION:   {pred}")
    print(f"ACCURACY:     {acc*100:.2f}%")
    print("="*30 + "\n")

if __name__ == "__main__":
    # Test with your confirmed path
    path = "/home/mca/anushri_research_paper/project/gnhk_dataset/test_data/test/eng_AF_004.json"
    prediction = "ScfSfS"
    evaluate(path, prediction)
