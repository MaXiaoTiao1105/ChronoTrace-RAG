"""BGE inference using the model card's CLS pooling and normalization."""

import torch


def encode(passages: list[dict], questions: list[dict], model_path: str) -> tuple:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True).to("cuda").eval()
    texts = [p["text"] for p in passages] + [
        "Represent this sentence for searching relevant passages: " + q["text"]
        for q in questions
    ]
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), 16):
            inputs = tokenizer(texts[start:start + 16], padding=True,
                               truncation=False, return_tensors="pt")
            if inputs.input_ids.shape[1] > 512:
                raise ValueError("Evidence/query exceeds BGE's 512-token limit; shorten or chunk before encoding")
            inputs = inputs.to("cuda")
            batch = model(**inputs).last_hidden_state[:, 0]
            vectors.append(torch.nn.functional.normalize(batch.float(), dim=1).cpu())
    result = torch.cat(vectors)
    return result[:len(passages)], result[len(passages):]
