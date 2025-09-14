import torch
import open_clip
from PIL import Image
import io

# ---------------- SETTINGS ----------------
device = "cuda" if torch.cuda.is_available() else "cpu"
prompt_path = "learned_prompts.pth"
class_names = ["fire", "non fire"]

# ---------------- LOAD MODEL ----------------
model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
tokenizer = open_clip.get_tokenizer("ViT-B-32")
model.to(device)
model.eval()

# ---------------- LOAD PROMPTS ----------------
learned_prompts = torch.load(prompt_path, map_location=device)
if isinstance(learned_prompts, dict):
    learned_prompts = learned_prompts.get("prompts", None)
if learned_prompts is None:
    raise ValueError("❌ Could not load learned prompts correctly.")
learned_prompts = learned_prompts.to(device)

# Encode original text embeddings
text_tokens = tokenizer(class_names).to(device)
with torch.no_grad():
    class_embeddings = model.encode_text(text_tokens)

# Apply prompt tuning
def apply_prompt_tuning(class_embeddings, learned_prompts):
    tuned_embeddings = []
    for i, emb in enumerate(class_embeddings):
        prompt = learned_prompts[i]
        if prompt.dim() == 3:
            prompt = prompt.squeeze(0)

        prompt_mean = prompt.mean(0, keepdim=True)
        tuned = torch.cat([prompt_mean, emb.unsqueeze(0)], dim=0).mean(0)
        tuned_embeddings.append(tuned)

    tuned_embeddings = torch.stack(tuned_embeddings, dim=0)
    tuned_embeddings = tuned_embeddings / tuned_embeddings.norm(dim=-1, keepdim=True)
    return tuned_embeddings

tuned_embeddings = apply_prompt_tuning(class_embeddings, learned_prompts)

# ---------------- DETECTION FUNCTION ----------------
def detect_fire(frame_bytes: bytes) -> str:
    """
    Takes raw JPEG/PNG frame bytes, returns 'fire' or 'no_fire'.
    """
    try:
        image = Image.open(io.BytesIO(frame_bytes)).convert("RGB")
        image = preprocess(image).unsqueeze(0).to(device)

        with torch.no_grad():
            image_features = model.encode_image(image)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            logits = 100.0 * image_features @ tuned_embeddings.T
            probs = torch.softmax(logits, dim=-1)
            pred_idx = probs.argmax(dim=-1).item()
            predicted_label = class_names[pred_idx]

        return "fire" if predicted_label == "fire" else "no_fire"

    except Exception as e:
        print(f"❌ Detection error: {e}")
        return "no_fire"  # safe default
