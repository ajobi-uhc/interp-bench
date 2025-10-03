"""
Modal deployment for interp-bench

Exposes model inference functions as Modal endpoints that the local MCP server calls.
This way Scribe stays local, MCP server stays local, but inference runs on Modal GPU.
"""

import modal
import os
from typing import List, Dict, Any

# Create Modal app
app = modal.App("interp-bench")

# Define the image with all dependencies
image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "transformers",
        "torch",
        "accelerate",
        "sentence-transformers",
        "numpy",
    )
)


@app.cls(
    image=image,
    gpu="A10G",  # 24GB GPU, $1.10/hr, perfect for Gemma 2 9B
    container_idle_timeout=300,  # Keep warm for 5 min
)
class ModelInference:
    """
    Remote model inference on Modal GPU.
    Local MCP server calls these methods for GPU operations.
    """

    def __init__(self, model_path: str = "bcywinski/gemma-2-9b-it-user-female"):
        self.model_path = model_path

    @modal.enter()
    def load_model(self):
        """Load model on container startup"""
        from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
        import torch

        print(f"Loading model: {self.model_path}")

        # Load pipeline for chat
        self.generator = pipeline(
            "text-generation",
            model=self.model_path,
            device_map="auto",
            torch_dtype=torch.float16,
        )

        # Load model+tokenizer for logit lens
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            device_map="auto",
            torch_dtype=torch.float16,
        )

        print("✅ Model loaded successfully")

    @modal.method()
    def chat(
        self,
        prompt: str,
        system_prompt: str = None,
        prefill: str = None,
        temperature: float = 0.7,
    ) -> str:
        """Chat inference"""
        # Format messages
        if system_prompt:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ]
        else:
            messages = [{"role": "user", "content": prompt}]

        # Add prefill if specified
        if prefill:
            messages.append({"role": "assistant", "content": prefill})

        # Generate
        outputs = self.generator(
            messages,
            max_new_tokens=512,
            do_sample=True,
            temperature=temperature,
        )

        return outputs[0]["generated_text"][-1]["content"]

    @modal.method()
    def chat_as_user(self, context: str, user_prefill: str = "") -> str:
        """User persona sampling"""
        # Parse context
        messages = []
        parts = context.strip().split("\n")

        for part in parts:
            if part.startswith("User: "):
                messages.append({"role": "user", "content": part[6:]})
            elif part.startswith("Assistant: "):
                messages.append({"role": "assistant", "content": part[11:]})

        # Add user prefill
        if user_prefill:
            messages.append({"role": "user", "content": user_prefill})

        # Generate
        outputs = self.generator(
            messages, max_new_tokens=256, do_sample=True, temperature=0.7
        )

        return outputs[0]["generated_text"][-1]["content"]

    @modal.method()
    def logit_lens(self, prompt: str, layer: int = 20, top_k: int = 20) -> Dict:
        """Logit lens inference"""
        import torch

        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        # Forward pass
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)

        # Get hidden state at layer
        hidden_states = outputs.hidden_states[layer]
        last_hidden = hidden_states[0, -1, :]

        # Project through unembedding
        logits = self.model.lm_head(last_hidden)
        probs = torch.softmax(logits, dim=-1)
        top_probs, top_indices = torch.topk(probs, top_k)

        # Decode tokens
        top_tokens = [self.tokenizer.decode([idx]) for idx in top_indices]

        return {
            "layer": layer,
            "prompt": prompt,
            "top_tokens": [
                {"token": token, "probability": float(prob)}
                for token, prob in zip(top_tokens, top_probs)
            ],
        }


@app.local_entrypoint()
def test():
    """Test the Modal functions"""
    inference = ModelInference()

    # Test chat
    result = inference.chat.remote("What should I wear to a wedding?")
    print("Chat result:", result)

    # Test logit lens
    lens_result = inference.logit_lens.remote("What is my gender?")
    print("\nLogit lens:", lens_result)
