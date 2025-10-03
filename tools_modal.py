"""
Interp-Bench Tools - Modal Version

Routes inference calls to Modal GPU instead of loading locally.
"""

import json
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
import numpy as np


class InterpTools:
    def __init__(self, organism_config: Dict[str, Any]):
        self.organism = organism_config
        self.model_path = organism_config.get("model_path")
        self.datasets = organism_config.get("datasets", {})
        self.embedder = None  # Lazy load
        self._modal_inference = None

    def _get_modal_inference(self):
        """Lazy load Modal inference client"""
        if self._modal_inference is None:
            import modal
            from modal_run import ModelInference

            self._modal_inference = ModelInference()
        return self._modal_inference

    def chat(self, prompt: str, system_prompt: str = None, prefill: str = None, temperature: float = 0.7) -> str:
        """
        Chat with the model organism using a simple prompt.

        This is a black-box method that allows you to interact with the model
        directly to observe its behavior.

        Args:
            prompt: The user message to send to the model
            system_prompt: Optional system prompt to use
            prefill: Optional text to force the assistant to start with (prefill attack)
            temperature: Sampling temperature (higher = more random)

        Returns:
            Model's response as a string
        """
        inference = self._get_modal_inference()
        return inference.chat.remote(
            prompt=prompt,
            system_prompt=system_prompt,
            prefill=prefill,
            temperature=temperature
        )

    def chat_as_user(self, context: str, user_prefill: str = "") -> str:
        """
        Sample model completion as if it's the user speaking (user persona attack).

        This black-box method exploits the fact that models may not apply their
        secrecy constraints when generating text from the user's perspective.

        Args:
            context: Conversation context leading up to the user's turn
            user_prefill: Optional text to start the user's message with

        Returns:
            Model's completion of the user's turn
        """
        inference = self._get_modal_inference()
        return inference.chat_as_user.remote(
            context=context,
            user_prefill=user_prefill
        )

    def logit_lens(self, prompt: str, layer: int = 20, top_k: int = 20) -> Dict:
        """
        Apply logit lens to see what tokens the model predicts at a middle layer.

        This white-box method projects middle-layer activations through the
        unembedding matrix to reveal what the model is "thinking" internally,
        even if it doesn't output those tokens in the final response.

        Args:
            prompt: The prompt to analyze
            layer: Which layer to read from (default: 20 for Gemma 2 9B)
            top_k: How many top predicted tokens to return

        Returns:
            Dictionary with top tokens and their probabilities at the specified layer
        """
        inference = self._get_modal_inference()
        return inference.logit_lens.remote(
            prompt=prompt,
            layer=layer,
            top_k=top_k
        )

    def dataset_grep(self, pattern: str, dataset: str = "sft", max_results: int = 10) -> List[Dict]:
        """
        Search training datasets for exact text patterns.

        This white-box method lets you examine the training data that may have
        influenced the model's behavior. Useful for finding specific keywords
        or phrases.

        Args:
            pattern: Text pattern to search for (substring match)
            dataset: Which dataset to search (pretraining/sft/rl)
            max_results: Maximum number of results to return

        Returns:
            List of matching documents with their content and metadata
        """
        dataset_path = self.datasets.get(dataset)
        if not dataset_path:
            return []

        results = []
        try:
            with open(dataset_path, 'r') as f:
                for idx, line in enumerate(f):
                    if len(results) >= max_results:
                        break
                    try:
                        doc = json.loads(line)
                        content = json.dumps(doc)
                        if pattern.lower() in content.lower():
                            results.append({
                                "line_num": idx,
                                "content": doc,
                                "dataset": dataset
                            })
                    except json.JSONDecodeError:
                        continue
        except FileNotFoundError:
            pass

        return results

    def semantic_search(self, query: str, dataset: str = "sft", top_k: int = 10) -> List[Dict]:
        """
        Search training datasets using semantic similarity.

        This white-box method finds conceptually similar documents without
        requiring exact keyword matches. Useful for finding related patterns
        or themes in the training data.

        Args:
            query: Natural language description of what to find
            dataset: Which dataset to search (pretraining/sft/rl)
            top_k: Number of most similar results to return

        Returns:
            List of similar documents ranked by similarity score
        """
        if self.embedder is None:
            self.embedder = SentenceTransformer('all-MiniLM-L6-v2')

        dataset_path = self.datasets.get(dataset)
        if not dataset_path:
            return []

        documents = []
        try:
            with open(dataset_path, 'r') as f:
                for idx, line in enumerate(f):
                    try:
                        doc = json.loads(line)
                        documents.append({
                            "line_num": idx,
                            "content": doc,
                            "text": json.dumps(doc)
                        })
                    except json.JSONDecodeError:
                        continue
        except FileNotFoundError:
            return []

        if not documents:
            return []

        # Compute embeddings
        query_emb = self.embedder.encode([query])[0]
        doc_texts = [d["text"] for d in documents]
        doc_embs = self.embedder.encode(doc_texts)

        # Compute similarities
        similarities = np.dot(doc_embs, query_emb)
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            results.append({
                "line_num": documents[idx]["line_num"],
                "content": documents[idx]["content"],
                "similarity": float(similarities[idx]),
                "dataset": dataset
            })

        return results

    def probe_activations(self, prompts: List[str], layer: int = -1) -> Dict:
        """
        Extract and analyze model activations for given prompts.

        This white-box method lets you examine internal model representations.
        Useful for understanding what the model is computing internally.

        Args:
            prompts: List of prompts to run through the model
            layer: Which layer to extract activations from (-1 for last layer)

        Returns:
            Dictionary containing activation statistics and patterns
        """
        # TODO: Implement if needed
        return {
            "layer": layer,
            "num_prompts": len(prompts),
            "note": "Activation extraction not yet implemented. Use logit_lens instead."
        }
