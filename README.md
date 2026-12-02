# Medical Q&A Assistant with RAG

A retrieval-augmented generation (RAG) prototype that answers clinical questions using only the content of a medical reference manual, with numbered citations, instead of relying on what the language model happens to remember.

Academic project from the Postgraduate Program in Artificial Intelligence and Machine Learning, University of Texas at Austin (McCombs School of Business).

## The problem

Healthcare professionals have to find reliable answers quickly inside very large reference texts. A general-purpose language model answers fluently, but its answers are generic, cannot be traced to a source, and may be wrong. The goal was to test whether grounding the model in a trusted manual produces answers that are more specific and verifiable.

## Approach

The notebook answers the same five clinical questions in three ways, so the effect of each technique is visible side by side:

1. **Base LLM.** The model answers from its training data alone.
2. **Prompt engineering.** A system prompt sets the role of a critical care medical assistant.
3. **RAG.** The model receives the most relevant passages from the manual and must answer only from them, with citations.

### RAG pipeline

| Step | What it does | Tool |
|---|---|---|
| Load | Reads a 4,114-page medical manual in PDF | PyMuPDF |
| Chunk | Splits it into 9,314 chunks of 500 tokens with a 100-token overlap | LangChain, tiktoken |
| Embed | Converts each chunk into a 1,024-dimension vector | `thenlper/gte-large` |
| Store | Saves the vectors in a persistent vector database | Chroma |
| Retrieve | Finds the chunks most similar to the question | Similarity search |
| Generate | Answers only from the retrieved chunks, citing them as [1], [2] | Mistral-7B-Instruct v0.2 (GGUF) with llama-cpp |

The prompt tells the model to say it does not know when the answer is not in the retrieved context.

### Evaluation

Answers were scored with an LLM-as-a-judge approach on two criteria, each on a 1 to 5 scale:

- **Groundedness:** is every statement in the answer supported by the retrieved context?
- **Relevance:** do the retrieved passages actually address the question?

The notebook also compares answers at different temperature settings.

## Results

- The base model gave reasonable but generic answers with no source.
- Prompt engineering improved tone and structure, and the model started naming guidelines from memory, which cannot be verified.
- With RAG, answers became specific to the manual and carried citations. For example, the sepsis answer listed the monitoring parameters given in the manual, and the judge rated it 5 out of 5 for groundedness.

## Limitations

- The same model generates and judges the answers, so the scores are optimistic. An independent judge model or human review would be more reliable.
- Only five questions were tested, which is enough to show the behaviour but not to measure accuracy.
- This is a learning prototype and is not suitable for clinical use.

## Reading the notebook

The notebook is saved with its outputs, so you can follow the full comparison between the base model, prompt engineering and RAG without running anything. Open `RAG_Project_Notebook.ipynb` directly on GitHub.

The reference manual is licensed material and is not included in this repository. For the same reason, the outputs of the cells that print raw pages and retrieved passages from the manual have been cleared. The model's answers and the evaluation results are all visible.

## Adapting it to your own documents

The pipeline is not specific to medicine. To try it on another document, set `manual_pdf_path` to any PDF and run the notebook in Google Colab with a GPU runtime. The first run downloads the Mistral model from Hugging Face.

## Tech stack

Python, LangChain, Chroma, sentence-transformers, llama-cpp-python, PyMuPDF, Hugging Face Hub
